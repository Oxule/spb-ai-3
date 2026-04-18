import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from gliner2 import GLiNER2
import faiss, pickle, os, gc

from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent

LOCAL_MODELS_DIR = CURRENT_DIR / "local_models"

MODEL_DIR = str(LOCAL_MODELS_DIR / "qwen_fixed")
GLINER_DIR = str(LOCAL_MODELS_DIR / "gliner")
CAT_MAPPING = {0: 'прочее', 1: 'фильм', 2: 'сериал', 3: 'мультфильм', 4: 'мультсериал'}

# Защита от бытовых запросов
STOP_WORDS = {'тесто', 'рецепт', 'купить', 'цена', 'автобус', 'расписание', 'как доехать', 'погода'}


class ClassificationHead(nn.Module):
    def __init__(self, input_dim, num_cat):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1 + num_cat)
        )

    def forward(self, x):
        out = self.net(x)
        return out[:, 0], out[:, 1:]


class PredictionModel:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Добавлен local_files_only=True для защиты от 401 ошибки в песочнице
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.base_model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).to(self.device).eval()

        self.head = ClassificationHead(self.base_model.config.hidden_size, len(CAT_MAPPING)).to(self.device).eval()
        self.head.load_state_dict(
            torch.load(os.path.join(MODEL_DIR, "head.pth"), map_location=self.device, weights_only=True))

        self.gliner = GLiNER2.from_pretrained(GLINER_DIR).to(self.device).eval()
        self.index = faiss.read_index(os.path.join(str(LOCAL_MODELS_DIR), "faiss.bin"))

        with open(os.path.join(str(LOCAL_MODELS_DIR), "titles.pkl"), "rb") as f:
            self.titles_db = pickle.load(f)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        # 1. Сохраняем оригинальные индексы, чтобы чекер смог сопоставить ответы
        original_index = df.index

        raw_texts = df["QueryText"].fillna("").astype(str).tolist()
        # Добавляем префикс для E5
        queries = ["query: " + t for t in raw_texts]

        # 2. Формируем выходной DataFrame СТРОГО по оригинальным индексам
        out = pd.DataFrame(index=original_index)
        out["QueryText"] = df["QueryText"]
        out["TypeQuery"] = 0
        out["Title"] = None
        out["ContentType"] = None

        if not queries:
            return out[["QueryText", "TypeQuery", "Title", "ContentType"]]

        # 3. Эмбеддинги и Классификация (Батчем)
        enc = self.tokenizer(queries, padding=True, truncation=True, max_length=64, return_tensors='pt').to(self.device)
        raw_out = self.base_model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).expand(raw_out.size()).float()
        q_embs = torch.sum(raw_out * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

        t_log, c_log = self.head(q_embs)
        t_probs = torch.sigmoid(t_log).cpu().numpy()
        c_preds = torch.argmax(c_log, dim=-1).cpu().numpy()

        # Нормализуем для FAISS
        q_embs_norm = (q_embs / torch.norm(q_embs, dim=1, keepdim=True)).cpu().numpy()

        # 4. Обработка результатов
        is_pro_mask = t_probs > 0.6  # Порог
        # pro_indices - это ПОРЯДКОВЫЕ номера в батче (от 0 до len-1), а не индексы DataFrame!
        pro_indices = np.where(is_pro_mask)[0]

        if len(pro_indices) > 0:
            # Отсекаем стоп-слова
            valid_pro_indices = []
            for idx in pro_indices:
                if not any(sw in raw_texts[idx].lower() for sw in STOP_WORDS):
                    valid_pro_indices.append(idx)

            if valid_pro_indices:
                pro_texts = [raw_texts[i] for i in valid_pro_indices]

                # Батчевый GLiNER
                try:
                    ner_results = self.gliner.batch_extract_entities(
                        pro_texts,
                        ["movie_title"]
                    )
                except:
                    ner_results = [{"entities": {"movie_title": []}} for _ in pro_texts]

                # Батчевый FAISS для всех про-запросов сразу
                sims, ids = self.index.search(q_embs_norm[valid_pro_indices], 3)

                for i, global_idx in enumerate(valid_pro_indices):
                    # ВОТ ГЛАВНЫЙ ФИКС: Получаем реальный ID строки из оригинального датасета
                    real_id = original_index[global_idx]

                    out.at[real_id, "TypeQuery"] = 1
                    out.at[real_id, "ContentType"] = CAT_MAPPING.get(c_preds[global_idx], "прочее")

                    # Пытаемся найти Title: сначала GLiNER, потом FAISS с проверкой
                    found_title = None

                    # А) Если GLiNER что-то нашел
                    if ner_results[i] and 'entities' in ner_results[i]:
                        movie_title_entities = ner_results[i]['entities'].get('movie_title', [])
                        if movie_title_entities:
                            if isinstance(movie_title_entities[0], str):
                                found_title = movie_title_entities[0].lower()
                            else:
                                found_title = max(
                                    movie_title_entities,
                                    key=lambda x: x.get('confidence', 0)
                                )['text'].lower()

                    for s_idx in range(3):
                        score = sims[i][s_idx]
                        candidate = self.titles_db[ids[i][s_idx]]

                        if score > 0.9:
                            found_title = candidate
                            break

                    out.at[real_id, "Title"] = found_title if found_title else None

        # Чистим память
        del q_embs, raw_out, enc
        gc.collect()
        torch.cuda.empty_cache()

        # Гарантируем правильные типы данных и порядок колонок для чекера
        out["TypeQuery"] = out["TypeQuery"].astype(int)
        return out[["QueryText", "TypeQuery", "Title", "ContentType"]]