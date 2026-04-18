import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import faiss, pickle, os, gc

# --- Настройки ---
DATA_PATH = "train.csv"
MODEL_NAME = "intfloat/multilingual-e5-base"
SAVE_DIR = "local_models/qwen_fixed"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAT_MAPPING = {'прочее': 0, 'фильм': 1, 'сериал': 2, 'мультфильм': 3, 'мультсериал': 4}


class ClassificationHead(nn.Module):
    def __init__(self, input_dim, num_cat):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),  # Добавили для стабильности
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1 + num_cat)  # TypeQuery (1) + Categories
        )

    def forward(self, x):
        out = self.net(x)
        return out[:, 0], out[:, 1:]


def get_embeddings(texts, model, tokenizer):
    model.eval()
    all_embs = []
    # Для E5 моделей ОБЯЗАТЕЛЕН префикс "query: "
    texts = ["query: " + str(t) for t in texts]

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), 32), desc="Extracting Embs"):
            batch = texts[i:i + 32]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors='pt').to(DEVICE)
            out = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).expand(out.size()).float()
            emb = torch.sum(out * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
            all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs)


def train():
    df = pd.read_csv(DATA_PATH).fillna({'TypeQuery': 0, 'ContentType': 'прочее', 'Title': ''})
    df['cat_idx'] = df['ContentType'].map(CAT_MAPPING).fillna(0).astype(int)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    print("Генерация эмбеддингов...")
    x_train = get_embeddings(df['QueryText'].tolist(), base_model, tokenizer)
    y_type = df['TypeQuery'].values.astype(np.float32)
    y_cat = df['cat_idx'].values.astype(np.int64)

    head = ClassificationHead(base_model.config.hidden_size, len(CAT_MAPPING)).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)

    dataset = torch.utils.data.TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_type),
                                             torch.from_numpy(y_cat))
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    print("Обучение классификатора...")
    for epoch in range(15):
        head.train()
        for b_x, b_t, b_c in loader:
            b_x, b_t, b_c = b_x.to(DEVICE), b_t.to(DEVICE), b_c.to(DEVICE)
            optimizer.zero_grad()
            t_log, c_log = head(b_x)
            loss = nn.BCEWithLogitsLoss()(t_log, b_t)
            mask = (b_t == 1)
            if mask.any():
                loss += nn.CrossEntropyLoss()(c_log[mask], b_c[mask])
            loss.backward()
            optimizer.step()

    os.makedirs(SAVE_DIR, exist_ok=True)
    base_model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    torch.save(head.state_dict(), os.path.join(SAVE_DIR, "head.pth"))

    # Сборка FAISS (только по реально существующим Title)
    valid_df = df[(df['TypeQuery'] == 1) & (df['Title'].str.len() > 1)]
    titles = valid_df['Title'].unique().tolist()
    t_embs = get_embeddings(titles, base_model, tokenizer)

    index = faiss.IndexFlatIP(t_embs.shape[1])
    # Нормализуем для косинусного сходства
    index.add(t_embs / np.linalg.norm(t_embs, axis=1, keepdims=True))

    faiss.write_index(index, os.path.join("local_models", "faiss.bin"))
    with open(os.path.join("local_models", "titles.pkl"), "wb") as f:
        pickle.dump(titles, f)


if __name__ == "__main__":
    train()