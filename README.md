# Проект Mediascope — Описание и инструкция

## Краткое описание

Этот репозиторий содержит код для обучения и развёртывания модели на основе трансформеров для задач классификации и поиска по эмбеддингам. В проекте есть предобученные локальные контрольные точки в формате `safetensors`/`pth`, скрипты для подготовки данных, обучения, а также ноутбуки для экспериментов.

## Архитектура модели (кратко)

- Базовая модель: трансформерная модель-эмбеддер (в `train.py` используется `intfloat/multilingual-e5-base`). Эта модель используется для генерации плотных эмбеддингов текстов.
- Классификационная голова: простой feed-forward head с несколькими слоями (файл `train.py`, класс `ClassificationHead`). Голова решает две задачи: бинарная метка `TypeQuery` и многоклассовая классификация `ContentType`.
- FAISS-индекс: для задачи поиска по заголовкам используется FAISS (`faiss.IndexFlatIP`) — эмбеддинги заголовков сохраняются в `local_models/faiss.bin`.
- Сохранение: сама базовая модель и токенайзер сохраняются через `save_pretrained`, а веса головы — в `head.pth`.

## Структура проекта (коротко, ключевые файлы)

- `train.py` — главный скрипт обучения (генерация эмбеддингов, обучение головы классификации, построение FAISS). Пример запуска: `python train.py`.
- `gliner-finetune.ipynb` — ноутбук для экспериментов и/или дообучения модели GLiNeR.
- `gliner2_train.jsonl` — пример/формат данных для дообучения GLiNeR (jsonl).
- `load_gloner.py` — скрипт для загрузки локальной модели/контрольной точки (используйте для inference).
- `solution.py` — пример реализации решения/инференса (зависит от задачи репозитория).
- `solution_test.py` — тесты/скрипт для проверки `solution.py`.
- `train.csv` — основной CSV с тренировочными примерами, используемый `train.py`.
- `requirements.txt` — список зависимостей (см. ниже).
- `local_models/` — папка с локальными моделями и артефактами:
  - `gliner/` — контрольная точка `model.safetensors`, конфиги токенайзера и модели, `training_config.json`, лог обучения.
  - `qwen_fixed/` — сохранённая модель `qwen_fixed` (пример/результат обучения `train.py` сохраняет туда `head.pth`).
- `scripts/` — вспомогательные скрипты:
  - `download_data.py` — загрузка/подготовка данных
  - `submit.py` — скрипт для упаковки и отправки предсказаний (если есть соревнование)

## Содержимое `requirements.txt`

Список зависимостей обнаруженных в репозитории:

- faiss-cpu
- gliner2
- requests
- urllib3
- transformers
- torch
- numpy
- pandas
- tqdm

Установить всё можно одной командой (рекомендуется в виртуальном окружении):

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Если у вас есть GPU и вы хотите ускорить обучение, установите `torch` с поддержкой CUDA из официального сайта PyTorch вместо `torch` из `requirements.txt`.

## Инструкция по обучению

1. Подготовьте данные:
   - Основной CSV: `train.csv`. `train.py` ожидает в нём столбцы `QueryText`, `TypeQuery`, `ContentType`, `Title`.
   - Для дообучения GLiNeR используйте `gliner2_train.jsonl` и ноутбук `gliner-finetune.ipynb`.

2. Запустите обучение базовой пайплайна (эмбеддинги + голова + FAISS):

```bash
# из корня репозитория
python train.py
```

`train.py` автоматически:
- прочитает `train.csv`,
- создаст эмбеддинги с помощью `intfloat/multilingual-e5-base` (можно изменить `MODEL_NAME` в начале файла),
- обучит `ClassificationHead` на эмбеддингах;
- сохранит модель и токенайзер в папку `local_models/qwen_fixed`, сохранит `head.pth` и FAISS-индекс `local_models/faiss.bin` + `local_models/titles.pkl`.

3. Дообучение GLiNeR (если нужно):
   - Откройте `gliner-finetune.ipynb` и следуйте ячейкам ноутбука. Альтернативно используйте скрипты/конфиги в `local_models/gliner/training_config.json`.

## Инференс / деплой

1. Быстрый запуск локального inference:
   - Используйте `load_gloner.py` для загрузки модели из `local_models/gliner` или `local_models/qwen_fixed`.
   - Для классификации загрузите `head.pth` и базовую модель из `local_models/qwen_fixed` и выполните forward для эмбеддингов.

2. Пример упрощённого псевдокода для inference:

```python
# загрузка
from transformers import AutoModel, AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained('local_models/qwen_fixed')
base = AutoModel.from_pretrained('local_models/qwen_fixed').to(device)
head = ClassificationHead(base.config.hidden_size, num_cat)
head.load_state_dict(torch.load('local_models/qwen_fixed/head.pth'))
head.to(device)

# получить эмбеддинг текста и предсказать
emb = get_embeddings(["ваш текст"], base, tokenizer)
# далее feed emb в head для предсказания TypeQuery и ContentType
```

3. Деплой в продакшен (рекомендации):
- Упакуйте модель и токенайзер в одну директорию `local_models/<name>` и используйте `transformers` API `from_pretrained` для загрузки.
- Для высоконагруженного сервиса: вынесите вычисление эмбеддингов в отдельный сервис (или batch-процесс), сохраните FAISS-индекс в памяти и обслуживайте запросы через REST/gRPC.
- Для CPU-only хостов используйте `faiss-cpu`; на GPU можно использовать `faiss-gpu`.

## Форматы данных

- `train.csv` должен содержать следующие колонки (минимум):
  - `QueryText` — текст запроса;
  - `TypeQuery` — бинарная метка (0/1) определения типа запроса;
  - `ContentType` — категория (строка), отображается в `CAT_MAPPING` в `train.py`;
  - `Title` — заголовок (используется для построения FAISS индекса).

- `gliner2_train.jsonl` — jsonl с примерами для дообучения GLiNeR (по формату, ожидаемому ноутбуком/скриптом в репозитории).

## Советы и распространённые операции

- Если хотите сменить базовую модель эмбеддингов, измените `MODEL_NAME` в `train.py`.
- Для стабильности обучения в `ClassificationHead` используется `LayerNorm` и `Dropout`.
- При больших объёмах данных генерируйте эмбеддинги батчами и сохраняйте их на диск, чтобы не держать всё в памяти.

## Отладка и тестирование

- Для быстрой проверки логики инференса запустите `solution_test.py`, он содержит тестовые примеры и ожидаемые поведения для `solution.py`.
- Логи и артефакты обучения находятся в `local_models/gliner/logs/` (если вы запускали ноутбук/скрипты для GLiNeR).

## Пример команд

```bash
# Установка зависимостей
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Запуск обучения (по умолчанию параметры в train.py)
python train.py

# Запуск тестов решения
python solution_test.py
```


