import pandas as pd
import time
from solution import PredictionModel

import traceback

def run_test(csv_path, num_samples=20):
    print("🚀 Загрузка модели и индексов... (это может занять около минуты)")
    start_init = time.time()
    model = PredictionModel()
    print(f"✅ Готово! Загрузка заняла {time.time() - start_init:.2f} сек.\n")

    # 1. Загружаем данные
    df_all = pd.read_csv(csv_path)

    # Возьмем смесь: 10 строк, которые точно кино, и 10 случайных (для проверки ложных срабатываний)
    df_movies = df_all[df_all['TypeQuery'] == 1].sample(num_samples // 2)
    df_random = df_all[df_all['TypeQuery'] == 0].sample(num_samples // 2)

    test_df = pd.concat([df_movies, df_random]).sample(frac=1).reset_index(drop=True)

    # Нам нужна только колонка QueryText для входа, остальное для сверки
    input_df = test_df[['QueryText']].copy()

    print(f"📊 Тестируем батч из {len(input_df)} запросов...")

    # 2. Запуск предсказания
    start_pred = time.time()
    result_df = model.predict(input_df)
    end_pred = time.time()

    if len(result_df) != len(input_df):
        print(f"❌ ОШИБКА: Размер выхода ({len(result_df)}) не совпадает с входом ({len(input_df)})!")

    if not result_df.index.equals(input_df.index):
        print("❌ ОШИБКА: Индексы перемешались! Чекер не сможет сопоставить ответы.")

        # ПРОВЕРКА 2: Распределение предсказаний
    pro_count = (result_df['TypeQuery'] == 1).sum()
    print(f"✅ Модель нашла {pro_count} видео-запросов из {len(result_df)}")

    if pro_count == 0:
        print("⚠️ ВНИМАНИЕ: Модель выдала 0 положительных ответов. Проверь порог t_probs > 0.6")

    # ПРОВЕРКА 3: Названия (Title)
    titles_found = result_df['Title'].notna().sum()
    print(f"✅ Из них названий (Title) найдено: {titles_found}")

    # ПРОВЕРКА 4: Соответствие категорий
    valid_cats = {'фильм', 'сериал', 'мультфильм', 'мультсериал', 'прочее', None}
    current_cats = set(result_df['ContentType'].unique())
    invalid_cats = current_cats - valid_cats
    if invalid_cats:
        print(f"❌ ОШИБКА: Недопустимые категории: {invalid_cats}")

    # 3. Красивый вывод результатов
    print("\n" + "=" * 110)
    header = f"{'QueryText':<40} | {'Type':<2} | {'ContentType':<12} | {'Title':<25}"
    print(header)
    print("-" * 110)

    for i in range(len(result_df)):
        q = result_df.iloc[i]['QueryText']
        tq = result_df.iloc[i]['TypeQuery']
        ct = result_df.iloc[i]['ContentType']
        if(ct is None):
            ct = ""
        ttl = result_df.iloc[i]['Title']
        if(ttl is None):
            ttl = ""

        # Подсветка для терминала (зеленый - кино, красный - нет)
        color = "\033[92m" if tq == 1 else "\033[91m"
        reset = "\033[0m"

        # Обрезаем длинные строки для таблицы
        q_short = (q[:37] + '..') if len(q) > 37 else q
        ttl_short = (ttl[:22] + '..') if len(ttl) > 22 else ttl

        print(f"{q_short:<40} | {color}{tq:<2}{reset} | {ct:<12} | {ttl_short:<25}")

    print("=" * 110)
    print(f"\n⏱ Среднее время на один запрос: {(end_pred - start_pred) / len(input_df) * 1000:.2f} мс")
    print(f"📈 Общее время батча: {end_pred - start_pred:.2f} сек.")


if __name__ == "__main__":
    # Укажи путь к своему train.csv или test.csv
    try:
        run_test("train.csv", num_samples=50)
    except FileNotFoundError:
        print("❌ Ошибка: Файл train.csv не найден. Проверь путь!")
    except Exception as e:
        print("❌ Произошла критическая ошибка:")
        traceback.print_exc()