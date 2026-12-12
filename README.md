# Классификация тональности отзывов о гитарах

Текстовая часть курсового проекта сравнивает четыре способа обучения: на исходных отзывах Amazon, с вручную собранными отзывами Thomann, с парафразами DeepSeek и с обоими дополнениями. Логистическая регрессия со SGD и MLP получают текст отзыва и предсказывают тональность `negative`, `neutral` или `positive`. Признаки — TF-IDF, основная метрика — macro-F1.

В первом прогоне MLP набрала **0,448 macro-F1** с совместным обогащением и **0,340** на исходных данных. Логистическая регрессия предсказала `positive` для всех тестовых отзывов и получила **0,308** во всех вариантах. Подробности и ограничения приведены в [результатах прогона](text_sentiment/docs/reference_run.md).

## Структура

| Путь | Содержимое |
| --- | --- |
| [data/](data/README.md) | Источники, требования к локальным CSV, парафразы DeepSeek и метки Thomann |
| [text_sentiment/preparation/](text_sentiment/preparation/) | Ноутбуки и скрипты подготовки исходных, ручных и синтетических данных |
| [text_sentiment/notebooks/](text_sentiment/notebooks/) | Анализ данных, обучение и сравнение моделей |
| [text_sentiment/src/](text_sentiment/src/) | Загрузка данных, разбиения, модели и метрики |
| [text_sentiment/docs/](text_sentiment/docs/) | Методика, codebook, журнал работ и результаты первого прогона |
| `text_sentiment/results/` | Локальные модели, метрики, графики и архивы. Папка создаётся при запуске |

## Запуск

Команды выполняются из корня репозитория. Рабочее окружение проверено на Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

1. Подготовьте входные CSV по [инструкции в папке данных](data/README.md). Для нового клона понадобятся исходный CSV с Kaggle и локальная копия текстов Thomann. Парафразы DeepSeek и метки Thomann уже в репозитории.
2. Запустите [01 · Данные и качество обогащения](text_sentiment/notebooks/01_text_data_quality.ipynb) для EDA, проверки источников и анализа синтетики.
3. Запустите [02 · Обучение](text_sentiment/notebooks/02_text_train.ipynb). Это пять фолдов и финальное обучение каждой модели на каждом варианте. По умолчанию включён дополнительный контроль одинакового размера и баланса классов Thomann и DeepSeek. Для запуска только четырёх основных вариантов установите `INCLUDE_MATCHED = False`.
4. Откройте [03 · Сравнение](text_sentiment/notebooks/03_text_comparison.ipynb). Ноутбук читает последний завершённый прогон и создаёт `text_sentiment/results/comparison/<run_id>/text_comparison.zip` с агрегированными метриками и графиками.

NumPy, pandas и SciPy используются для обработки и статистики, scikit-learn — для моделей и кросс-валидации, Matplotlib — для графиков, joblib и psutil — для сохранения моделей и замеров памяти. Для перплексии установите `python -m pip install "torch>=2.6" "transformers>=4.52,<5"` и включите `RUN_PERPLEXITY = True` в первом ноутбуке. При первом запуске будет загружена DistilGPT2. Для дополнительной генерации или разметки через API установите `python -m pip install openai tqdm`. Готовая синтетика позволяет провести основной эксперимент без API.

Дополнительные материалы — [методика эксперимента](text_sentiment/docs/methodology.md), [правила разметки](text_sentiment/docs/text_codebook.md), [журнал работ](text_sentiment/docs/work_log.md).
