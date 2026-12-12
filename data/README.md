# Входные данные

Ноутбуки читают CSV из этой папки. Для повторного запуска можно использовать уже подготовленные локальные файлы. В новой копии проекта нужно добавить исходные тексты Amazon и Thomann.

| Файл | Как получить |
| --- | --- |
| `Musical_instruments_reviews.csv` | Скачать [Amazon Musical Instruments Reviews](https://www.kaggle.com/eswarchandt/amazon-music-reviews?select=Musical_instruments_reviews.csv) с Kaggle и распаковать CSV сюда. На карточке указан CC0 |
| `guitar_reviews_3000.csv` | Запустить [01 · Подготовка Amazon](../text_sentiment/preparation/01_prepare_amazon.ipynb) |
| `amazon_train.csv`, `amazon_test.csv`, `generation_plan.csv` | Запустить [02 · Разбиение Amazon и DeepSeek](../text_sentiment/preparation/02_prepare_deepseek.ipynb) с `RUN_GENERATION = False` |
| [amazon_synthetic.csv](amazon_synthetic.csv) | Готовые 3 000 парафразов Amazon с идентификаторами оригиналов и классов |
| `thomann_reviews.csv` | Поместить сюда локальную копию собранных группой 215 отзывов с итоговым столбцом `class` |
| [thomann_labels.csv](thomann_labels.csv) | Итоговые классы Thomann по `review_id` |

Исходный Amazon CSV в первом прогоне имел SHA-256 `0a5726a860e2591a388472cdde58a9e10b05ee792ae49f96aa12c5f2d9750976`. Порядок строк важен для привязки парафразов к оригиналам. Подготовка использует seed 42. Версии библиотек и контрольные суммы входов для обучения сохранены в [конфигурации прогона](../text_sentiment/docs/reference_config.json).

Для дополнительного ручного сбора сохраните один отзыв в `data/input.txt`, обновите оценку и адрес страницы в [collect_thomann.py](../text_sentiment/preparation/collect_thomann.py) и запустите скрипт. [label_thomann.py](../text_sentiment/preparation/label_thomann.py) воспроизводит рабочую разметку по звёздам с 13 поправками для собранной выборки. [03 · Подготовка Thomann](../text_sentiment/preparation/03_prepare_thomann.ipynb) выгружает финальные метки. Независимая разметка и согласование описаны в [codebook](../text_sentiment/docs/text_codebook.md).

[Журнал источников Thomann](../text_sentiment/docs/thomann_sources.csv) содержит URL, даты и количество отзывов. Открытая лицензия на тексты Thomann не подтверждена, поэтому оригинальные отзывы и архивы с ними хранятся локально. [Юридическая информация Thomann](https://www.thomannmusic.com/compinfo_imprint.html)
