import csv
import os
import shutil
from pathlib import Path

# ========== НАСТРОЙКИ ==========

DATA = Path(__file__).resolve().parents[2] / "data"
DATA_FILE = DATA / "thomann_reviews.csv"
BACKUP_FILE = DATA / "thomann_reviews.csv.bak"
TEMP_FILE = DATA / "thomann_reviews.csv.tmp"

COLUMNS = [
    "review_id",
    "reviewerID",
    "asin",
    "reviewerName",
    "helpful",
    "reviewText",
    "overall",
    "summary",
    "unixReviewTime",
    "reviewTime",
    "class",
    "source",
    "source_url",
    "collection_date"
]

# Базовая разметка по звёздам (как в notebook.ipynb)
RATING_TO_CLASS = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive"
}

ALLOWED_CLASSES = {"negative", "neutral", "positive"}

# Явные расхождения между оценкой и тональностью текста.
# Формат: review_id: (метка, обоснование)
TEXT_CORRECTIONS = {
    # Текст явно положительный, а оценка 2-3
    "TH_0005": (
        "positive",
        "Автор доволен соотношением цены и качества и возможностью доработки."
    ),
    "TH_0022": (
        "positive",
        "Автор положительно оценивает настройку и инструмент для модификаций."
    ),
    "TH_0058": (
        "positive",
        "Автор рекомендует инструмент и не описывает значимых недостатков."
    ),
    "TH_0133": (
        "positive",
        "Покупатель доволен удобством игры и ценой, замечание несущественно."
    ),
    "TH_0174": (
        "positive",
        "В отзыве выражена однозначная рекомендация."
    ),
    "TH_0175": (
        "positive",
        "Автор явно доволен покупкой."
    ),
    # Текст явно отрицательный, а оценка 3
    "TH_0060": (
        "negative",
        "Неудобство игры привело к разочарованию в инструменте и бренде."
    ),
    "TH_0064": (
        "negative",
        "Автор недоволен инструментом и отговаривает от покупки."
    ),
    "TH_0170": (
        "negative",
        "Замена деталей кажется необходимой, автор рекомендует другой инструмент."
    ),
    "TH_0207": (
        "negative",
        "Автор выражает сильное разочарование."
    ),
    # Текст смешанный (плюсы и минусы без перевеса), а оценка 2
    "TH_0190": (
        "neutral",
        "Плюсы для начинающих уравновешены ограничениями звучания и использования."
    ),
    "TH_0197": (
        "neutral",
        "После обновления отзыва инструмент оценён как пригодный для старта с оговорками."
    ),
    "TH_0203": (
        "neutral",
        "Удобство игры уравновешивает претензии к качеству изготовления."
    )
}


# ========== ФУНКЦИИ ==========

def read_rows(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Неожиданные столбцы: {reader.fieldnames}")

        return list(reader)


def resolve_class(row):
    """Базовая метка по звёздам + правки по тексту."""
    raw_rating = (row.get("overall") or "").strip()

    if not raw_rating.isdigit():
        raise ValueError(
            f"{row.get('review_id')}: некорректная оценка {raw_rating!r}"
        )

    rating = int(raw_rating)

    if rating not in RATING_TO_CLASS:
        raise ValueError(f"{row.get('review_id')}: оценка {rating} вне 1–5")

    label = RATING_TO_CLASS[rating]
    correction = TEXT_CORRECTIONS.get(row["review_id"])

    if correction is not None:
        label, _ = correction

    return label


def validate(rows):
    if not rows:
        raise ValueError(f"Файл {DATA_FILE} пустой")

    ids = [row["review_id"] for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("В файле есть повторяющиеся review_id")

    empty_texts = [
        row["review_id"] for row in rows
        if not (row.get("reviewText") or "").strip()
    ]

    if empty_texts:
        raise ValueError(f"Пустой reviewText у: {', '.join(empty_texts)}")

    unknown = sorted(set(TEXT_CORRECTIONS) - set(ids))

    if unknown:
        raise ValueError(
            f"Правки ссылаются на отсутствующие id: {', '.join(unknown)}"
        )

    wrong_labels = [
        row_id for row_id, (label, _) in TEXT_CORRECTIONS.items()
        if label not in ALLOWED_CLASSES
    ]

    if wrong_labels:
        raise ValueError(
            f"Недопустимые метки в правках: {', '.join(wrong_labels)}"
        )

    return ids


def write_rows(rows):
    # Резервная копия создаётся один раз — до первой разметки,
    # чтобы сохранить исходный файл с пустой колонкой class
    if not BACKUP_FILE.exists():
        shutil.copy2(DATA_FILE, BACKUP_FILE)

    with TEMP_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        # Заголовок без кавычек — как в исходном файле
        file.write(",".join(COLUMNS) + "\r\n")

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
            quoting=csv.QUOTE_ALL,
            lineterminator="\r\n"
        )

        writer.writerows(rows)

    os.replace(TEMP_FILE, DATA_FILE)


def verify(ids, old_rows):
    """Проверяет, что изменилась только колонка class."""
    rows = read_rows(DATA_FILE)

    if [row["review_id"] for row in rows] != ids:
        raise ValueError("Порядок или состав строк после записи изменился")

    if len(rows) != len(old_rows):
        raise ValueError("Количество строк после записи изменилось")

    for row, old_row in zip(rows, old_rows):
        for column in COLUMNS:
            if column == "class":
                continue

            if row[column] != old_row[column]:
                raise ValueError(
                    f"{row['review_id']}: изменилось поле {column}"
                )

    empty_classes = [
        row["review_id"] for row in rows if not row["class"].strip()
    ]

    if empty_classes:
        raise ValueError(f"Не размечены: {', '.join(empty_classes)}")

    bad_classes = sorted({
        row["class"] for row in rows
        if row["class"] not in ALLOWED_CLASSES
    })

    if bad_classes:
        raise ValueError(f"Недопустимые метки в файле: {bad_classes}")

    return rows


def print_report(rows, old_rows):
    order = ["negative", "neutral", "positive"]
    old_by_id = {row["review_id"]: row for row in old_rows}

    base_counts = {label: 0 for label in order}
    final_counts = {label: 0 for label in order}

    for row in rows:
        final_counts[row["class"]] += 1
        base_label = RATING_TO_CLASS[
            int(old_by_id[row["review_id"]]["overall"])
        ]
        base_counts[base_label] += 1

    print(f"Размечено отзывов: {len(rows)}")
    print("\nРаспределение классов:")
    print(f"  было (по звёздам):  {base_counts}")
    print(f"  стало (с правками): {final_counts}")

    print(f"\nРучные правки ({len(TEXT_CORRECTIONS)}):")

    for row_id, (label, reason) in TEXT_CORRECTIONS.items():
        base_label = RATING_TO_CLASS[
            int(old_by_id[row_id]["overall"])
        ]
        print(f"  {row_id}: {base_label} -> {label} — {reason}")


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Файл {DATA_FILE} не найден")

    old_rows = read_rows(DATA_FILE)
    ids = validate(old_rows)

    rows = [dict(row) for row in old_rows]

    for row in rows:
        row["class"] = resolve_class(row)

    write_rows(rows)

    rows = verify(ids, old_rows)
    print_report(rows, old_rows)


if __name__ == "__main__":
    main()
