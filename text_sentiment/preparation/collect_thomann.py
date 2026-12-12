import csv
import re
from pathlib import Path
from datetime import date

# ========== НАСТРОЙКИ ==========

DATA = Path(__file__).resolve().parents[2] / "data"
INPUT_FILE = DATA / "input.txt"
OUTPUT_FILE = DATA / "thomann_reviews.csv"

# Меняем перед каждым запуском
RATING = 3
SOURCE_URL = "https://www.thomannmusic.com/harley_benton_electric_guitar_kit_lpstyle_reviews.htm?rating=3"

# Необязательные поля
REVIEWER_NAME = ""
SUMMARY = ""
REVIEW_TIME = ""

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

# ========== ФУНКЦИИ ==========

def get_next_id(csv_path):
    """Находит следующий свободный ID."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return "TH_0001"

    max_id = 0

    with csv_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            value = row.get("review_id", "")
            match = re.fullmatch(r"TH_(\d+)", value)

            if match:
                max_id = max(max_id, int(match.group(1)))

    return f"TH_{max_id + 1:04d}"


def add_review():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Файл {INPUT_FILE} не найден"
        )

    if RATING not in (1, 2, 3, 4, 5):
        raise ValueError("RATING должен быть от 1 до 5")

    if not SOURCE_URL.startswith(("https://", "http://")):
        raise ValueError("Укажи корректный SOURCE_URL")

    # Читаем текст, включая переносы строк
    review_text = INPUT_FILE.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not review_text:
        raise ValueError("input.txt пустой")

    # Нормализуем переносы строк
    review_text = re.sub(r"\s+", " ", review_text).strip()

    # Опционально удаляем лишние пустые строки:
    # review_text = re.sub(r"\n{3,}", "\n\n", review_text)

    next_id = get_next_id(OUTPUT_FILE)

    row = {
        "review_id": next_id,
        "reviewerID": "",
        "asin": "",
        "reviewerName": REVIEWER_NAME,
        "helpful": "",
        "reviewText": review_text,
        "overall": RATING,
        "summary": SUMMARY,
        "unixReviewTime": "",
        "reviewTime": REVIEW_TIME,
        "class": "",
        "source": "thomann",
        "source_url": SOURCE_URL,
        "collection_date": date.today().isoformat()
    }

    # Заголовки записываются только при создании CSV
    write_header = (
        not OUTPUT_FILE.exists()
        or OUTPUT_FILE.stat().st_size == 0
    )

    with OUTPUT_FILE.open(
        "a",
        encoding="utf-8-sig" if write_header else "utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
            quoting=csv.QUOTE_ALL
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)

    print(f"Добавлен отзыв: {next_id}")
    print(f"Оценка: {RATING}/5")
    print(f"Символов в тексте: {len(review_text)}")
    print(f"Файл: {OUTPUT_FILE}")


if __name__ == "__main__":
    add_review()
