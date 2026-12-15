"""Общий протокол эксперимента на отзывах о гитарах."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random
import re
from threading import Event, Thread
from time import perf_counter
import unicodedata

import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

CLASSES = ("negative", "neutral", "positive")
TEXT = "reviewText"
LABEL = "class"
SEED = 42
N_SPLITS = 5
EPOCHS = 15
NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20)
VARIANTS = {
    "base": "Без обогащения",
    "manual": "Ручное",
    "ai": "ИИ",
    "combined": "Совместное",
    "ai_matched": "ИИ в объёме Thomann",
}
REQUIRED_FILES = (
    "amazon_train.csv",
    "amazon_test.csv",
    "thomann_reviews.csv",
    "thomann_labels.csv",
    "amazon_synthetic.csv",
    "generation_plan.csv",
)
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 15_000,
    "sublinear_tf": True,
    "dtype": np.float32,
}
MODEL_PARAMS = {
    "logistic_sgd": {
        "loss": "log_loss", "alpha": 0.0001, "learning_rate": "constant",
        "eta0": 0.05, "average": True, "shuffle": False, "random_state": SEED,
    },
    "mlp": {
        "hidden_layer_sizes": (48,), "solver": "adam", "batch_size": 128,
        "alpha": 0.0001, "learning_rate_init": 0.001, "shuffle": False,
        "random_state": SEED,
    },
}


@dataclass
class TextData:
    amazon_train: pd.DataFrame
    amazon_test: pd.DataFrame
    thomann: pd.DataFrame
    synthetic: pd.DataFrame
    exclusions: pd.DataFrame


def fingerprints(root):
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in REQUIRED_FILES}


def _load_reviews(root, filename, id_column=None):
    frame = pd.read_csv(root / filename, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    frame[TEXT] = frame[TEXT].str.strip()
    frame[LABEL] = frame[LABEL].str.strip().str.lower()
    if frame.empty or frame[TEXT].eq("").any() or not frame[LABEL].isin(CLASSES).all():
        raise ValueError(f"{filename}: пустые тексты или некорректные классы")
    if id_column and (frame[id_column].eq("").any() or frame[id_column].duplicated().any()):
        raise ValueError(f"{filename}: пустые или повторяющиеся {id_column}")
    return frame


def _text_key(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()


def load_data(root=Path(".")):
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"В папке {root} отсутствуют входные CSV: {', '.join(missing)}. См. text_sentiment/data/README.md."
        )
    train = _load_reviews(root, "amazon_train.csv")
    test = _load_reviews(root, "amazon_test.csv")
    train["review_id"] = [f"AMZ_TRAIN_{idx:05d}" for idx in train.index]
    test["review_id"] = [f"AMZ_TEST_{idx:05d}" for idx in test.index]
    for frame in (train, test):
        frame["source"] = "amazon"
        frame["source_review_id"] = frame["review_id"]
        if frame["asin"].eq("").any():
            raise ValueError("Для разбиения по товарам нужны ASIN у всех отзывов Amazon")
        if frame[TEXT].map(_text_key).duplicated().any():
            raise ValueError("Найдены нормализованные дубликаты внутри части Amazon")

    manual = _load_reviews(root, "thomann_reviews.csv", "review_id")
    manual["source"] = "thomann"
    manual["source_review_id"] = manual["review_id"]
    labels = pd.read_csv(root / "thomann_labels.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    labels = labels.set_index("review_id", verify_integrity=True)[LABEL].str.strip().str.lower()
    if set(labels.index) != set(manual["review_id"]) or not labels.isin(CLASSES).all():
        raise ValueError("Метки Thomann не покрывают отзывы или содержат неизвестные классы")
    if not manual["review_id"].map(labels).eq(manual[LABEL]).all():
        raise ValueError("Метки в thomann_reviews.csv и thomann_labels.csv расходятся")

    synthetic = _load_reviews(root, "amazon_synthetic.csv", "synthetic_id")
    synthetic["source"] = "synthetic"
    synthetic["review_id"] = synthetic["synthetic_id"]
    plan = _load_reviews(root, "generation_plan.csv", "synthetic_id").set_index("synthetic_id")
    parents = train.set_index("review_id")
    if not plan["source_review_id"].isin(parents.index).all():
        raise ValueError("План генерации ссылается на отзывы за пределами Amazon train")
    if not (
        plan["source_review_id"].map(parents[TEXT]).eq(plan[TEXT]).all()
        and plan["source_review_id"].map(parents[LABEL]).eq(plan[LABEL]).all()
    ):
        raise ValueError("Тексты или метки оригиналов расходятся с планом генерации")
    for column in ("source_review_id", LABEL):
        if not synthetic["synthetic_id"].map(plan[column]).eq(synthetic[column]).all():
            raise ValueError(f"Синтетика расходится с планом генерации по {column}")

    def exclude(frame, mask, reason):
        dropped = frame.loc[mask, ["source", "review_id", "source_review_id"]].assign(reason=reason)
        return frame.loc[~mask].copy(), dropped

    # Тест фиксирован. Удаляем совпавшие тексты из обучения и все их парафразы.
    test_keys = set(test[TEXT].map(_text_key))
    train, train_dropped = exclude(train, train[TEXT].map(_text_key).isin(test_keys), "duplicate_of_test")
    real_keys = test_keys | set(train[TEXT].map(_text_key))
    manual_keys = manual[TEXT].map(_text_key)
    manual, manual_dropped = exclude(
        manual, manual_keys.isin(real_keys) | manual_keys.duplicated(), "duplicate_real_review"
    )
    synthetic, synthetic_orphans = exclude(
        synthetic, ~synthetic["source_review_id"].isin(train["review_id"]), "parent_removed"
    )
    synthetic_keys = synthetic[TEXT].map(_text_key)
    real_keys.update(manual[TEXT].map(_text_key))
    synthetic, synthetic_dropped = exclude(
        synthetic, synthetic_keys.isin(real_keys) | synthetic_keys.duplicated(), "duplicate_review"
    )
    exclusions = pd.concat(
        [train_dropped, manual_dropped, synthetic_orphans, synthetic_dropped], ignore_index=True
    )
    return TextData(train.reset_index(drop=True), test, manual, synthetic, exclusions)


def dataset_variants(data, amazon_train, include_matched=False, seed=SEED):
    synthetic = data.synthetic[data.synthetic["source_review_id"].isin(amazon_train["review_id"])]
    variants = {
        "base": amazon_train,
        "manual": pd.concat([amazon_train, data.thomann], ignore_index=True),
        "ai": pd.concat([amazon_train, synthetic], ignore_index=True),
        "combined": pd.concat([amazon_train, data.thomann, synthetic], ignore_index=True),
    }
    if include_matched:
        samples = []
        for label in CLASSES:
            available = synthetic[synthetic[LABEL].eq(label)]
            needed = int(data.thomann[LABEL].eq(label).sum())
            if len(available) < needed:
                raise ValueError(f"Мало парафразов класса {label} для контроля объёма")
            samples.append(available.sample(n=needed, random_state=seed))
        variants["ai_matched"] = pd.concat([amazon_train, *samples], ignore_index=True)
    return variants


def amazon_folds(amazon_train):
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for indices_train, indices_valid in splitter.split(
        amazon_train, amazon_train[LABEL], groups=amazon_train["asin"]
    ):
        train = amazon_train.iloc[indices_train]
        valid = amazon_train.iloc[indices_valid]
        if set(train[LABEL]) != set(CLASSES) or set(valid[LABEL]) != set(CLASSES):
            raise ValueError("В фолде представлены не все классы")
        yield train, valid


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
    }


@contextmanager
def _sample_rss(measurements):
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    samples = [initial_rss]
    stop = Event()

    def sample():
        while not stop.wait(0.01):
            samples.append(process.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        samples.append(process.memory_info().rss)
        mib = 1024 ** 2
        measurements["rss_peak_mib"] = max(samples) / mib
        measurements["rss_increase_mib"] = (max(samples) - initial_rss) / mib


def fit_one(train, model_name, epochs, validation=None):
    if epochs < 1:
        raise ValueError("Нужна хотя бы одна эпоха")
    estimator_class = {"logistic_sgd": SGDClassifier, "mlp": MLPClassifier}[model_name]
    estimator = estimator_class(**MODEL_PARAMS[model_name])
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    history = []
    measurements = {"n_train": len(train)}
    rng = np.random.default_rng(SEED)

    with _sample_rss(measurements):
        started = perf_counter()
        x_train = vectorizer.fit_transform(train[TEXT])
        fit_seconds = perf_counter() - started
        y_train = train[LABEL].to_numpy()
        if validation is not None:
            x_valid = vectorizer.transform(validation[TEXT])
            y_valid = validation[LABEL].to_numpy()
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(train))
            x_batch, y_batch = x_train[order], y_train[order]
            started = perf_counter()
            estimator.partial_fit(x_batch, y_batch, classes=CLASSES)
            fit_seconds += perf_counter() - started
            if validation is not None:
                row = {"epoch": epoch}
                for split, features, labels in (
                    ("train", x_train, y_train), ("valid", x_valid, y_valid)
                ):
                    probabilities = estimator.predict_proba(features)
                    predictions = estimator.classes_[probabilities.argmax(axis=1)]
                    row[f"{split}_loss"] = log_loss(labels, probabilities, labels=estimator.classes_)
                    row[f"{split}_accuracy"] = accuracy_score(labels, predictions)
                history.append(row)
        measurements["fit_seconds"] = fit_seconds
    return vectorizer, estimator, history, measurements


def noisy_texts(texts, level, seed=SEED):
    """Переставляет две соседние внутренние буквы в выбранных английских словах."""
    rng = random.Random(seed)

    def swap(match):
        word = match.group()
        selected = rng.random() < level
        position = rng.randrange(1, len(word) - 2)
        if selected:
            return word[:position] + word[position + 1] + word[position] + word[position + 2:]
        return word

    return [re.sub(r"\b[A-Za-z]{4,}\b", swap, text) for text in texts]
