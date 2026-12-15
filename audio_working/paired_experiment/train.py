"""Train and evaluate the paired audio models with optional enrichment."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from scipy.io import wavfile
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from audio_model import CLASSES, DB_FLOOR, HOP, N_FFT, N_MELS, SAMPLE_RATE, SECONDS
from audio_model import PairedCNN, features, read_clip

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "IDMT-SMT-Subset-3000 (2)" / "paired_audio_3000.csv"
DEFAULT_OUT = HERE / "results" / "baseline"
MANUAL_OUT = HERE / "results" / "manual_temp"
SYNTHETIC_OUT = HERE / "results" / "synthetic_freepats"
COMBINED_OUT = HERE / "results" / "combined_freepats"
SEED = 42
WIDTH = 48
LR = 0.001
REGRESSION_WEIGHT = 6.0
ALL_EFFECTS = ("Chorus", "Distortion", "EQ", "FeedbackDelay", "Flanger", "Overdrive",
               "Phaser", "Reverb", "SlapbackDelay", "Tremolo", "Vibrato")


def load_manifest(path, classes=CLASSES):
    frame = pd.read_csv(path, dtype={"source_group": str})
    required = ["processed_path", "clean_path", "mode", "effect", "source_group"]
    if frame.empty or frame[required].isna().any().any() or frame["processed_path"].duplicated().any():
        raise ValueError("Проверьте пути, метки и дубликаты в манифесте")
    if set(frame["effect"]) != set(classes):
        raise ValueError(f"В манифесте нужны классы: {', '.join(classes)}")
    if frame.groupby("source_group")["clean_path"].nunique().gt(1).any():
        raise ValueError("Для каждой группы нужен один чистый эталон")
    if frame.groupby("clean_path")["source_group"].nunique().gt(1).any():
        raise ValueError("Чистый эталон принадлежит нескольким группам")
    return frame


def grouped_splits(frame):
    strata = frame["mode"] + ":" + frame["effect"]
    groups = frame["source_group"]
    positions = np.arange(len(frame))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev, test = next(splitter.split(positions, strata, groups))
    cv = [
        (dev[train], dev[valid])
        for train, valid in splitter.split(dev, strata.iloc[dev], groups.iloc[dev])
    ]
    assignments = frame[["processed_path", "source_group", "mode", "effect"]].copy()
    assignments["fold"] = 0
    for fold, (train, valid) in enumerate(cv, 1):
        for left, right in ((train, valid), (valid, test), (train, test)):
            if not set(groups.iloc[left]).isdisjoint(groups.iloc[right]):
                raise ValueError("Группа пересекает границы разбиения")
        assignments.loc[valid, "fold"] = fold
    if not np.array_equal(np.flatnonzero(assignments["fold"].eq(0)), test):
        raise ValueError("Проверочные фолды покрывают обучающую часть с ошибкой")
    return dev, test, cv, assignments


def reference_splits(frame, path, allow_excluded=False):
    assignments = pd.read_csv(path, dtype={"source_group": str})
    columns = ["processed_path", "source_group", "mode", "effect"]
    expected_folds = set(range(6))
    if allow_excluded and -1 in assignments["fold"].values:
        expected_folds.add(-1)
    if not assignments[columns].equals(frame[columns]) or set(assignments["fold"]) != expected_folds:
        raise ValueError("Разбиение базового прогона не соответствует текущему манифесту")
    if assignments.loc[assignments["fold"] >= 0].groupby("source_group")["fold"].nunique().gt(1).any():
        raise ValueError("Базовое разбиение содержит пересекающиеся группы")
    fold = assignments["fold"].to_numpy()
    dev, test = np.flatnonzero(fold > 0), np.flatnonzero(fold == 0)
    cv = [(dev[fold[dev] != i], dev[fold[dev] == i]) for i in range(1, 6)]
    return dev, test, cv, assignments


def audio_keys(frame, root):
    keys = set()
    for path in sorted(set(frame["processed_path"]) | set(frame["clean_path"])):
        rate, samples = wavfile.read(root / path)
        keys.add((rate, samples.shape, samples.dtype.str, hashlib.sha256(samples.tobytes()).digest()))
    return keys


def load_features(frame, root):
    clean_cache = {}
    shape = (len(frame), N_MELS, SAMPLE_RATE * SECONDS // HOP + 1)
    observed, targets = np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float32)
    for i, row in enumerate(frame.itertuples(index=False)):
        if row.clean_path not in clean_cache:
            clean_cache[row.clean_path] = features(read_clip(root / row.clean_path))
        observed[i] = features(read_clip(root / row.processed_path))
        targets[i] = clean_cache[row.clean_path]
    return observed, targets


def pooled_stats(x):
    return np.concatenate([x.mean(axis=-1), x.std(axis=-1)], axis=1)


def predict(model, x, device, batch_size):
    model.eval()
    labels, targets = [], []
    with torch.inference_mode():
        for batch in torch.from_numpy(x).split(batch_size):
            logits, clean = model(batch.to(device))
            labels.append(logits.cpu())
            targets.append(clean.cpu().numpy())
    return torch.cat(labels), np.concatenate(targets)


def metrics(y, predicted, target, restored, labels):
    errors = (restored - target) * -DB_FLOOR
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)),
        "mae_db": float(np.abs(errors).mean(dtype=np.float64)),
        "rmse_db": float(np.sqrt(np.square(errors).mean(dtype=np.float64))),
    }


def fit_cnn(x, y, target, args, device, labels, validation=None):
    torch.manual_seed(SEED)
    model = PairedCNN(width=WIDTH, n_classes=len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(target)),
        batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    curve = []
    fit_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        train_loss, correct = 0.0, 0
        for inputs, labels, clean in loader:
            inputs, labels, clean = (tensor.to(device) for tensor in (inputs, labels, clean))
            optimizer.zero_grad(set_to_none=True)
            logits, restored = model(inputs)
            loss = F.cross_entropy(logits, labels) + REGRESSION_WEIGHT * F.l1_loss(restored, clean)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(inputs)
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        fit_seconds += perf_counter() - start
        row = {"epoch": epoch, "train_loss": train_loss / len(y), "train_accuracy": correct / len(y)}
        if validation is not None:
            valid_x, valid_y, valid_target = validation
            logits, restored = predict(model, valid_x, device, args.batch_size)
            row.update({
                "valid_loss": F.cross_entropy(logits, torch.from_numpy(valid_y)).item()
                + REGRESSION_WEIGHT * np.abs(restored - valid_target).mean().item(),
                **{f"valid_{name}": val for name, val in
                   metrics(valid_y, logits.argmax(1).numpy(), valid_target, restored, labels).items()},
            })
        curve.append(row)
    return model, curve, fit_seconds


def evaluate_pair(baseline, model, x, y, targets, device, batch_size):
    logits, restored = predict(model, x, device, batch_size)
    return {
        "logistic_identity": (baseline.predict(pooled_stats(x)), x),
        "paired_cnn": (logits.argmax(dim=1).numpy(), restored),
    }


def noisy_features(paths, root, snr_db, noise_keys=None):
    result = []
    for path, key in zip(paths, paths if noise_keys is None else noise_keys):
        samples = read_clip(root / path)
        seed = int.from_bytes(hashlib.sha256(f"{SEED}:{key}".encode()).digest()[:8], "little")
        noise = np.random.default_rng(seed).standard_normal(len(samples)).astype(np.float32)
        scale = np.linalg.norm(samples) / np.linalg.norm(noise) * 10 ** (-snr_db / 20)
        result.append(features(samples + noise * scale))
    return np.stack(result)


def run(args, out):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    classes = ALL_EFFECTS if args.all_effects else CLASSES
    labels = np.arange(len(classes))
    frame = load_manifest(args.manifest, classes)
    y = frame["effect"].map({label: i for i, label in enumerate(classes)}).to_numpy(np.int64)
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    manifests = {
        kind: path for kind, path in (("manual", args.manual_manifest), ("synthetic", args.synthetic_manifest))
        if path is not None
    }
    additions = {}
    if args.split:
        dev, test, cv, assignments = reference_splits(frame, args.split, allow_excluded=True)
    elif not manifests:
        dev, test, cv, assignments = grouped_splits(frame)
    else:
        config = json.loads((args.reference / "config.json").read_text(encoding="utf-8"))
        parameters = {
            "manifest_sha256": manifest_hash, "epochs": args.epochs, "batch_size": args.batch_size,
            "seed": SEED, "adamw_lr": LR, "regression_weight": REGRESSION_WEIGHT, "width": WIDTH,
        }
        if any(config[key] != value for key, value in parameters.items()):
            raise ValueError("Данные или параметры отличаются от базового прогона")
        dev, test, cv, assignments = reference_splits(frame, args.reference / "split.csv")
        known_groups = set(frame["source_group"])
        known_audio = audio_keys(frame, args.manifest.parent)
        for kind, path in manifests.items():
            additional = load_manifest(path)
            groups = set(additional["source_group"])
            clips = audio_keys(additional, path.parent)
            if known_groups & groups or known_audio & clips:
                raise ValueError(f"{path}: группы или PCM совпадают с другим входным набором")
            known_groups.update(groups)
            known_audio.update(clips)
            additions[kind] = additional

    assignments.to_csv(out / "split.csv", index=False)
    counts = {kind: len(additions[kind]) if kind in additions else 0 for kind in ("manual", "synthetic")}
    extra_indices = np.arange(len(frame), len(frame) + sum(counts.values()))
    print(f"Обучающая часть: {len(dev)} + {counts['manual']} ручных + {counts['synthetic']} синтетических, "
          f"тест: {len(test)}. Устройство: {device}.", flush=True)
    start = perf_counter()
    x, clean = load_features(frame, args.manifest.parent)
    if additions:
        extra_features = [load_features(additional, manifests[kind].parent)
                          for kind, additional in additions.items()]
        x = np.concatenate([x, *(features for features, _ in extra_features)])
        clean = np.concatenate([clean, *(targets for _, targets in extra_features)])
        y = np.concatenate([y, *(additional["effect"].map(CLASSES.index).to_numpy(np.int64)
                                  for additional in additions.values())])
        del extra_features
    preprocess_seconds = perf_counter() - start
    print(f"Лог-мел-признаки подготовлены за {preprocess_seconds:.1f} с.", flush=True)

    def fit_baseline(indices):
        start = perf_counter()
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
        estimator.fit(pooled_stats(x[indices]), y[indices])
        return estimator, perf_counter() - start

    fold_metrics, curves, costs = [], [], []
    for fold, (train, valid) in enumerate(cv, 1):
        train = np.concatenate((train, extra_indices))
        baseline, baseline_seconds = fit_baseline(train)
        model, curve, fit_seconds = fit_cnn(x[train], y[train], clean[train], args, device, labels,
                                          validation=(x[valid], y[valid], clean[valid]))
        curves.extend(dict(row, fold=fold) for row in curve)
        for name, (predicted, restored) in evaluate_pair(
            baseline, model, x[valid], y[valid], clean[valid], device, args.batch_size
        ).items():
            fold_metrics.append(dict(model=name, fold=fold, **metrics(y[valid], predicted, clean[valid], restored, labels)))
        costs.extend([
            {"model": "paired_cnn", "fold": fold, "fit_seconds": fit_seconds},
            {"model": "logistic_identity", "fold": fold, "fit_seconds": baseline_seconds},
        ])
        print(f"Фолд {fold}/5, CNN macro-F1 {fold_metrics[-1]['macro_f1']:.3f}, "
              f"MAE {fold_metrics[-1]['mae_db']:.2f} дБ, {fit_seconds:.1f} с.", flush=True)

    final_train = np.concatenate((dev, extra_indices))
    baseline, baseline_seconds = fit_baseline(final_train)
    model, _, fit_seconds = fit_cnn(x[final_train], y[final_train], clean[final_train], args, device, labels)
    costs.extend([
        {"model": "paired_cnn", "fold": 0, "fit_seconds": fit_seconds},
        {"model": "logistic_identity", "fold": 0, "fit_seconds": baseline_seconds},
    ])
    torch.save({"classes": list(classes), "width": WIDTH, "state_dict": model.cpu().state_dict()},
               out / "paired_cnn.pt")
    model.to(device)

    test_metrics, test_subsets, predictions = [], [], []
    noise_keys = assignments.iloc[test]["noise_key"] if "noise_key" in assignments else None
    for condition, snr in (("clean", None), ("noise_20db", 20), ("noise_10db", 10)):
        inputs = x[test] if snr is None else noisy_features(frame.iloc[test]["processed_path"], args.manifest.parent, snr, noise_keys)
        for name, (predicted, restored) in evaluate_pair(
            baseline, model, inputs, y[test], clean[test], device, args.batch_size
        ).items():
            values = metrics(y[test], predicted, clean[test], restored, labels)
            test_metrics.append(dict(model=name, condition=condition, **values))
            if condition == "clean":
                per_record_mae = np.abs(restored - clean[test]).mean(axis=(1, 2)) * -DB_FLOOR
                predictions.append(frame.iloc[test][["processed_path", "source_group", "mode", "effect"]].assign(
                    model=name, predicted=[classes[i] for i in predicted], mae_db=per_record_mae
                ))
                for column in ("mode", "effect"):
                    for value in sorted(frame[column].unique()):
                        mask = frame.iloc[test][column].eq(value).to_numpy()
                        test_subsets.append({
                            "model": name, "by": column, "value": value, "n": int(mask.sum()),
                            "accuracy": float(accuracy_score(y[test][mask], predicted[mask])),
                            "mae_db": float(per_record_mae[mask].mean()),
                        })
                pd.DataFrame(confusion_matrix(y[test], predicted, labels=labels),
                             index=classes, columns=classes).to_csv(out / f"confusion_{name}.csv")

    cv_table = pd.DataFrame(fold_metrics)
    cv_summary = (
        cv_table.melt(id_vars=["model", "fold"], var_name="metric", value_name="value")
        .groupby(["model", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    )
    margin = t.ppf(.975, cv_summary["count"] - 1) * cv_summary["std"] / np.sqrt(cv_summary["count"])
    cv_summary["ci95_low"] = cv_summary["mean"] - margin
    cv_summary["ci95_high"] = cv_summary["mean"] + margin
    tables = {"cv_metrics": cv_table, "cv_summary": cv_summary, "learning_curves": pd.DataFrame(curves),
              "test_metrics": pd.DataFrame(test_metrics), "costs": pd.DataFrame(costs),
              "test_subsets": pd.DataFrame(test_subsets), "test_predictions": pd.concat(predictions)}
    for filename, table in tables.items():
        table.to_csv(out / f"{filename}.csv", index=False)
    memory = psutil.Process().memory_info().rss / 1024**2
    metadata = {
        "classes": classes, "seed": SEED, "epochs": args.epochs, "batch_size": args.batch_size,
        "adamw_lr": LR, "regression_weight": REGRESSION_WEIGHT, "width": WIDTH, "device": str(device),
        "threads": args.threads, "n_dev": len(dev), "n_test": len(test),
        "manifest_sha256": manifest_hash, "n_manual": counts["manual"],
        "n_synthetic": counts["synthetic"], "n_final_train": len(final_train),
        "audio": {"sample_rate": SAMPLE_RATE, "seconds": SECONDS, "n_fft": N_FFT, "hop": HOP,
                  "n_mels": N_MELS, "db_floor": DB_FLOOR, "target_rms_dbfs": -24},
        "preprocess_seconds": preprocess_seconds, "rss_end_mib": memory,
        "versions": {package: version(package) for package in
                     ("torch", "numpy", "scipy", "scikit-learn", "pandas", "psutil")},
    }
    for kind, path in manifests.items():
        metadata[f"{kind}_manifest"] = path.name
        metadata[f"{kind}_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(tables["test_metrics"].round(3).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--manual-manifest", type=Path, help="Дополнительные пары только для обучения")
    parser.add_argument("--synthetic-manifest", type=Path, help="Синтетические пары только для обучения")
    parser.add_argument("--reference", type=Path, default=DEFAULT_OUT, help="Базовый прогон для фиксации разбиения")
    parser.add_argument("--split", type=Path, help="Готовое разбиение; -1 обозначает исключённые пары")
    parser.add_argument("--all-effects", action="store_true", help="11 исходных типов эффектов IDMT")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if (args.split or args.all_effects) and (args.manual_manifest or args.synthetic_manifest):
        parser.error("Отдельный прогон IDMT использует только основной манифест")
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch-size и threads должны быть положительными")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("PyTorch не видит CUDA")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    default_outputs = {(False, False): DEFAULT_OUT, (True, False): MANUAL_OUT,
                       (False, True): SYNTHETIC_OUT, (True, True): COMBINED_OUT}
    args.out = (args.out or default_outputs[(bool(args.manual_manifest), bool(args.synthetic_manifest))]).resolve()
    if args.out.exists():
        parser.error(f"{args.out} уже существует. Укажите новую папку через --out")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp, threadpool_limits(limits=1, user_api="blas"):
        staging = Path(temp) / "run"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.out)
    print(f"Результаты: {args.out}")


if __name__ == "__main__":
    main()
