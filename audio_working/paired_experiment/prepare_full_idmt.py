"""Index the local IDMT guitar archive and preserve the earlier 600-pair test."""

import csv
from collections import Counter
from filecmp import cmp
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "dataset"
BASE = HERE.parent / "IDMT-SMT-Subset-3000 (2)" / "paired_audio_3000.csv"
BASE_SPLIT = HERE / "results" / "baseline_12" / "split.csv"
COMPARE = {"Chorus": "Chorus", "FeedbackDelay": "Delay", "SlapbackDelay": "Delay",
           "Distortion": "Distortion", "Overdrive": "Distortion", "Reverb": "Reverb"}
SOURCES = {
    "monophon": [ROOT / "Gitarre monophon" / "Samples", ROOT / "Gitarre monophon2" / "Samples"],
    "polyphon": [ROOT / "Gitarre polyphon" / "Samples", ROOT / "Gitarre polyphon2",
                 ROOT / "Gitarre_polyphon2" / "Gitarre polyphon2"],
}
FIELDS = ["processed_path", "clean_path", "mode", "effect", "fx_type", "source_group"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def group(path):
    return "-".join(path.stem.split("-")[:2])


def indexes():
    rows = []
    duplicates = 0
    for mode, sources in SOURCES.items():
        effects = {}
        for source in sources:
            for folder in sorted(source.iterdir()):
                if not folder.is_dir() or not next(folder.glob("*.wav"), None):
                    continue
                if folder.name in effects:
                    previous = effects[folder.name]
                    pairs = sorted(folder.glob("*.wav"))
                    if {p.name for p in pairs} != {p.name for p in previous.glob("*.wav")} or any(
                        not cmp(p, previous / p.name, shallow=False) for p in pairs
                    ):
                        raise ValueError(f"Несовпадающие копии папки {folder}")
                    duplicates += len(pairs)
                    continue
                effects[folder.name] = folder
        if len(effects) != 12:
            raise ValueError(f"{mode}: ожидалось 11 эффектов и NoFX")
        mode_dir = ROOT / mode
        mode_dir.mkdir(exist_ok=True)
        for effect, folder in effects.items():
            link = mode_dir / ("Clean" if effect == "NoFX" else effect)
            if not link.is_symlink() and not link.exists():
                link.symlink_to(Path("..") / folder.relative_to(ROOT), target_is_directory=True)
            if link.resolve() != folder.resolve():
                raise ValueError(f"Путь {link} ведёт в другую папку")
        clean = {group(p): p.name for p in effects["NoFX"].glob("*.wav")}
        if len(clean) != sum(1 for _ in effects["NoFX"].glob("*.wav")):
            raise ValueError(f"{mode}: несколько NoFX в одной группе")
        for effect, folder in sorted(effects.items()):
            if effect == "NoFX":
                continue
            for path in sorted(folder.glob("*.wav")):
                key = group(path)
                rows.append(dict(processed_path=f"{mode}/{effect}/{path.name}",
                                 clean_path=f"{mode}/Clean/{clean[key]}",
                                 mode=mode, effect=effect, fx_type=effect, source_group=key))
    return rows, duplicates


def comparison(rows):
    subset = read_rows(BASE)
    split = read_rows(BASE_SPLIT)
    lookup = {(row["mode"], Path(row["processed_path"]).name): row for row in rows}
    old = {row["processed_path"]: row for row in subset}
    group_folds, shared = {}, {}
    for row in split:
        original = old[row["processed_path"]]
        current = lookup[row["mode"], Path(row["processed_path"]).name]
        if (current["source_group"], COMPARE[current["fx_type"]]) != (row["source_group"], row["effect"]):
            raise ValueError(f"Метки различаются для {row['processed_path']}")
        for key in ("processed_path", "clean_path"):
            if not cmp(BASE.parent / original[key], ROOT / current[key], shallow=False):
                raise ValueError(f"WAV отличается от старой выборки: {original[key]}")
        fold = int(row["fold"])
        if group_folds.setdefault(row["source_group"], fold) != fold:
            raise ValueError("Группа попала в разные фолды")
        shared[current["processed_path"]] = row["processed_path"]

    for mode in SOURCES:
        new_groups = sorted({row["source_group"] for row in rows
                             if row["mode"] == mode and row["source_group"] not in group_folds})
        group_folds.update({key: index % 5 + 1 for index, key in enumerate(new_groups)})

    assignments = []
    for row in rows:
        path = row["processed_path"]
        key = row["source_group"]
        fold = group_folds[key]
        if fold == 0 and path not in shared:
            fold = -1
        assignments.append({k: row[k] for k in ("processed_path", "source_group", "mode", "effect")}
                           | {"fold": fold, "noise_key": shared.get(path, path)})
    if sum(row["fold"] == 0 for row in assignments) != 600:
        raise ValueError("Ожидались прежние 600 тестовых пар")
    return assignments


def main():
    rows, duplicates = indexes()
    comparable = [row | {"effect": COMPARE[row["effect"]]} for row in rows if row["effect"] in COMPARE]
    assignments = comparison(comparable)
    write_rows(ROOT / "paired_idmt_full.csv", FIELDS, rows)
    write_rows(ROOT / "paired_idmt_4classes.csv", FIELDS, comparable)
    write_rows(ROOT / "split_idmt_4classes.csv", list(assignments[0]), assignments)
    print(f"Все эффекты: {len(rows)} пар. Четыре класса: {len(comparable)} пар.")
    print(f"Проверено повторных WAV: {duplicates}. Разбиение: {dict(Counter(r['fold'] for r in assignments))}.")


if __name__ == "__main__":
    main()
