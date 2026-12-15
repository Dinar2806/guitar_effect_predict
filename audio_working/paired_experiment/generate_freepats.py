"""Build paired guitar audio with dry FreePats FSBS samples and Pedalboard effects."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from pedalboard import Chorus, Delay, Distortion, Reverb
from pedalboard.io import AudioFile
from scipy import signal
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "IDMT-Synthetic-FreePats"
BANK_PAGE = "https://freepats.zenvoid.org/ElectricGuitar/clean-electric-guitar.html"
RATE = 44_100
SECONDS = 2
LENGTH = RATE * SECONDS
SEED = 42

# Low to high pitches for standard guitar chord voicings.
VOICINGS = {
    "E major": (40, 47, 52, 56, 59, 64),
    "E minor": (40, 47, 52, 55, 59, 64),
    "A major": (45, 52, 57, 61, 64),
    "A minor": (45, 52, 57, 60, 64),
    "D major": (50, 57, 62, 66),
    "D minor": (50, 57, 62, 65),
    "G major": (43, 47, 50, 55, 59, 67),
    "C major": (48, 52, 55, 60, 64),
    "B minor": (47, 54, 59, 62, 66),
    "F major": (41, 48, 53, 57, 60, 65),
    "A sus2": (45, 52, 57, 59, 64),
    "D sus4": (50, 57, 62, 67),
}

# The first parameter varies across three bands. The remaining parameters vary within each band.
EFFECTS = {
    "Chorus": (Chorus, {"depth": (.16, .55), "rate_hz": (.4, 2.2), "centre_delay_ms": (6, 9),
                        "feedback": (.05, .24), "mix": (.25, .6)}),
    "Delay": (Delay, {"delay_seconds": (.10, .45), "feedback": (.16, .53), "mix": (.24, .56)}),
    "Distortion": (Distortion, {"drive_db": (12, 31)}),
    "Reverb": (Reverb, {"room_size": (.22, .82), "damping": (.30, .65),
                        "wet_level": (.23, .48), "dry_level": (.66, .90)}),
}


def bank_samples(mapping):
    samples = {}
    pitch = None
    pattern = re.compile(r"^\s*(pitch_keycenter|sample)\s*=\s*(.*?)\s*$")
    for line in mapping.read_text(encoding="utf-8-sig").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        key, value = match.groups()
        if key == "pitch_keycenter":
            pitch = int(value)
        else:
            path = mapping.parent / value.replace("\\", "/")
            if pitch is None or not path.is_file():
                raise ValueError(f"В SFZ нет ноты или файла для {value}")
            samples[path] = pitch
    if not samples:
        raise ValueError(f"В {mapping} не найдены гитарные семплы")
    return sorted(samples.items())


@lru_cache(maxsize=256)
def read_note(path, shift):
    with AudioFile(str(path)) as clip:
        sample_rate = int(clip.samplerate)
        raw = clip.read(round(sample_rate * 2.35)).mean(axis=0)
    ratio = Fraction(RATE / sample_rate * 2 ** (-shift / 12)).limit_denominator(1024)
    data = signal.resample_poly(raw, ratio.numerator, ratio.denominator)
    threshold = .015 * np.max(np.abs(data))
    active = np.flatnonzero(np.abs(data) > threshold)
    if not len(active):
        raise ValueError(f"Пустой семпл: {path}")
    start = max(0, int(active[0]) - round(.004 * RATE))
    return data[start:start + LENGTH]


def clean_plan(samples, per_mode, rng):
    permutation = rng.permutation(len(samples))
    for index in range(per_mode):
        cycle, offset = divmod(index, len(samples))
        path, pitch = samples[permutation[offset]]
        shift = ((cycle + 1) // 2) * (1 if cycle % 2 else -1)
        yield "monophon", None, [(path, pitch, pitch + shift, 0, 1.0)]

    for index in range(per_mode):
        name, notes = list(VOICINGS.items())[index % len(VOICINGS)]
        direction = notes if rng.integers(0, 2) else tuple(reversed(notes))
        spacing = rng.uniform(.002, .010)
        tracks = []
        for string, note in enumerate(direction):
            distance = min(abs(root - note) for _, root in samples)
            nearby = [(path, pitch) for path, pitch in samples if abs(pitch - note) == distance]
            path, pitch = nearby[rng.integers(len(nearby))]
            delay = round(string * spacing * RATE)
            tracks.append((path, pitch, note, delay, float(rng.uniform(.8, 1.2))))
        yield "polyphon", name, tracks


def render_clean(tracks):
    result = np.zeros(LENGTH, dtype=np.float32)
    for path, pitch, note, delay, gain in tracks:
        part = read_note(path, note - pitch)[:LENGTH - delay]
        result[delay:delay + len(part)] += part * gain
    result -= result.mean()
    result[-1323:] *= np.linspace(1, 0, 1323, dtype=np.float32)
    peak = np.max(np.abs(result))
    if not np.isfinite(peak) or peak < 1e-8:
        raise ValueError("Исходник не содержит пригодного сигнала")
    return result * (.42 / peak)


def write_pcm(path, samples):
    if samples.shape != (LENGTH,) or not np.isfinite(samples).all():
        raise ValueError(f"Некорректный сигнал: {path}")
    peak = np.max(np.abs(samples))
    if peak < 1e-8:
        raise ValueError(f"Тихий сигнал: {path}")
    pcm = np.rint(samples * min(1., .98 / peak) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, RATE, pcm)
    return pcm


def effect_parameters(ranges, tier, rng):
    values = {}
    for parameter, (low, high) in ranges.items():
        draw = rng.uniform((tier - 1) / 3, tier / 3) if not values else rng.random()
        values[parameter] = round(low + draw * (high - low), 5)
    return values


def build(mapping, output, per_mode, seed):
    samples = bank_samples(mapping)
    source_rng = np.random.default_rng(seed)
    effect_rng = np.random.default_rng(seed + 1)
    columns = ["processed_path", "clean_path", "mode", "effect", "fx_type", "midi_note",
               "source_group", "preset", "fx_parameters"]
    manifest = output / "paired_synthetic.csv"
    provenance = []
    counts = Counter()

    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for mode, chord, tracks in clean_plan(samples, per_mode, source_rng):
            counts[mode] += 1
            group = f"freepats_{mode}_{counts[mode]:04d}"
            dry = Path(mode) / "Clean" / f"{group}.wav"
            pcm = write_pcm(output / dry, render_clean(tracks))
            waveform = pcm.astype(np.float32) / 32768
            provenance.append({
                "source_group": group, "clean_path": dry.as_posix(), "mode": mode, "chord": chord,
                "notes": [{"path": path.relative_to(mapping.parent).as_posix(), "midi_source": pitch,
                           "midi_target": note, "offset_samples": delay, "gain": gain}
                          for path, pitch, note, delay, gain in tracks],
            })
            for effect, (plugin, ranges) in EFFECTS.items():
                for preset in (1, 2, 3):
                    settings = effect_parameters(ranges, preset, effect_rng)
                    wet = Path(mode) / effect / f"{group}_{effect.lower()}_{preset}.wav"
                    processed = plugin(**settings)(waveform.copy(), RATE)
                    write_pcm(output / wet, processed)
                    writer.writerow({
                        "processed_path": wet.as_posix(), "clean_path": dry.as_posix(), "mode": mode,
                        "effect": effect, "fx_type": effect, "midi_note": tracks[0][2] if chord is None else "",
                        "source_group": group, "preset": preset, "fx_parameters": json.dumps(settings),
                    })

    config = {
        "source": "FreePats FSBS Electric Guitar Direct, 2022-09-11", "source_url": BANK_PAGE,
        "license": "CC0-1.0", "sfz_sha256": hashlib.sha256(mapping.read_bytes()).hexdigest(),
        "available_raw_samples": len(samples), "seed": seed, "sample_rate": RATE, "seconds": SECONDS,
        "clean_counts": dict(counts), "n_pairs": sum(counts.values()) * len(EFFECTS) * 3,
        "versions": {package: version(package) for package in ("numpy", "scipy", "pedalboard")},
    }
    for name, body in (("config.json", config), ("clean_sources.json", provenance)):
        (output / name).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Готово: {sum(counts.values())} чистых клипов, {config['n_pairs']} пар.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sfz", required=True, type=Path, help="SFZ из архива FreePats Direct")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-mode", type=int, default=125)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.per_mode < 1 or args.seed < 0:
        parser.error("--per-mode должен быть положительным, --seed неотрицательным")
    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} уже существует. Выберите другую папку через --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        build(args.sfz.resolve(), staging, args.per_mode, args.seed)
        staging.rename(out)
    print(out)


if __name__ == "__main__":
    main()
