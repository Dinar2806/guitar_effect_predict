"""Shared feature extraction and inference for the paired audio experiment."""

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal
from scipy.io import wavfile
from threadpoolctl import threadpool_limits
import torch
from torch import nn

CLASSES = ("Chorus", "Delay", "Distortion", "Reverb")
SAMPLE_RATE = 16_000
SECONDS = 2
N_FFT = 512
HOP = 256
N_MELS = 48
DB_FLOOR = -85.0
TARGET_RMS = 10 ** (-24 / 20)


def read_clip(path, start_seconds=0.0):
    """Read or pad a two-second mono window, with a matching listening preview."""
    if not np.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("Начало фрагмента должно быть неотрицательным числом")
    rate, pcm = wavfile.read(path)
    samples = pcm.astype(np.float32)
    if pcm.dtype.kind == "u":
        midpoint = (np.iinfo(pcm.dtype).max + 1) / 2
        samples = (samples - midpoint) / midpoint
    elif pcm.dtype.kind == "i":
        samples /= -np.iinfo(pcm.dtype).min
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    start = round(start_seconds * rate)
    samples = samples[start:start + rate * SECONDS]
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"WAV не содержит корректного сигнала после {start_seconds:g} с: {path}")
    if rate != SAMPLE_RATE:
        factor = Fraction(SAMPLE_RATE, rate)
        samples = signal.resample_poly(samples, factor.numerator, factor.denominator)
    size = SECONDS * SAMPLE_RATE
    return np.pad(samples[:size], (0, max(0, size - len(samples))))


def mel_filter():
    def hz_to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edge_mel = np.linspace(hz_to_mel(40), hz_to_mel(SAMPLE_RATE / 2), N_MELS + 2)
    edges = 700 * (10 ** (edge_mel / 2595) - 1)
    bins = fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    rising = (bins[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - bins[None, :]) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


MEL = mel_filter()
WINDOW = signal.windows.hann(N_FFT, sym=False).astype(np.float32)


def features(samples):
    centered = samples - samples.mean()
    rms = np.sqrt(np.mean(centered ** 2))
    if rms <= 1e-8:
        raise ValueError("Этот фрагмент WAV практически не содержит сигнала")
    normalized = centered * (TARGET_RMS / rms)
    padded = np.pad(normalized, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    power = (np.abs(fft.rfft(frames * WINDOW, axis=-1)) / WINDOW.sum()) ** 2
    db = 10 * np.log10(np.maximum(power @ MEL.T, 10 ** (DB_FLOOR / 10)))
    return np.ascontiguousarray((db.T.clip(DB_FLOOR, 0) - DB_FLOOR) / -DB_FLOOR)


def to_db(values):
    return values * -DB_FLOOR + DB_FLOOR


def mel_to_waveform(mel_db, input_waveform):
    """Approximate the predicted mel spectrum as a mono waveform for playback."""
    spectrum_options = {"window": WINDOW, "nperseg": N_FFT, "noverlap": N_FFT - HOP}
    _, _, observed = signal.stft(input_waveform, boundary="even", padded=False, **spectrum_options)
    if mel_db.shape != (N_MELS, observed.shape[-1]) or not np.isfinite(mel_db).all():
        raise ValueError("Размер или значения мел-спектрограммы не подходят для воспроизведения")

    mel_power = np.maximum(10 ** (mel_db.astype(np.float32) / 10) - 10 ** (DB_FLOOR / 10), 0)
    # Estimate nonnegative linear-bin power by accelerated projected gradient.
    with threadpool_limits(limits=1, user_api="blas"):
        step = 1 / (MEL @ MEL.T).sum(axis=1).max()
        power = np.zeros(observed.shape, dtype=np.float32)
        search = power
        momentum = 1.0
        for _ in range(64):
            estimate = np.maximum(search - step * (MEL.T @ (MEL @ search - mel_power)), 0)
            next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
            search = estimate + (momentum - 1) / next_momentum * (estimate - power)
            power, momentum = estimate, next_momentum

    magnitude = np.sqrt(power)
    # Use the input phase as a starting point for Griffin–Lim projections.
    spectrum = magnitude * np.exp(1j * np.angle(observed))
    for _ in range(32):
        _, waveform = signal.istft(spectrum, **spectrum_options)
        _, _, consistent = signal.stft(waveform, boundary="even", padded=False, **spectrum_options)
        spectrum = magnitude * np.exp(1j * np.angle(consistent))
    _, waveform = signal.istft(spectrum, **spectrum_options)
    return waveform


def restore_with_input_phase(mel_db, input_waveform, *, strength=1.0, smoothing_ms=16.0):
    """Apply the model's spectral correction while preserving the input phase."""
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Сила коррекции должна быть от 0 до 1")
    if not np.isfinite(smoothing_ms) or smoothing_ms < 0:
        raise ValueError("Сглаживание должно быть неотрицательным")

    observed_db = to_db(features(input_waveform))
    if mel_db.shape != observed_db.shape or not np.isfinite(mel_db).all():
        raise ValueError("Размер или значения мел-спектрограммы не подходят для воспроизведения")
    spectrum_options = {"window": WINDOW, "nperseg": N_FFT, "noverlap": N_FFT - HOP}
    _, _, observed = signal.stft(input_waveform, boundary="even", padded=False, **spectrum_options)

    # Limit boosts in weak bands and smooth the correction rather than the signal.
    correction = np.clip(mel_db - observed_db, -24, 6) * strength
    if smoothing_ms > 0:
        sigma_frames = smoothing_ms * SAMPLE_RATE / (1000 * HOP)
        correction = ndimage.gaussian_filter1d(correction, sigma_frames, axis=1, mode="nearest")
    weights = MEL.sum(axis=0)[:, None]
    correction_fft = np.divide(
        MEL.T @ correction, weights, out=np.zeros(observed.shape, dtype=np.float32),
        where=weights > 0,
    )
    _, waveform = signal.istft(observed * 10 ** (correction_fft / 20), **spectrum_options)
    return waveform[:len(input_waveform)]


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.filter = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, groups=width),
            nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=1), nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return torch.nn.functional.gelu(x + self.filter(x))


class PairedCNN(nn.Module):
    """A shared temporal encoder, a classifier and a residual spectral regressor."""

    def __init__(self, width=48, n_classes=len(CLASSES)):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(N_MELS, width, kernel_size=1),
            *[TemporalBlock(width, dilation) for dilation in (1, 2, 4)],
        )
        self.classifier = nn.Linear(width * 2, n_classes)
        self.regressor = nn.Conv1d(width, N_MELS, kernel_size=1)
        nn.init.zeros_(self.regressor.weight)
        nn.init.zeros_(self.regressor.bias)

    def forward(self, x):
        encoded = self.encoder(x)
        pooled = torch.cat((encoded.mean(dim=-1), encoded.std(dim=-1, unbiased=False)), dim=1)
        return self.classifier(pooled), (x + self.regressor(encoded)).clamp(0, 1)


def predict_wav(wav_path, checkpoint_path, start_seconds=0.0):
    # This file is written by train.py. Loading tensor weights requires no pickled model class.
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = PairedCNN(width=checkpoint["width"], n_classes=len(classes)).eval()
    model.load_state_dict(checkpoint["state_dict"])
    waveform = read_clip(Path(wav_path), start_seconds)
    observed = features(waveform)
    with torch.inference_mode():
        logits, clean = model(torch.from_numpy(observed)[None])
    probabilities = logits[0].softmax(dim=0).numpy()
    return waveform, to_db(observed), to_db(clean[0].numpy()), dict(zip(classes, probabilities))
