from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
EPS = 1e-10


def load_audio(path):
    """Read a clip as 16 kHz mono."""
    signal, rate = sf.read(path, dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    if rate != SAMPLE_RATE:
        step = gcd(rate, SAMPLE_RATE)
        signal = resample_poly(signal, SAMPLE_RATE // step, rate // step)
    return signal.astype(np.float32)


def white_noise(length, rng):
    return rng.standard_normal(length).astype(np.float32)


def pink_noise(length, rng):
    """Noise whose power falls as 1/f."""
    spectrum = np.fft.rfft(rng.standard_normal(length))
    spectrum /= np.sqrt(np.maximum(np.arange(len(spectrum)), 1))
    return np.fft.irfft(spectrum, n=length).astype(np.float32)


def babble_noise(paths, rng, talkers=6, seconds=60):
    """Mix several speakers into one background track."""
    length = seconds * SAMPLE_RATE
    mix = np.zeros(length, dtype=np.float32)
    for _ in range(talkers):
        track = np.zeros(0, dtype=np.float32)
        while len(track) < length:
            clip = load_audio(paths[rng.integers(len(paths))])
            track = np.concatenate([track, clip / (clip.std() + EPS)])
        mix += track[:length]
    return mix / talkers


def add_noise(signal, noise, snr_db):
    """Scale the noise so that the mixture has the requested SNR."""
    signal_power = np.mean(signal**2)
    noise_power = np.mean(noise**2) + EPS
    gain = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    return (signal + gain * noise).astype(np.float32)


def add_babble(signal, babble, snr_db, rng):
    """Add a random part of the babble track to the clip."""
    start = rng.integers(len(babble))
    noise = np.take(babble, np.arange(start, start + len(signal)), mode="wrap")
    return add_noise(signal, noise, snr_db)


def clip_peaks(signal, level):
    """Cut everything above a fraction of the peak."""
    limit = level * np.abs(signal).max()
    return np.clip(signal, -limit, limit)


def lower_volume(signal, gain_db):
    """Record the clip too quietly: lower the gain, then round to 16 bits."""
    quiet = signal * 10 ** (gain_db / 20)
    return (np.round(quiet * 32768) / 32768).astype(np.float32)


def degrade(signal, kind, rng):
    """Apply one known problem to a clip."""
    if kind == "white":
        return add_noise(signal, white_noise(len(signal), rng), rng.uniform(0, 15))
    if kind == "pink":
        return add_noise(signal, pink_noise(len(signal), rng), rng.uniform(0, 15))
    if kind == "clipping":
        return clip_peaks(signal, rng.uniform(0.1, 0.4))
    if kind == "quiet":
        return lower_volume(signal, rng.uniform(-45, -30))
    raise ValueError(f"unknown degradation: {kind}")
