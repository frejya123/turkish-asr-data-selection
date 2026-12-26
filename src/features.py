"""STFT, MFCC and LPC analysis written directly in NumPy."""

import numpy as np

from src.audio import EPS, SAMPLE_RATE

FRAME = 400          # 25 ms
HOP = 160            # 10 ms
FFT_SIZE = 512
MEL_BANDS = 26
CEPSTRA = 13
LPC_ORDER = 16
REFLECTIONS = 8      # reflection coefficients kept as features


def split_frames(signal):
    """Cut the signal into overlapping frames, one per row."""
    if len(signal) < FRAME:
        signal = np.pad(signal, (0, FRAME - len(signal)))
    count = 1 + (len(signal) - FRAME) // HOP
    starts = HOP * np.arange(count)
    return signal[starts[:, None] + np.arange(FRAME)]


def hann_window(length):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)


def power_spectrogram(frames):
    return np.abs(np.fft.rfft(frames * hann_window(FRAME), n=FFT_SIZE)) ** 2


def mel_filterbank():
    """Triangular filters spaced evenly on the mel scale."""
    top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
    edges = 700 * (10 ** (np.linspace(0, top, MEL_BANDS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)

    filters = np.zeros((MEL_BANDS, len(bins)))
    for band in range(MEL_BANDS):
        left, centre, right = edges[band : band + 3]
        rising = (bins - left) / (centre - left)
        falling = (right - bins) / (right - centre)
        filters[band] = np.maximum(0, np.minimum(rising, falling))
    return filters


def dct_matrix(rows, size):
    """Orthonormal DCT-II, used to turn log-mel energies into cepstra."""
    n = np.arange(size)
    matrix = np.cos(np.pi * np.arange(rows)[:, None] * (n + 0.5) / size)
    matrix *= np.sqrt(2 / size)
    matrix[0] /= np.sqrt(2)
    return matrix


MEL = mel_filterbank()
DCT = dct_matrix(CEPSTRA, MEL_BANDS)


def mfcc(power):
    return np.log(power @ MEL.T + EPS) @ DCT.T


def spectral_flatness(power):
    """Geometric mean over arithmetic mean: near 1 for noise, near 0 for tones."""
    return np.exp(np.mean(np.log(power + EPS), axis=1)) / (power.mean(axis=1) + EPS)


def autocorrelation(frames):
    """Autocorrelation of each frame, computed through the power spectrum."""
    size = 2 * FRAME
    spectrum = np.fft.rfft(frames * hann_window(FRAME), n=size)
    return np.fft.irfft(np.abs(spectrum) ** 2, n=size)[:, :FRAME]


def levinson_durbin(autocorr, order):
    """Solve the LPC normal equations for all frames at once.

    Returns the predictor polynomial (first value 1), the reflection
    coefficients and the prediction error that is left after the last step.
    """
    count = len(autocorr)
    poly = np.zeros((count, order + 1))
    poly[:, 0] = 1
    reflection = np.zeros((count, order))
    error = autocorr[:, 0] * (1 + 1e-9) + EPS

    for m in range(1, order + 1):
        mismatch = np.sum(poly[:, :m] * autocorr[:, m:0:-1], axis=1)
        k = -mismatch / error
        poly[:, 1 : m + 1] += k[:, None] * poly[:, m - 1 :: -1][:, :m]
        reflection[:, m - 1] = k
        error = error * (1 - k**2)
    return poly, reflection, error


def lpc_envelope(poly, error):
    """Smooth spectrum described by the LPC model."""
    return error[:, None] / (np.abs(np.fft.rfft(poly, n=FFT_SIZE)) ** 2 + EPS)


def voiced_ratio(autocorr):
    """Share of frames with a clear pitch peak between 60 and 400 Hz."""
    lags = autocorr[:, SAMPLE_RATE // 400 : SAMPLE_RATE // 60]
    return np.mean(lags.max(axis=1) / (autocorr[:, 0] + EPS) > 0.3)


def clipped_ratio(signal):
    """Share of samples that sit at the peak level."""
    peak = np.abs(signal).max() + EPS
    return np.mean(np.abs(signal) > 0.99 * peak)


def summarize(name, values):
    """Mean and standard deviation over time, one pair per column."""
    values = values.reshape(len(values), -1)
    result = {}
    for i, column in enumerate(values.T):
        label = f"{name}_{i}" if values.shape[1] > 1 else name
        result[f"{label}_mean"] = column.mean()
        result[f"{label}_std"] = column.std()
    return result


def clip_features(signal):
    """Describe one clip. Feature names start with their group name."""
    signal = np.asarray(signal, dtype=np.float64)
    frames = split_frames(signal)
    power = power_spectrogram(frames)
    autocorr = autocorrelation(frames)
    _, reflection, error = levinson_durbin(autocorr, LPC_ORDER)

    energy_db = 10 * np.log10(np.mean(frames**2, axis=1) + EPS)
    silence = energy_db < np.percentile(energy_db, 95) - 30

    features = {}
    features.update(summarize("energy_level", energy_db))
    features["energy_silence_ratio"] = silence.mean()
    features["wave_clipped_ratio"] = clipped_ratio(signal)
    features.update(summarize("stft_flatness", spectral_flatness(power)))
    features.update(summarize("stft_mfcc", mfcc(power)))
    features.update(summarize("lpc_gain", 10 * np.log10((autocorr[:, 0] + EPS) / error)))
    features.update(summarize("lpc_residual", 10 * np.log10(error)))
    features.update(summarize("lpc_reflection", reflection[:, :REFLECTIONS]))
    features["lpc_voiced_ratio"] = voiced_ratio(autocorr)
    return features


def columns_for(names, *groups):
    """Column numbers of the features that belong to the given groups."""
    return [i for i, name in enumerate(names) if name.split("_")[0] in groups]
