import numpy as np
import pytest
from scipy.fft import dct
from scipy.linalg import solve_toeplitz

from src import audio, features, metrics
from src.asr import batch_order
from src.selection import greedy_select

rng = np.random.default_rng(0)


def test_stft_finds_the_tone():
    time = np.arange(16000) / 16000
    power = features.power_spectrogram(features.split_frames(np.sin(2 * np.pi * 1000 * time)))
    assert np.all(power.argmax(axis=1) == round(1000 * features.FFT_SIZE / 16000))


def test_dct_matches_scipy():
    values = rng.random((4, features.MEL_BANDS))
    expected = dct(values, norm="ortho")[:, : features.CEPSTRA]
    assert np.allclose(values @ features.DCT.T, expected)


def test_levinson_matches_direct_solution():
    frames = features.split_frames(rng.standard_normal(4000))
    autocorr = features.autocorrelation(frames)
    poly, reflection, error = features.levinson_durbin(autocorr, features.LPC_ORDER)
    for r, a in zip(autocorr, poly):
        expected = solve_toeplitz(r[: features.LPC_ORDER], -r[1 : features.LPC_ORDER + 1])
        assert np.allclose(a[1:], expected, atol=1e-6)
    assert np.all(np.abs(reflection) < 1)
    assert np.all(error <= autocorr[:, 0] * 1.001)


def test_lpc_recovers_a_known_filter():
    signal = np.zeros(20000)
    noise = rng.standard_normal(20000)
    for n in range(2, len(signal)):
        signal[n] = 1.3 * signal[n - 1] - 0.6 * signal[n - 2] + noise[n]
    autocorr = features.autocorrelation(features.split_frames(signal)).mean(axis=0)
    poly, _, _ = features.levinson_durbin(autocorr[None], 2)
    assert np.allclose(poly[0], [1, -1.3, 0.6], atol=0.05)


def test_silent_clip_gives_finite_features():
    assert np.all(np.isfinite(list(features.clip_features(np.zeros(8000)).values())))


@pytest.mark.parametrize("snr", [0, 15])
def test_noise_level_is_correct(snr):
    signal = rng.standard_normal(16000).astype(np.float32)
    noise = audio.add_noise(signal, audio.pink_noise(16000, rng), snr) - signal
    measured = 10 * np.log10(np.mean(signal**2) / np.mean(noise**2))
    assert measured == pytest.approx(snr, abs=0.1)


def run_selection(quality, weight, embeddings, cap=1e9):
    size = len(quality)
    return greedy_select(quality, weight, embeddings, np.ones(size), np.arange(size) % 2,
                         budget=2, cap=cap, scale=1.0)


def test_lambda_zero_takes_the_best_scores():
    assert run_selection(np.array([0.1, 0.9, 0.5, 0.8]), 0, np.eye(4)) == [1, 3]


def test_diversity_avoids_a_copy_of_a_chosen_clip():
    embeddings = np.array([[1.0, 0], [1.0, 0], [0, 1.0]])
    assert run_selection(np.array([0.9, 0.8, 0.5]), 1, embeddings) == [0, 2]


def test_speaker_cap_is_respected():
    assert run_selection(np.array([0.1, 0.9, 0.5, 0.8]), 0, np.eye(4), cap=1) == [1, 2]


def test_turkish_normalization():
    assert metrics.normalize("İstanbul'da IŞIK, kâğıt!") == "istanbulda ışık kağıt"


def test_error_counts():
    assert metrics.edit_distance("kitap", "kitaplar") == 3
    errors, lengths = metrics.count_errors(["bu bir deneme"], ["bu deneme"], "word")
    assert (errors[0], lengths[0]) == (1, 3)


def test_bootstrap_with_and_without_speakers():
    lengths = np.full(200, 5)
    worse = rng.binomial(5, 0.4, 200)
    better = rng.binomial(5, 0.2, 200)
    for groups in (None, np.arange(200) // 4):
        gain, low, high = metrics.paired_bootstrap(worse, better, lengths, groups, rounds=500)
        assert 0 < low < gain < high


def test_batch_order_can_be_resumed():
    assert batch_order(10, 4, 7, seed=1)[3:] == batch_order(10, 4, 7, seed=1)[3:]
    assert len(batch_order(10, 4, 7, seed=1)) == 7
