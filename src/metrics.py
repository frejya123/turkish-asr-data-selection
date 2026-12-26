import re
import unicodedata

import numpy as np

LONG_VOWELS = str.maketrans("âîû", "aiu")


def normalize(text):
    """Lowercase with Turkish rules and drop punctuation."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("I", "ı").replace("İ", "i").lower().translate(LONG_VOWELS)
    text = re.sub(r"['’‘`´]", "", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def edit_distance(reference, hypothesis):
    """Smallest number of insertions, deletions and substitutions."""
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        diagonal, row[0] = row[0], i
        for j, found in enumerate(hypothesis, start=1):
            change = diagonal + (expected != found)
            diagonal = row[j]
            row[j] = min(change, row[j] + 1, row[j - 1] + 1)
    return row[-1]


def count_errors(references, hypotheses, unit):
    """Errors and reference length of every utterance, in words or characters."""
    errors, lengths = [], []
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        reference, hypothesis = normalize(reference), normalize(hypothesis)
        if unit == "word":
            reference, hypothesis = reference.split(), hypothesis.split()
        errors.append(edit_distance(reference, hypothesis))
        lengths.append(len(reference))
    return np.array(errors), np.array(lengths)


def error_rate(errors, lengths):
    return 100 * errors.sum() / lengths.sum()


def paired_bootstrap(errors_a, errors_b, lengths, groups=None, rounds=10000, seed=0):
    """Error rate of a minus b, with a 95% interval.

    Utterances are resampled by default. With `groups` (for example speakers),
    all utterances of a group are kept together.
    """
    if groups is None:
        groups = np.arange(len(lengths))
    _, member = np.unique(groups, return_inverse=True)
    difference = np.bincount(member, weights=errors_a - errors_b)
    length = np.bincount(member, weights=lengths)

    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(rounds):
        rows = rng.integers(len(length), size=len(length))
        samples.append(100 * difference[rows].sum() / length[rows].sum())
    low, high = np.percentile(samples, [2.5, 97.5])
    return [100 * difference.sum() / length.sum(), low, high]
