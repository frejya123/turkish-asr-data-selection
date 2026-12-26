"""File names and scores of the training runs."""

import numpy as np

from src.common import load_json
from src.metrics import count_errors, error_rate


def run_path(output, stage, system, seed):
    return output / "runs" / f"{stage}_{system}_seed{seed}.json"


def lambda_name(value):
    """Lambda = 0 is the quality-only system Q."""
    return f"H{value:g}" if value else "Q"


def pilot_wer(output, value, references):
    path = run_path(output, "pilot", lambda_name(value), 0)
    texts = load_json(path)["texts"]["clean"]
    return error_rate(*count_errors(references, texts, "word"))


def best_lambda(output, values, references):
    scores = [pilot_wer(output, value, references) for value in values]
    return values[int(np.argmin(scores))]
