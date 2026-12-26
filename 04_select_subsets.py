"""Build the training subsets.

The pilot stage builds one-hour subsets for each lambda. The final stage builds
the subsets of all five systems with the lambda that did best in the pilot.
"""

import time

import numpy as np
import pandas as pd

from src.common import read_args, read_clips, save_json
from src.runs import best_lambda, lambda_name
from src.selection import diversity_scale, greedy_select

config, output, stage = read_args("pilot", "final")
settings = config["selection"]
pool = read_clips(config, output, "pool")
embeddings = np.load(output / "pool.npz")["embeddings"]
scores = np.load(output / "scores.npz")
scale = diversity_scale(embeddings)


def select(quality, weight):
    start = time.perf_counter()
    chosen = greedy_select(
        quality, weight, embeddings, pool["seconds"].to_numpy(), pool["speaker"].to_numpy(),
        budget=3600 * settings[f"{stage}_hours"],
        cap=60 * settings["speaker_cap_minutes"], scale=scale)
    subset = pool.iloc[chosen]
    per_speaker = subset.groupby("speaker")["seconds"].sum()
    summary = {
        "clips": len(subset),
        "hours": subset["seconds"].sum() / 3600,
        "rejected_hours": (pool["seconds"].sum() - subset["seconds"].sum()) / 3600,
        "speakers": len(per_speaker),
        "top_speaker_share": per_speaker.max() / per_speaker.sum(),
        "words_per_clip": subset["sentence"].str.split().str.len().mean(),
        "mean_quality": scores["mlp"][chosen].mean(),
        "selection_seconds": time.perf_counter() - start,
    }
    return {"rows": chosen, "summary": summary}


none = np.zeros(len(pool))
if stage == "pilot":
    subsets = {lambda_name(value): select(scores["mlp"], value)
               for value in [0, *settings["lambdas"]]}
else:
    dev = read_clips(config, output, "dev")
    chosen_lambda = best_lambda(output, settings["lambdas"], dev["sentence"])
    save_json(output / "lambda.json", chosen_lambda)
    print(f"lambda = {chosen_lambda}")
    subsets = {
        "C": select(scores["svm"], 0),
        "Q": select(scores["mlp"], 0),
        "D": select(none, 1),
        "H": select(scores["mlp"], chosen_lambda),
    }
    # Random selection is repeated, because one draw could be lucky.
    for seed in config["asr"]["seeds"]:
        order = np.random.default_rng(seed).random(len(pool))
        subsets[f"R{seed}"] = select(order, 0)

save_json(output / f"subsets_{stage}.json", subsets)
print(pd.DataFrame({name: subset["summary"] for name, subset in subsets.items()}).T.round(2))
