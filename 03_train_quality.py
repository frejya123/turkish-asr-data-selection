"""Train the quality scorers, test H1 and score every clip in the pool."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.common import read_args, read_clips, save_json
from src.features import columns_for
from src.quality import (MlpScorer, QualityModel, SvmScorer, bootstrap_auc_gain,
                         quality_metrics)

FEATURE_SETS = {
    "energy": ["energy"],
    "stft": ["stft"],
    "lpc": ["lpc"],
    "stft_lpc": ["stft", "lpc"],
    "all": ["energy", "wave", "stft", "lpc"],
}

config, output, _ = read_args()
data = np.load(output / "quality.npz")
pool = np.load(output / "pool.npz")
names = data["names"].tolist()
clean = (data["kind"] == "clean").astype(int)
fit, calibration, heldout = (data["role"] == r for r in ("fit", "calibration", "heldout"))


def train(scorer, inputs):
    return QualityModel(scorer).fit(inputs[fit], clean[fit],
                                    inputs[calibration], clean[calibration])


report = {"feature_sets": {}, "by_kind": {}}
heldout_scores = {}
for label, groups in FEATURE_SETS.items():
    inputs = data["features"][:, columns_for(names, *groups)]
    svm = train(SvmScorer(), inputs)
    heldout_scores[label] = svm.score(inputs[heldout])
    report["feature_sets"][label] = {"size": inputs.shape[1],
                                     **quality_metrics(clean[heldout], heldout_scores[label])}
# The last model of the loop uses all handcrafted features: this is system C.

fused = np.hstack([data["features"], data["embeddings"]])
mlp = train(MlpScorer(), fused)
heldout_scores["mlp"] = mlp.score(fused[heldout])
report["feature_sets"]["mlp"] = {"size": fused.shape[1],
                                 **quality_metrics(clean[heldout], heldout_scores["mlp"])}

# H1 compares STFT+LPC with energy; the second line shows what LPC adds to STFT.
for name, other in (("h1", "energy"), ("lpc_gain", "stft")):
    report[name] = bootstrap_auc_gain(clean[heldout], heldout_scores["stft_lpc"],
                                      heldout_scores[other], data["clip_id"][heldout])

kinds = data["kind"][heldout]
for kind in sorted(set(kinds) - {"clean"}):
    clips = data["clip_id"][heldout][kinds == kind]
    rows = np.isin(data["clip_id"][heldout], clips)
    report["by_kind"][kind] = {
        model: quality_metrics(clean[heldout][rows], heldout_scores[model][rows])["auc"]
        for model in ("energy", "stft", "lpc", "all", "mlp")
    }

pool_scores = {
    "svm": svm.score(pool["features"]),
    "mlp": mlp.score(np.hstack([pool["features"], pool["embeddings"]])),
}
np.savez(output / "scores.npz", **pool_scores)

# Weak check on real recordings: do clips with more down-votes get lower scores?
clips = read_clips(config, output, "pool")
down_share = clips["down_votes"] / (clips["up_votes"] + clips["down_votes"]).clip(lower=1)
report["votes"] = {}
for name, scores in pool_scores.items():
    result = spearmanr(scores, down_share)
    report["votes"][name] = {"rho": result.statistic, "p": result.pvalue}

save_json(output / "quality.json", report)
print(pd.DataFrame(report["feature_sets"]).T.round(3))
