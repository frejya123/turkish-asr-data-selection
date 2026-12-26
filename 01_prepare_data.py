"""Check the corpus, draw the clips used in the study and save their list."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src.common import read_args, save_json


def read_split(root, name):
    frame = pd.read_csv(root / f"{name}.tsv", sep="\t", quoting=csv.QUOTE_NONE,
                        dtype={"client_id": str, "path": str, "sentence": str})
    return frame[["client_id", "path", "sentence", "up_votes", "down_votes"]]


def draw_clips(frame, limit, corpus, seen, removed):
    """Go through the split in random order and keep usable clips up to the limit."""
    root = Path(corpus["root"]) / "clips"
    kept = []
    with tqdm(total=min(limit, len(frame))) as progress:
        for row in frame.sample(frac=1, random_state=corpus["seed"]).to_dict("records"):
            if len(kept) == limit:
                break
            path = root / row["path"]
            if not isinstance(row["sentence"], str) or not row["sentence"].strip():
                removed["no_text"] += 1
                continue
            try:
                seconds = sf.info(path).duration
            except (sf.LibsndfileError, OSError):
                removed["unreadable"] += 1
                continue
            if not corpus["min_seconds"] <= seconds <= corpus["max_seconds"]:
                removed["duration"] += 1
                continue
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen:
                removed["duplicate"] += 1
                continue
            seen.add(digest)
            kept.append({**row, "seconds": seconds})
            progress.update()
    return pd.DataFrame(kept)


config, output, _ = read_args()
corpus = config["corpus"]
root = Path(corpus["root"])
train, dev, test = (read_split(root, name) for name in ("train", "dev", "test"))

audit = {
    "version": corpus["version"],
    "clips": {"train": len(train), "dev": len(dev), "test": len(test)},
    "speakers": {name: split["client_id"].nunique()
                 for name, split in (("train", train), ("dev", dev), ("test", test))},
}

# A speaker or sentence of the test split must not appear anywhere else.
held_out = set(test["client_id"])
audit["shared_speakers"] = len((set(train["client_id"]) | set(dev["client_id"])) & held_out)
train = train[~train["client_id"].isin(held_out | set(dev["client_id"]))]
dev = dev[~dev["client_id"].isin(held_out)]
shared_text = train["sentence"].isin(set(test["sentence"]) | set(dev["sentence"]))
audit["shared_sentences"] = int(shared_text.sum())
train = train[~shared_text]

# Half of the dev speakers serve the quality scorers, the other half choose lambda.
rng = np.random.default_rng(corpus["seed"])
speakers = rng.permutation(np.sort(dev["client_id"].unique()))
for_quality = dev["client_id"].isin(speakers[: len(speakers) // 2])

removed = {"no_text": 0, "unreadable": 0, "duration": 0, "duplicate": 0}
seen = set()
parts = {
    "test": draw_clips(test, corpus["test_clips"], corpus, seen, removed),
    "dev": draw_clips(dev[~for_quality], corpus["dev_clips"], corpus, seen, removed),
    "quality": draw_clips(dev[for_quality], corpus["quality_clips"], corpus, seen, removed),
    "pool": draw_clips(train, corpus["pool_clips"], corpus, seen, removed),
}
clips = pd.concat([part.assign(split=name) for name, part in parts.items()], ignore_index=True)

# Contributor hashes are replaced by plain numbers before anything is saved.
clips["speaker"] = pd.factorize(clips["client_id"])[0]
clips = clips.drop(columns="client_id")
clips.to_csv(output / "clips.csv", index=False)

audit["removed"] = removed
audit["used"] = {
    name: {"clips": len(part), "hours": part["seconds"].sum() / 3600,
           "speakers": int(part["speaker"].nunique())}
    for name, part in clips.groupby("split")
}
save_json(output / "audit.json", audit)
print(pd.DataFrame(audit["used"]).T.round(2))
