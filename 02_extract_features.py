"""Compute handcrafted features and embeddings for the pool and the quality set."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from src.audio import degrade, load_audio
from src.common import read_args, read_clips
from src.embeddings import embed_clips
from src.features import clip_features

KNOWN = ["white", "clipping", "quiet"]     # used to fit and to test the scorers
UNSEEN = ["pink"]                          # only used to test them


def load_item(item):
    """An item is a path, the degradation to apply (or 'clean') and a seed."""
    path, kind, seed = item
    signal = load_audio(path)
    if kind == "clean":
        return signal
    return degrade(signal, kind, np.random.default_rng(seed))


def features_of(item):
    return clip_features(load_item(item))


def extract(items, settings):
    with ProcessPoolExecutor() as workers:
        rows = list(tqdm(workers.map(features_of, items, chunksize=16),
                         total=len(items), desc="features"))
    names = list(rows[0])
    table = np.array([[row[name] for name in names] for row in rows])
    vectors = embed_clips(map(load_item, items), len(items),
                          settings["model"], settings["batch_size"])
    return names, table, vectors


def assign_roles(speakers, rng):
    """Split the quality speakers: 60% fit, 20% calibration, 20% held out."""
    unique = rng.permutation(np.unique(speakers))
    first, second = int(0.6 * len(unique)), int(0.8 * len(unique))
    role = dict.fromkeys(unique[:first], "fit")
    role.update(dict.fromkeys(unique[first:second], "calibration"))
    role.update(dict.fromkeys(unique[second:], "heldout"))
    return [role[speaker] for speaker in speakers]


def main():
    config, output, _ = read_args()
    pool = read_clips(config, output, "pool")
    quality = read_clips(config, output, "quality")
    roles = assign_roles(quality["speaker"].to_numpy(),
                         np.random.default_rng(config["corpus"]["seed"]))

    # Every clip is used twice: as recorded, and with one degradation.
    items, labels = [], []
    for i, (path, role) in enumerate(zip(quality["path"], roles)):
        kinds = KNOWN + UNSEEN if role == "heldout" else KNOWN
        for kind in ("clean", kinds[i % len(kinds)]):
            items.append((path, kind, i))
            labels.append((i, role, kind))
    clip_id, role, kind = map(np.array, zip(*labels))

    items = [(path, "clean", 0) for path in pool["path"]] + items
    names, table, vectors = extract(items, config["embedding"])
    size = len(pool)
    np.savez(output / "pool.npz", features=table[:size], embeddings=vectors[:size])
    np.savez(output / "quality.npz", features=table[size:], embeddings=vectors[size:],
             names=names, clip_id=clip_id, role=role, kind=kind)


if __name__ == "__main__":
    main()
