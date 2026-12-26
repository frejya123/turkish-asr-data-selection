import numpy as np


def diversity_scale(embeddings, pairs=20000, seed=0):
    """Distance that counts as 'fully different': 95th percentile of random pairs."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(len(embeddings), size=(2, pairs))
    distances = 1 - np.sum(embeddings[a] * embeddings[b], axis=1)
    return np.percentile(distances, 95)


def greedy_select(quality, weight, embeddings, seconds, speakers, budget, cap, scale):
    """Pick clips one by one with the rule quality + weight * diversity.

    Diversity is the cosine distance to the closest clip picked so far, divided
    by `scale` and limited to 1. It is 1 for every clip while the set is empty.
    `budget` and `cap` (per speaker) are in seconds.
    """
    diversity = np.ones(len(quality))
    available = np.ones(len(quality), dtype=bool)
    used = {}
    chosen, total = [], 0.0

    while total < budget:
        if not available.any():
            raise RuntimeError(f"pool ran out after {total / 3600:.2f} h; "
                               "raise pool_clips or speaker_cap_minutes")
        score = np.where(available, quality + weight * diversity, -np.inf)
        pick = int(np.argmax(score))
        available[pick] = False

        speaker = speakers[pick]
        if used.get(speaker, 0) + seconds[pick] > cap:
            continue
        used[speaker] = used.get(speaker, 0) + seconds[pick]
        chosen.append(pick)
        total += seconds[pick]

        distance = 1 - embeddings @ embeddings[pick]
        diversity = np.minimum(diversity, np.clip(distance / scale, 0, 1))
    return chosen
