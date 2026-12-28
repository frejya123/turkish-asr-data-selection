"""Collect everything the live demo needs in one folder.

The experiment keeps transcripts but not models, so one model per system is
trained again here with the first seed. Finished models are skipped.
"""

import shutil

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.asr import fine_tune, load_pretrained, load_processor
from src.audio import SAMPLE_RATE, babble_noise, load_audio
from src.common import load_json, read_args, read_clips, save_json
from src.metrics import count_errors, error_rate, normalize
from src.runs import run_path

SYSTEMS = ["pretrained", "R", "C", "Q", "D", "H"]


def save_models(config, output, folder):
    settings = {**config["asr"], "checkpoint_every": config["asr"]["final_steps"] + 1}
    seed = settings["seeds"][0]
    subsets = load_json(output / "subsets_final.json")
    pool = read_clips(config, output, "pool")

    for system in SYSTEMS:
        target = folder / "models" / system
        if target.exists():
            continue
        print(f"\nmodel {system}")
        if system == "pretrained":
            model = load_pretrained(settings["model"])
        else:
            chosen = pool.iloc[subsets[f"R{seed}" if system == "R" else system]["rows"]]
            model = fine_tune(chosen["path"].tolist(), chosen["sentence"].tolist(),
                              settings["final_steps"], seed, settings,
                              output / f"checkpoint_demo_{system}.pt")
        unfinished = target.with_name(f"{system}_unfinished")
        model.half().save_pretrained(unfinished)
        load_processor(settings["model"]).save_pretrained(unfinished)
        unfinished.rename(target)


def save_pool(config, output, folder):
    """Data for the selection screen and for fitting the quality scorer."""
    pool = read_clips(config, output, "pool")
    embeddings = np.load(output / "pool.npz")["embeddings"]
    scores = np.load(output / "scores.npz")
    size = min(50, *embeddings.shape)
    # The map is only for looking at; the selection uses the full embeddings.
    points = TSNE(perplexity=40, init="pca", random_state=0).fit_transform(
        PCA(size, random_state=0).fit_transform(embeddings))
    np.savez(folder / "pool.npz", embeddings=embeddings, points=points,
             svm=scores["svm"], mlp=scores["mlp"],
             seconds=pool["seconds"], speaker=pool["speaker"])

    quality = np.load(output / "quality.npz")
    np.savez(folder / "quality.npz",
             **{name: quality[name] for name in ("features", "names", "role", "kind")})


def save_results(config, output, folder):
    """Mean WER of every system on the full test set."""
    sentences = read_clips(config, output, "test")["sentence"]
    results = {}
    for system in SYSTEMS:
        paths = [run_path(output, "final", system, seed) for seed in config["asr"]["seeds"]]
        runs = [load_json(path)["texts"] for path in paths if path.exists()]
        results[system] = {
            condition: np.mean([error_rate(*count_errors(sentences, run[condition], "word"))
                                for run in runs])
            for condition in runs[0]
        }
    save_json(folder / "results.json", results)


def save_samples(config, output, folder, count=5):
    """Test clips for the demo.

    The first group contains clips on which Q repeated itself in strong noise and
    D did not. In the second group fine-tuning corrected the original model.
    """
    seed = config["asr"]["seeds"][0]
    noisy = f"babble{config['asr']['test_snrs'][-1]}"
    test = read_clips(config, output, "test")
    texts = {system: load_json(run_path(output, "final", system, seed))["texts"]
             for system in ("Q", "D", "H")}
    texts["pretrained"] = load_json(run_path(output, "final", "pretrained", 0))["texts"]

    def errors(system, condition):
        return count_errors(test["sentence"], texts[system][condition], "word")[0]

    def overlong(system):
        words = pd.Series(texts[system][noisy]).map(lambda text: len(normalize(text).split()))
        return (words > np.maximum(2 * length, length + 5)).to_numpy()

    length = test["sentence"].map(lambda text: len(normalize(text).split())).to_numpy()
    medium = (length >= 3) & (length <= 8)
    stuck = np.flatnonzero(medium & overlong("Q") & ~overlong("D"))
    stuck = stuck[np.argsort((errors("D", noisy) / length)[stuck], kind="stable")]
    corrected = np.flatnonzero(medium & (errors("H", "clean") == 0))
    corrected = corrected[np.argsort(-errors("pretrained", "clean")[corrected], kind="stable")]

    (folder / "samples").mkdir(exist_ok=True)
    samples = []
    for group, rows in (("noise", stuck[:count]), ("clean", corrected[:count])):
        for row in rows.tolist():
            sf.write(folder / "samples" / f"{row}.wav", load_audio(test["path"][row]), SAMPLE_RATE)
            samples.append({"clip": row, "group": group, "sentence": test["sentence"][row]})
    save_json(folder / "samples.json", samples)


def main():
    config, output, _ = read_args()
    folder = output / "demo" / "data"
    folder.mkdir(parents=True, exist_ok=True)

    save_results(config, output, folder)
    save_samples(config, output, folder)
    save_pool(config, output, folder)
    talkers = read_clips(config, output, "quality")["path"].tolist()
    babble = babble_noise(talkers, np.random.default_rng(0))
    np.save(folder / "babble.npy", babble)
    save_models(config, output, folder)

    archive = shutil.make_archive(str(output / "demo_data"), "zip", output / "demo", "data")
    print(f"\ndemo files: {archive}")


if __name__ == "__main__":
    main()
