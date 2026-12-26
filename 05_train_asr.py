"""Fine-tune Whisper on every subset and save the transcripts.

Finished runs are skipped, so the script can be started again after a
disconnection.
"""

import time

import numpy as np

from src.asr import fine_tune, load_pretrained, transcribe
from src.audio import babble_noise
from src.common import load_json, read_args, read_clips, save_json
from src.runs import lambda_name, run_path


def main():
    config, output, stage = read_args("pilot", "final")
    settings = config["asr"]
    pool = read_clips(config, output, "pool")
    subsets = load_json(output / f"subsets_{stage}.json")

    if stage == "pilot":
        systems = [lambda_name(value) for value in [0, *config["selection"]["lambdas"]]]
        runs = [(system, 0) for system in systems]
        evaluation = read_clips(config, output, "dev")
        snrs = []
    else:
        # Seed by seed, so that a shortened experiment still covers all systems.
        runs = [("pretrained", 0)]
        runs += [(system, seed) for seed in settings["seeds"] for system in "RCQDH"]
        evaluation = read_clips(config, output, "test")
        snrs = settings["test_snrs"]

    paths = evaluation["path"].tolist()
    talkers = read_clips(config, output, "quality")["path"].tolist()
    babble = babble_noise(talkers, np.random.default_rng(0)) if snrs else None

    for system, seed in runs:
        result = run_path(output, stage, system, seed)
        if result.exists():
            continue
        print(f"\n{stage}: system {system}, seed {seed}")
        start = time.perf_counter()

        if system == "pretrained":
            model = load_pretrained(settings["model"])
        else:
            subset = subsets[f"R{seed}" if system == "R" else system]
            chosen = pool.iloc[subset["rows"]]
            checkpoint = output / f"checkpoint_{stage}_{system}_{seed}.pt"
            model = fine_tune(chosen["path"].tolist(), chosen["sentence"].tolist(),
                              settings[f"{stage}_steps"], seed, settings, checkpoint)

        texts = {"clean": transcribe(model, paths, settings)}
        for snr in snrs:
            texts[f"babble{snr}"] = transcribe(model, paths, settings, babble, snr)
        save_json(result, {"minutes": (time.perf_counter() - start) / 60, "texts": texts})
        if system != "pretrained":
            checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
