import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def read_args(*stages):
    """Read the config path and, for scripts that need it, the stage name."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    if stages:
        parser.add_argument("--stage", choices=stages, required=True)
    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    return config, output, getattr(args, "stage", None)


def read_clips(config, output, split):
    """Clips of one part of the study, with full audio paths."""
    clips = pd.read_csv(output / "clips.csv")
    clips = clips[clips["split"] == split].reset_index(drop=True)
    folder = Path(config["corpus"]["root"]) / "clips"
    clips["path"] = [str(folder / name) for name in clips["path"]]
    return clips


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # default=float converts NumPy numbers.
    text = json.dumps(data, indent=2, ensure_ascii=False, default=float)
    path.write_text(text, encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
