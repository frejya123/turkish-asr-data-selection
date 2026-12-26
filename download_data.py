"""Download Common Voice Turkish from Mozilla Data Collective.

Needs the MDC_API_KEY environment variable and the dataset ID shown on the
dataset page (Download > API / Python Access). Accept the terms there first.
"""

import sys

from datacollective import download_dataset

folder = download_dataset(sys.argv[1], download_directory="data", extract=True)
clips = next(folder.rglob("train.tsv")).parent
print(f"Set corpus.root in config.yaml to: {clips}")
