# Data selection for Turkish speech recognition

Term project for CS 568 Speech Processing, TED University.

If you can only train on three hours of Turkish speech, which three hours should
you take? This project compares five answers. Each one picks the same amount of
audio from Common Voice, and each subset is used to fine-tune the same
Whisper-tiny model.

| System | Rule |
|---|---|
| R | random clips |
| C | best quality score from an SVM on STFT and LPC features |
| Q | best quality score from a small neural network (features + speaker embedding) |
| D | clips that are most different from the ones already chosen |
| H | quality of Q plus diversity of D |

The STFT, MFCC and LPC analysis is written in NumPy in `src/features.py`.

## Running it

On Google Colab, open `run_on_colab.ipynb` and choose a GPU runtime.

On your own machine:

```bash
pip install -r requirements.txt
export MDC_API_KEY=...
python download_data.py <dataset-id>      # then set corpus.root in config.yaml

python 01_prepare_data.py
python 02_extract_features.py
python 03_train_quality.py
python 04_select_subsets.py --stage pilot
python 05_train_asr.py --stage pilot
python 04_select_subsets.py --stage final
python 05_train_asr.py --stage final
python 06_make_report.py
```

The dataset ID and the API key come from the Common Voice Turkish page on
[Mozilla Data Collective](https://mozilladatacollective.com). The terms of the
corpus do not allow sharing the audio, so it is not part of this repository.

If training stops, run the same command again. Finished runs are skipped and an
unfinished one continues from its last checkpoint.

## Files

| File | Content |
|---|---|
| `config.yaml` | every setting of the experiment |
| `src/audio.py` | reading audio, noise and other degradations |
| `src/features.py` | STFT, MFCC, LPC and the features of a clip |
| `src/quality.py` | SVM and neural quality scorers |
| `src/selection.py` | the greedy selection rule |
| `src/asr.py` | fine-tuning and decoding |
| `src/metrics.py` | Turkish text normalization, WER, CER, bootstrap |
| `results/` | clip list, subsets, transcripts and scores |
| `report/main.tex` | the paper; its numbers come from `06_make_report.py` |

`python -m pytest` runs the unit tests.
