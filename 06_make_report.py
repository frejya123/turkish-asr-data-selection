"""Turn the saved results into the tables, numbers and figure of the report.

Missing results are shown as a dash, so the script can run at any time.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src import features
from src.audio import SAMPLE_RATE, add_noise, load_audio, white_noise
from src.common import load_json, read_args, read_clips
from src.metrics import count_errors, error_rate, normalize, paired_bootstrap
from src.runs import lambda_name, pilot_wer, run_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SYSTEMS = {"R": "R: Random", "C": "C: SVM quality", "Q": "Q: MLP quality",
           "D": "D: Diversity", "H": "H: Hybrid"}
FEATURE_SETS = {"energy": "Energy only", "stft": "STFT only", "lpc": "LPC only",
                "stft_lpc": "STFT + LPC", "all": "All handcrafted (C)",
                "mlp": "All + embedding, MLP (Q)"}
KINDS = {"white": "White noise", "clipping": "Clipping", "quiet": "Low volume",
         "pink": "Pink noise (unseen)"}
DASH = "--"

config, output, _ = read_args()
report = Path("report")
(report / "tables").mkdir(parents=True, exist_ok=True)
seeds = config["asr"]["seeds"]
conditions = ["clean"] + [f"babble{snr}" for snr in config["asr"]["test_snrs"]]


def load(name):
    path = output / name
    return load_json(path) if path.exists() else None


def write_table(name, rows):
    lines = [" & ".join(row) + r" \\" for row in rows] + [r"\bottomrule"]
    (report / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def interval(values, digits=2):
    if values is None:
        return DASH
    middle, low, high = values
    return f"{middle:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]".replace("-", "$-$")


def verdict(values, better_if_positive=True):
    """Fixed rule for a hypothesis: the 95% interval has to exclude zero."""
    if values is None:
        return DASH
    _, low, high = values
    if low <= 0 <= high:
        return "not supported"
    return "supported" if (low > 0) == better_if_positive else "contradicted"


numbers = {}

# Corpus and settings
audit = load("audit.json")
numbers["CorpusVersion"] = str(config["corpus"]["version"])
for split in ("train", "dev", "test"):
    numbers[f"Raw{split.title()}Clips"] = f"{audit['clips'][split]:,}" if audit else DASH
numbers["SharedSpeakers"] = str(audit["shared_speakers"]) if audit else DASH
numbers["SharedSentences"] = f"{audit['shared_sentences']:,}" if audit else DASH
numbers["RemovedClips"] = f"{sum(audit['removed'].values()):,}" if audit else DASH
write_table("data", [
    [label] + ([f"{audit['used'][split]['clips']:,}", f"{audit['used'][split]['hours']:.1f}",
                f"{audit['used'][split]['speakers']:,}"] if audit else [DASH] * 3)
    for split, label in (("pool", "Selection pool (train)"), ("quality", "Quality set (dev)"),
                         ("dev", "Pilot evaluation (dev)"), ("test", "Test"))
])
asr, selection = config["asr"], config["selection"]
numbers.update({
    "PoolClips": f"{config['corpus']['pool_clips']:,}",
    "PilotHours": f"{selection['pilot_hours']:g}", "FinalHours": f"{selection['final_hours']:g}",
    "SpeakerCap": f"{selection['speaker_cap_minutes']:g}",
    "PilotSteps": f"{asr['pilot_steps']:,}", "FinalSteps": f"{asr['final_steps']:,}",
    "BatchSize": str(asr["batch_size"] * asr["accumulation"]),
    "LearningRate": f"{asr['learning_rate'] * 1e5:g}", "WarmupSteps": str(asr["warmup_steps"]),
    "SeedCount": str(len(seeds)),
    "MinSeconds": f"{config['corpus']['min_seconds']:g}",
    "MaxSeconds": f"{config['corpus']['max_seconds']:g}",
    "HighSnr": str(asr["test_snrs"][0]), "LowSnr": str(asr["test_snrs"][1]),
})

# Quality prediction (H1)
quality = load("quality.json")
write_table("quality", [
    [label] + ([str(int(quality["feature_sets"][key]["size"])),
                f"{quality['feature_sets'][key]['auc']:.3f}",
                f"{quality['feature_sets'][key]['f1']:.3f}"] if quality else [DASH] * 3)
    for key, label in FEATURE_SETS.items()
])
write_table("kinds", [
    [label] + ([f"{quality['by_kind'][kind][model]:.3f}"
                for model in ("energy", "stft", "lpc", "all", "mlp")] if quality else [DASH] * 5)
    for kind, label in KINDS.items()
])
numbers["HoneGain"] = interval(quality["h1"] if quality else None, 3)
numbers["HoneVerdict"] = verdict(quality["h1"] if quality else None)
numbers["LpcGain"] = interval(quality["lpc_gain"] if quality else None, 3)
numbers["LpcVerdict"] = verdict(quality["lpc_gain"] if quality else None)
for key, name in (("svm", "VotesSvm"), ("mlp", "VotesMlp")):
    rho = f"{quality['votes'][key]['rho']:.3f}" if quality else DASH
    numbers[name] = rho.replace("-0", "$-$0")

# Subsets
subsets = load("subsets_final.json")
pool = read_clips(config, output, "pool") if audit else None


def describe(name):
    """Balance of speakers and length of the clips in one subset."""
    chosen = pool.iloc[subsets[name]["rows"]]
    share = chosen.groupby("speaker")["seconds"].sum() / chosen["seconds"].sum()
    return {
        "clips": len(chosen), "speakers": len(share),
        "effective": 1 / (share**2).sum(),  # number of equal speakers with this balance
        "seconds": chosen["seconds"].mean(),
        "short": 100 * (chosen["seconds"] < 2.5).mean(),
        "words": chosen["sentence"].str.split().str.len().mean(),
        "quality": subsets[name]["summary"]["mean_quality"],
    }


rows = []
for system, label in SYSTEMS.items():
    if subsets is None:
        rows.append([label] + [DASH] * 7)
        continue
    names = [f"R{seed}" for seed in seeds] if system == "R" else [system]
    mean = pd.DataFrame([describe(name) for name in names]).mean()
    rows.append([label, f"{mean['clips']:,.0f}", f"{mean['speakers']:.0f}",
                 f"{mean['effective']:.1f}", f"{mean['seconds']:.2f}", f"{mean['short']:.0f}",
                 f"{mean['words']:.1f}", f"{mean['quality']:.2f}"])
write_table("subsets", rows)
if subsets:
    numbers["RejectedHours"] = f"{subsets['H']['summary']['rejected_hours']:.1f}"
    numbers["SelectionTime"] = f"{subsets['H']['summary']['selection_seconds']:.0f}"
    shared = set(subsets["Q"]["rows"]) & set(subsets["H"]["rows"])
    numbers["OverlapQH"] = f"{100 * len(shared) / len(subsets['Q']['rows']):.0f}"
    per_speaker = pool.groupby("speaker")["seconds"].sum().sort_values(ascending=False)
    numbers["TopFourShare"] = f"{100 * per_speaker.head(4).sum() / per_speaker.sum():.0f}"
else:
    for name in ("RejectedHours", "SelectionTime", "OverlapQH", "TopFourShare"):
        numbers[name] = DASH

# Recognition results
errors, loops, minutes = {}, {}, []


def loop_share(references, texts):
    """Percentage of transcripts that are far too long, usually from repeated words.

    A transcript counts if it has more than twice the words of the reference and
    more than five extra words.
    """
    expected = np.array([len(normalize(text).split()) for text in references])
    found = np.array([len(normalize(text).split()) for text in texts])
    return 100 * np.mean(found > np.maximum(2 * expected, expected + 5))


if audit:
    test = read_clips(config, output, "test")
    for system in ["pretrained", *SYSTEMS]:
        for seed in seeds:
            path = run_path(output, "final", system, seed)
            if not path.exists():
                continue
            run = load_json(path)
            if system != "pretrained":
                minutes.append(run["minutes"])
            for condition in conditions:
                loops.setdefault((system, condition), []).append(
                    loop_share(test["sentence"], run["texts"][condition]))
                for unit in ("word", "char"):
                    errors.setdefault((system, condition, unit), []).append(
                        count_errors(test["sentence"], run["texts"][condition], unit))


def rates(system, condition, unit):
    return [error_rate(*run) for run in errors.get((system, condition, unit), [])]


def mean_and_spread(values):
    if not values:
        return DASH
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{np.mean(values):.1f} $\\pm$ {np.std(values, ddof=1):.1f}"


write_table("asr", [
    [label] + [mean_and_spread(rates(system, condition, unit))
               for unit in ("word", "char") for condition in conditions]
    for system, label in {"pretrained": "No fine-tuning", **SYSTEMS}.items()
])


def capped(run):
    """Count at most one error per reference word, so that loops weigh less."""
    counted, lengths = run
    return np.minimum(counted, lengths), lengths


write_table("loops", [
    [label] + [mean_and_spread(loops.get((system, condition), [])) for condition in conditions[1:]]
    + [mean_and_spread([error_rate(*capped(run))
                        for run in errors.get((system, condition, "word"), [])])
       for condition in conditions]
    for system, label in {"pretrained": "No fine-tuning", **SYSTEMS}.items()
])


def compare(first, second, condition, by_speaker=False, cap=False):
    """WER(first) - WER(second); errors are averaged over seeds first."""
    a, b = (errors.get((system, condition, "word")) for system in (first, second))
    if not a or not b:
        return None
    if cap:
        a, b = [capped(run) for run in a], [capped(run) for run in b]
    groups = test["speaker"].to_numpy() if by_speaker else None
    return paired_bootstrap(np.mean([run[0] for run in a], axis=0),
                            np.mean([run[0] for run in b], axis=0), a[0][1], groups)


# The first four pairs were planned. R - D was added after seeing the results.
write_table("differences", [
    [f"{first} $-$ {second}", label, interval(compare(first, second, condition)),
     interval(compare(first, second, condition, by_speaker=True)),
     interval(compare(first, second, condition, by_speaker=True, cap=True))]
    for first, second in (("Q", "H"), ("R", "H"), ("C", "Q"), ("D", "H"), ("R", "D"))
    for condition, label in zip(conditions, ["Clean"] + [f"{snr} dB" for snr in asr["test_snrs"]])
])
for condition, name in zip(conditions, ("Clean", "High", "Low")):
    result = compare("Q", "H", condition, by_speaker=True)
    numbers[f"Htwo{name}"] = interval(result)
    numbers[f"Htwo{name}Verdict"] = verdict(result)
    numbers[f"Htwo{name}Capped"] = interval(compare("Q", "H", condition, True, cap=True))
gaps = [q - h for q, h in zip(rates("Q", conditions[-1], "word"),
                              rates("H", conditions[-1], "word"))]
numbers["HtwoLowSeeds"] = ", ".join(f"{gap:+.1f}" for gap in gaps).replace("-", "$-$") or DASH
numbers["RunMinutes"] = f"{np.mean(minutes):.0f}" if minutes else DASH
numbers["RunCount"] = str(len(minutes)) if minutes else DASH

# Lambda pilot
values = [0, *selection["lambdas"]]
pilot = None
if all(run_path(output, "pilot", lambda_name(value), 0).exists() for value in values):
    dev = read_clips(config, output, "dev")
    pilot = [pilot_wer(output, value, dev["sentence"]) for value in values]
write_table("lambda", [["WER (\\%)"] + ([f"{wer:.1f}" for wer in pilot] if pilot
                                        else [DASH] * len(values))])
chosen = load("lambda.json")
numbers["BestLambda"] = f"{chosen:g}" if chosen is not None else DASH

lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
(report / "tables" / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "stix",
                     "font.serif": ["Times New Roman", "TeX Gyre Termes", "STIXGeneral"],
                     "axes.spines.top": False, "axes.spines.right": False})


def draw_lpc_example():
    """The same voiced frame, clean and with white noise at 5 dB."""
    signal = load_audio(read_clips(config, output, "quality")["path"].iloc[0])
    noisy = add_noise(signal, white_noise(len(signal), np.random.default_rng(0)), 5)
    frame = np.argmax(np.sum(features.split_frames(signal) ** 2, axis=1))
    frequency = np.fft.rfftfreq(features.FFT_SIZE, 1 / SAMPLE_RATE) / 1000

    figure, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True)
    for axis, audio, title in zip(axes, (signal, noisy), ("As recorded", "White noise, 5 dB")):
        frames = features.split_frames(audio)[[frame]].astype(float)
        autocorr = features.autocorrelation(frames)
        poly, _, error = features.levinson_durbin(autocorr, features.LPC_ORDER)
        spectrum = 10 * np.log10(features.power_spectrogram(frames)[0] + 1e-10)
        envelope = 10 * np.log10(features.lpc_envelope(poly, error)[0])
        gain = 10 * np.log10(autocorr[0, 0] / error[0])
        axis.plot(frequency, spectrum, color="#9c9c9c", linewidth=0.7, label="STFT")
        axis.plot(frequency, envelope, color="#257de0", linewidth=1.5, label="LPC envelope")
        axis.set_title(f"{title}\nprediction gain {gain:.1f} dB", fontsize=8)
        axis.set_xlabel("Frequency (kHz)")
    axes[0].set_ylabel("Power (dB)")
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=2, frameon=False,
                  loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figure.savefig(report / "tables" / "lpc.pdf", bbox_inches="tight")


def draw_wer():
    """WER of each system in the three test conditions."""
    figure, axis = plt.subplots(figsize=(3.45, 2.1))
    styles = zip(conditions, ("#84b9f3", "#257de0", "#0e3d7e"), "os^",
                 ["Clean"] + [f"Babble, {snr} dB" for snr in asr["test_snrs"]])
    for condition, color, marker, label in styles:
        for position, system in enumerate(SYSTEMS):
            runs = rates(system, condition, "word")
            axis.plot([position] * len(runs), runs, marker, color=color, markersize=3.5,
                      alpha=0.45, markeredgewidth=0)
            axis.plot(position, np.mean(runs), marker, color=color, markersize=7,
                      markeredgecolor="white", label=label if position == 0 else None)
    labels = [name.split(": ")[1].replace(" ", "\n") for name in SYSTEMS.values()]
    axis.set_xticks(range(len(SYSTEMS)), labels)
    axis.set_ylabel("WER (%)")
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1),
                handletextpad=0.2, columnspacing=1)
    figure.savefig(report / "tables" / "wer.pdf", bbox_inches="tight")


if audit and (Path(config["corpus"]["root"]) / "clips").exists():
    draw_lpc_example()
if all(rates(system, condition, "word") for system in SYSTEMS for condition in conditions):
    draw_wer()

print(f"report files written to {report / 'tables'}")
