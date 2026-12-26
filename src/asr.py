import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          get_linear_schedule_with_warmup)

from src.audio import SAMPLE_RATE, add_babble, load_audio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"


def load_processor(name):
    return WhisperProcessor.from_pretrained(name, language="turkish", task="transcribe")


def log_mel(processor, signal):
    return processor.feature_extractor(signal, sampling_rate=SAMPLE_RATE,
                                       return_tensors="pt").input_features[0]


class TrainingClips(Dataset):
    def __init__(self, paths, sentences, processor):
        self.paths, self.sentences, self.processor = paths, sentences, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # The model adds the start token itself, so it is dropped here.
        labels = self.processor.tokenizer(self.sentences[i]).input_ids[1:]
        return log_mel(self.processor, load_audio(self.paths[i])), torch.tensor(labels)


class TestClips(Dataset):
    """Test audio, with babble noise if an SNR is given.

    The noise depends only on the clip number, so every system hears the same audio.
    """

    def __init__(self, paths, processor, babble=None, snr=None):
        self.paths, self.processor = paths, processor
        self.babble, self.snr = babble, snr

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        signal = load_audio(self.paths[i])
        if self.snr is not None:
            rng = np.random.default_rng([self.snr, i])
            signal = add_babble(signal, self.babble, self.snr, rng)
        return log_mel(self.processor, signal)


def collate(batch):
    """Stack the spectrograms and pad the labels; -100 is ignored by the loss."""
    audio, labels = zip(*batch)
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    return torch.stack(audio), labels


def batch_order(clips, batch_size, batches, seed):
    """The full list of batches for a run, reshuffled at every epoch.

    Having the list up front lets an interrupted run continue at the same place.
    """
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < batches:
        shuffled = rng.permutation(clips)
        full = clips - clips % batch_size or clips
        order += [shuffled[i : i + batch_size].tolist() for i in range(0, full, batch_size)]
    return order[:batches]


def fine_tune(paths, sentences, steps, seed, settings, checkpoint):
    """Fine-tune Whisper on one subset for a fixed number of steps."""
    torch.manual_seed(seed)
    processor = load_processor(settings["model"])
    model = WhisperForConditionalGeneration.from_pretrained(settings["model"]).to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    schedule = get_linear_schedule_with_warmup(optimizer, settings["warmup_steps"], steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=USE_AMP)
    parts = {"model": model, "optimizer": optimizer, "schedule": schedule, "scaler": scaler}

    step = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=DEVICE)
        step = saved["step"]
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        print(f"continuing from step {step}")

    accumulation = settings["accumulation"]
    order = batch_order(len(paths), settings["batch_size"], steps * accumulation, seed)
    loader = iter(DataLoader(TrainingClips(paths, sentences, processor),
                             batch_sampler=order[step * accumulation :],
                             collate_fn=collate, num_workers=2))

    progress = tqdm(total=steps, initial=step, desc="training")
    while step < steps:
        for _ in range(accumulation):
            audio, labels = next(loader)
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=USE_AMP):
                loss = model(input_features=audio.to(DEVICE), labels=labels.to(DEVICE)).loss
            scaler.scale(loss / accumulation).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        schedule.step()

        step += 1
        progress.update()
        progress.set_postfix(loss=f"{loss.item():.3f}")
        if step % settings["checkpoint_every"] == 0 and step < steps:
            state = {name: part.state_dict() for name, part in parts.items()}
            unfinished = checkpoint.with_suffix(".tmp")
            torch.save({"step": step, **state}, unfinished)
            unfinished.replace(checkpoint)
    progress.close()
    return model


def transcribe(model, paths, settings, babble=None, snr=None):
    """Greedy decoding of a list of clips."""
    processor = load_processor(settings["model"])
    loader = DataLoader(TestClips(paths, processor, babble, snr),
                        batch_size=2 * settings["batch_size"], num_workers=2)
    model.eval()
    texts = []
    for audio in tqdm(loader, desc="clean" if snr is None else f"babble {snr} dB"):
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.float16, enabled=USE_AMP):
            tokens = model.generate(input_features=audio.to(DEVICE), language="turkish",
                                    task="transcribe", num_beams=1, do_sample=False,
                                    max_new_tokens=200)
        texts += processor.batch_decode(tokens, skip_special_tokens=True)
    return texts


def load_pretrained(name):
    return WhisperForConditionalGeneration.from_pretrained(name).to(DEVICE)
