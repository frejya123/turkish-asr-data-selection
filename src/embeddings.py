import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoFeatureExtractor, WavLMForXVector

from src.audio import SAMPLE_RATE

MAX_SECONDS = 10


def embed_clips(signals, count, model_name, batch_size):
    """Speaker embeddings from a frozen WavLM model, scaled to unit length."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = WavLMForXVector.from_pretrained(model_name).to(device).eval()

    signals = iter(signals)
    vectors = []
    for start in tqdm(range(0, count, batch_size), desc="embeddings"):
        size = min(batch_size, count - start)
        batch = [next(signals)[: MAX_SECONDS * SAMPLE_RATE] for _ in range(size)]
        inputs = extractor(batch, sampling_rate=SAMPLE_RATE, padding=True,
                           return_attention_mask=True, return_tensors="pt").to(device)
        with torch.no_grad():
            vectors.append(model(**inputs).embeddings.cpu().numpy())

    vectors = np.concatenate(vectors).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
