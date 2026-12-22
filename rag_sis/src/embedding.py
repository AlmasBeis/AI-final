"""Embedding model wrapper. multilingual-e5 expects 'passage: ' / 'query: ' prefixes."""
from __future__ import annotations

from typing import List


def _pick_device(preferred: str) -> str:
    import torch

    if preferred == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if preferred == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    if preferred == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return preferred


def load_embedder(cfg: dict):
    from sentence_transformers import SentenceTransformer

    emb = cfg["embedding"]
    return SentenceTransformer(emb["model"], device=_pick_device(emb.get("device", "cpu")))


def embed_passages(model, texts: List[str], batch_size: int = 16) -> List[List[float]]:
    vecs = model.encode(
        ["passage: " + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return vecs.tolist()


def embed_query(model, question: str) -> List[float]:
    return model.encode(["query: " + question], normalize_embeddings=True)[0].tolist()
