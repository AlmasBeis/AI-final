"""Step 3 - Embed chunks and (re)build the ChromaDB collection for one chunk size.

Usage: python -m src.index [--chunk-size 400]
"""
from __future__ import annotations

import argparse
import json
import os

import chromadb

from src.config import chunk_size_of, chunks_path, collection_name, load_config, resolve
from src.embedding import embed_passages, load_embedder

BATCH = 256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--chunk-size", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)

    size = chunk_size_of(cfg, args.chunk_size)
    with open(chunks_path(cfg, size), encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    if not chunks:
        raise ValueError("No course chunks found. Keeping the existing index.")
    model = load_embedder(cfg)
    client = chromadb.PersistentClient(path=str(resolve(cfg["paths"]["chroma_dir"])))
    name = collection_name(size)
    try:
        client.delete_collection(name)
    except Exception:
        pass  # collection did not exist yet
    metadata = {"hnsw:space": "cosine", "model": cfg["embedding"]["model"]}
    # On Windows, native HNSW files may fail to persist under non-ASCII paths.
    # Replay vectors from Chroma's SQLite log on open for these small collections.
    if os.name == "nt" and not str(resolve(cfg["paths"]["chroma_dir"])).isascii():
        metadata["hnsw:sync_threshold"] = max(1000, len(chunks) + 1)
    col = client.create_collection(name, metadata=metadata)

    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        col.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"course": c["course"], "file": c["file"], "page": c["page"]} for c in batch],
            embeddings=embed_passages(model, [c["text"] for c in batch], cfg["embedding"]["batch_size"]),
        )
    print(f"Indexed {col.count()} chunks into collection '{name}'")


if __name__ == "__main__":
    main()
