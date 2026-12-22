"""Step 2 - Split pages into overlapping token chunks; every chunk keeps course/file/page.

Chunks never cross a page boundary, so each citation points to exactly one page.
Usage: python -m src.chunk [--chunk-size 400] [--sample 20]
"""
from __future__ import annotations

import argparse
import json
import random

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.config import chunk_size_of, chunks_path, load_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--chunk-size", type=int, help="override chunking.chunk_size (pilot)")
    ap.add_argument("--sample", type=int, default=0, help="print N random chunks for manual inspection")
    args = ap.parse_args()
    cfg = load_config(args.config)

    size = chunk_size_of(cfg, args.chunk_size)
    overlap = cfg["chunking"]["chunk_overlap"] if not args.chunk_size else int(size * 0.15)
    tokenizer = AutoTokenizer.from_pretrained(cfg["embedding"]["model"])
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    pages_file = resolve(cfg["paths"]["pages_file"])
    out_path = chunks_path(cfg, size)
    chunks = []
    with open(pages_file, encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            for i, text in enumerate(splitter.split_text(page["text"])):
                chunks.append({
                    "chunk_id": f"{page['course']}|{page['file']}|p{page['page']}|{i}",
                    "course": page["course"],
                    "file": page["file"],
                    "page": page["page"],
                    "text": text,
                })

    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks (size={size}, overlap={overlap}) -> {out_path}")

    if args.sample:
        random.seed(0)
        for c in random.sample(chunks, min(args.sample, len(chunks))):
            print(f"\n--- {c['chunk_id']} ---\n{c['text']}")


if __name__ == "__main__":
    main()
