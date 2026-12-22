"""Step 4 - Retrieve the top-k chunks for a question from ChromaDB.

Usage: python -m src.retrieve "What is the weight of the midterm?" [--k 5] [--course CS501]
"""
from __future__ import annotations

import argparse
import re
from functools import cached_property
from typing import Dict, List, Optional

import chromadb

from src.config import chunk_size_of, collection_name, load_config, resolve
from src.embedding import _pick_device, embed_query, load_embedder
from src.lexical import BM25, fuse

METHODS = ("dense", "bm25", "hybrid", "rerank")


def rerank(model, question, candidates, k, batch_size):
    """Rescore query/passage pairs without changing cached or first-stage scores."""
    if not candidates:
        return []
    pairs = [(question, f"{doc['course']} / {doc['file']}\n{doc['text']}") for doc in candidates]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    if len(scores) != len(candidates):
        raise ValueError("Expected one reranker score per candidate")
    ranked = [dict(doc, hybrid_score=doc["score"], score=float(score))
              for doc, score in zip(candidates, scores)]
    return sorted(ranked, key=lambda doc: doc["score"], reverse=True)[:k]


class Retriever:
    def __init__(self, cfg: dict, chunk_size: Optional[int] = None, embedder=None):
        self.cfg = cfg
        self.top_k = cfg["retrieval"]["top_k"]
        client = chromadb.PersistentClient(path=str(resolve(cfg["paths"]["chroma_dir"])))
        self.col = client.get_collection(collection_name(chunk_size_of(cfg, chunk_size)))
        if (self.col.metadata or {}).get("model") != cfg["embedding"]["model"]:
            raise ValueError("Embedding model mismatch. Run python -m src.rebuild.")
        self._embedder = embedder
        self.method = cfg["retrieval"].get("method", "dense")

    @cached_property
    def model(self):
        return self._embedder or load_embedder(self.cfg)

    @cached_property
    def lexical(self):
        return BM25(self.col.get(include=["documents", "metadatas"]))

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        settings = self.cfg["retrieval"]["reranker"]
        device = _pick_device(self.cfg["embedding"].get("device", "auto"))
        return CrossEncoder(settings["model"], device=device, max_length=512)

    def courses(self) -> List[str]:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        return sorted({m["course"] for m in metas})

    @cached_property
    def syllabi(self):
        return {(d["course"], d["file"]) for d in self.lexical.docs.values()
                if d["page"] == 1 and re.search(r"\b(syllabus|силлабус)\b", d["text"], re.I)}

    def search(self, question: str, k: Optional[int] = None, course: Optional[str] = None,
               method: Optional[str] = None, scope: str = "any") -> List[Dict]:
        method = method or self.method
        k = self.top_k if k is None else k
        if method not in METHODS or k < 1:
            raise ValueError(f"Expected one of {METHODS} and a positive k")
        if scope != "any":
            pool = self.search(question, max(k, 40), course, "hybrid" if method == "rerank" else method)
            pool = [d for d in pool if ((d["course"], d["file"]) in self.syllabi) == (scope == "syllabus")]
            if method == "rerank" and pool:
                return rerank(self.reranker, question, pool, k, self.cfg["retrieval"]["reranker"]["batch_size"])
            return pool[:k]
        if method == "rerank":
            settings = self.cfg["retrieval"]["reranker"]
            pool = self.search(question, max(k, settings["candidates"]), course, method="hybrid")
            return rerank(self.reranker, question, pool, k, settings["batch_size"]) if pool else []
        if method == "bm25":
            return self.lexical.search(question, k, course)
        depth = max(k, 30) if method == "hybrid" else k
        res = self.col.query(
            query_embeddings=[embed_query(self.model, question)],
            n_results=depth,
            where={"course": course} if course else None,
            include=["documents", "metadatas", "distances"],
        )
        dense = [
            {"id": key, "text": doc, "course": m["course"], "file": m["file"], "page": int(m["page"]),
             "score": round(1 - dist, 4)}
            for key, doc, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
        if method == "hybrid":
            return fuse(dense, self.lexical.search(question, depth, course), k)
        return dense


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--config")
    ap.add_argument("--k", type=int)
    ap.add_argument("--course")
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--chunk-size", type=int)
    args = ap.parse_args()
    retriever = Retriever(load_config(args.config), chunk_size=args.chunk_size)
    for i, r in enumerate(retriever.search(args.question, k=args.k, course=args.course, method=args.method), start=1):
        print(f"\n[{i}] {r['course']} / {r['file']} p.{r['page']}  score={r['score']}\n{r['text'][:500]}")


if __name__ == "__main__":
    main()
