"""Steps 1-6 for one question: retrieve (optional) -> prompt -> LLM -> answer + sources + time.

Usage: python -m src.pipeline "When is the final exam?" [--baseline] [--course CS501]
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, Optional

from src.config import load_config
from src.generate import build_messages, chat, grounded_answer
from src.retrieve import METHODS, Retriever
from src.multihop import decompose, answer_parts


class RAGPipeline:
    def __init__(self, cfg: Optional[dict] = None, chunk_size: Optional[int] = None):
        self.cfg = cfg or load_config()
        self.chunk_size = chunk_size
        self._retriever: Optional[Retriever] = None

    @property
    def retriever(self) -> Retriever:
        # loaded lazily, so the baseline runs even before an index exists
        if self._retriever is None:
            self._retriever = Retriever(self.cfg, chunk_size=self.chunk_size)
        return self._retriever

    def answer(self, question: str, use_retrieval: bool = True,
               course: Optional[str] = None, k: Optional[int] = None,
               method: Optional[str] = None) -> Dict:
        start = time.perf_counter()
        sources, steps = [], []
        plan = decompose(question) if use_retrieval and self.cfg["retrieval"].get("decompose", False) else []
        if plan:
            text, evidence, status, sources, steps = answer_parts(
                self.cfg, self.retriever, question, plan, course, k or self.retriever.top_k, method)
        elif use_retrieval:
            sources = self.retriever.search(question, k=k, course=course, method=method)
            text, evidence, status = grounded_answer(self.cfg, question, sources)
        else:
            text, evidence, status = chat(self.cfg, build_messages(question)), [], "baseline"
        return {
            "question": question,
            "system": "rag" if use_retrieval else "baseline",
            "answer": text,
            "evidence": evidence,
            "status": status,
            "steps": steps,
            "sources": sources,
            "latency_s": round(time.perf_counter() - start, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--config")
    ap.add_argument("--baseline", action="store_true", help="no retrieval")
    ap.add_argument("--course")
    ap.add_argument("--method", choices=METHODS)
    args = ap.parse_args()
    res = RAGPipeline(load_config(args.config)).answer(args.question, not args.baseline, args.course,
                                                      method=args.method)
    print(f"[{res['system']}, {res['latency_s']} s]\n{res['answer']}")
    for step in res["steps"]:
        print(f"  {step['status']}: {step['query']}")
    for s in res["sources"]:
        print(f"  - {s['course']}/{s['file']} p.{s['page']} (score {s['score']})")


if __name__ == "__main__":
    main()
