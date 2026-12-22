"""Step 7 - Evaluation.

  retrieval  Hit, Recall, MRR and full coverage at k, no LLM
             python -m src.evaluate retrieval --pilot --chunk-size 300 --ks 1 3 5 10
  run        answer every test question with RAG and baseline -> results/runs/<run_id>.csv
             python -m src.evaluate run [--limit 10] [--course-filter]
  summary    after manual annotation (correct / citation_supports / unsupported_claim = 0 or 1)
             python -m src.evaluate summary results/runs/<run_id>.csv

questions.csv: id,course,question,reference_answer,source_file,source_page,type
Several sources: separate with ';' in both source_file and source_page. Empty = unanswerable.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from math import comb
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from src.config import ROOT, load_config, resolve
from src.pipeline import RAGPipeline
from src.retrieve import METHODS

ANNOTATION_COLS = ["correct", "citation_supports", "unsupported_claim"]


def load_questions(cfg: dict, pilot: bool = False) -> pd.DataFrame:
    key = "pilot_file" if pilot else "questions_file"
    return pd.read_csv(resolve(cfg["paths"][key]), dtype=str, keep_default_na=False)


def gold_pairs(row) -> Set[Tuple[str, int]]:
    files = row["source_file"].split(";")
    pages = row["source_page"].split(";")
    if not row["source_file"].strip() and not row["source_page"].strip():
        return set()
    if len(files) != len(pages) or any(not f.strip() for f in files):
        raise ValueError(f"Invalid source pairs: {files}, {pages}")
    return {(f.strip(), int(p)) for f, p in zip(files, pages)}


METRICS = ("hit", "recall", "rr", "full")


def score_at_k(sources: List[Dict], gold: Set[Tuple[str, int]], k: int, course: str) -> dict:
    """Rank chunks as served. Count each relevant page only once."""
    if k < 1:
        raise ValueError("k must be positive")
    if not gold:
        return {}
    found = set()
    rr = 0.0
    for rank, source in enumerate(sources[:k], 1):
        page = (source["file"], int(source["page"]))
        if (not course or source["course"] == course) and page in gold:
            if not found:
                rr = 1 / rank
            found.add(page)
    return dict(hit=int(bool(found)), recall=len(found) / len(gold),
                rr=rr, full=int(found == gold))


def cmd_retrieval(cfg: dict, args) -> None:
    pipe = RAGPipeline(cfg, chunk_size=args.chunk_size)
    qs = load_questions(cfg, pilot=args.pilot)
    if min(args.ks) < 1:
        raise ValueError("k must be positive")
    rows = []
    for _, row in qs.iterrows():
        gold = gold_pairs(row)
        if not gold:
            continue
        modes = [False, True] if args.compare_courses else [args.course_filter]
        for filtered in modes:
            course = row["course"] if filtered else None
            for method in dict.fromkeys(args.methods or [pipe.retriever.method]):
                start = time.perf_counter()
                sources = pipe.retriever.search(row["question"], k=max(args.ks), course=course, method=method)
                latency_ms = (time.perf_counter() - start) * 1000
                for k in sorted(set(args.ks)):
                    rows.append(dict(collection=pipe.retriever.col.name, mode="filtered" if filtered else "all",
                                     method=method, id=row["id"], course=row["course"], type=row["type"], k=k,
                                     latency_ms=latency_ms,
                                     **score_at_k(sources, gold, k, row["course"])))
    if not rows:
        print("No questions with sources")
        return
    scores = pd.DataFrame(rows)
    groups = scores.groupby(["collection", "method", "mode", "k"])
    summary = groups[list(METRICS)].mean().rename(columns={"rr": "mrr"})
    summary["n"] = groups.size()
    summary["median_ms"] = groups["latency_ms"].median()
    print(summary.round(4).to_string())
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out, index=False)
        summary.to_csv(out.with_name(out.stem + "_summary.csv"))


def cmd_run(cfg: dict, args) -> None:
    if args.no_decompose:
        cfg["retrieval"]["decompose"] = False
    pipe = RAGPipeline(cfg)
    qs = load_questions(cfg, pilot=args.pilot)
    if args.multi_only:
        qs = qs.loc[qs["type"] == "multi-hop"]
    if args.limit:
        qs = qs.head(args.limit)
    runs_dir = resolve(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = ("pilot_" if args.pilot else "") + ("multi_" if args.multi_only else "") + datetime.now().strftime("%Y%m%d_%H%M%S")
    out = runs_dir / f"{run_id}.csv"
    snapshot = runs_dir / f"{run_id}_config.yaml"
    if args.no_decompose:
        import yaml
        snapshot.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    else:
        shutil.copy(ROOT / "config.yaml" if not args.config else args.config, snapshot)

    k = cfg["retrieval"]["top_k"]
    rows = []
    for i, (_, q) in enumerate(qs.iterrows(), start=1):
        gold = gold_pairs(q)
        course = q["course"] or None if args.course_filter else None
        for system in args.systems:
            res = pipe.answer(q["question"], use_retrieval=(system == "rag"), course=course)
            rows.append({
                "id": q["id"], "course": q["course"], "type": q["type"], "system": system,
                "course_filter": bool(course and system == "rag"),
                "question": q["question"], "reference_answer": q["reference_answer"],
                "answer": res["answer"],
                "status": res["status"],
                "steps": json.dumps(res["steps"], ensure_ascii=False),
                "evidence": json.dumps(res["evidence"], ensure_ascii=False),
                "sources": json.dumps([f"{s['course']}/{s['file']}:{s['page']}" for s in res["sources"]], ensure_ascii=False),
                **{f"{metric}_at_{k}": value for metric, value in
                   score_at_k(res["sources"], gold if system == "rag" else set(), k, q["course"]).items()},
                "latency_s": res["latency_s"],
                **{c: "" for c in ANNOTATION_COLS},
            })
            print(f"[{i}/{len(qs)}] {q['id']} {system}: {res['latency_s']} s")
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")  # saved after each question
    print(f"\nSaved {out}\nNext: fill {', '.join(ANNOTATION_COLS)} with 0/1, then run 'summary'.")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cmd_summary(cfg: dict, args) -> None:
    df = pd.read_csv(args.run_csv, keep_default_na=False)
    for col in ANNOTATION_COLS + ["latency_s"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    metrics = [c for c in df if c.startswith(tuple(f"{m}_at_" for m in METRICS))]
    for col in metrics:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    table = []
    for system, sub in df.groupby("system"):
        table.append({
            "system": system,
            "n_questions": len(sub),
            "accuracy": sub["correct"].mean(),
            "unsupported_rate": sub["unsupported_claim"].mean(),
            "citation_correctness": sub["citation_supports"].mean() if system == "rag" else None,
            **{("m" + col if col.startswith("rr_") else col): sub[col].mean() for col in metrics},
            "median_latency_s": sub["latency_s"].median(),
            "n_annotated": int(sub["correct"].notna().sum()),
        })
    summary = pd.DataFrame(table)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out = Path(args.run_csv).with_name(Path(args.run_csv).stem + "_summary.csv")
    summary.to_csv(out, index=False)

    wide = df.pivot_table(index="id", columns="system", values="correct")
    if {"rag", "baseline"} <= set(wide.columns):
        wide = wide.dropna()
        b = int(((wide["rag"] == 1) & (wide["baseline"] == 0)).sum())
        c = int(((wide["rag"] == 0) & (wide["baseline"] == 1)).sum())
        diff = wide["rag"].mean() - wide["baseline"].mean()
        print(f"\nRAG - baseline accuracy: {diff * 100:+.1f} pp on {len(wide)} paired questions")
        print(f"McNemar exact: RAG-only correct={b}, baseline-only correct={c}, p={mcnemar_exact(b, c):.4g}")
    print(f"\nSaved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("retrieval")
    r.add_argument("--methods", choices=METHODS, nargs="+")
    r.add_argument("--pilot", action="store_true", help="use the separate tuning questions")
    r.add_argument("--chunk-size", type=int)
    r.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    modes = r.add_mutually_exclusive_group()
    modes.add_argument("--course-filter", action="store_true", help="search only inside the question's course")
    modes.add_argument("--compare-courses", action="store_true", help="compare global and course-filtered retrieval")
    r.add_argument("--output", help="write per-question scores and a sibling summary CSV")

    run = sub.add_parser("run")
    run.add_argument("--pilot", action="store_true", help="generate answers on the tuning split only")
    run.add_argument("--multi-only", action="store_true", help="only questions labelled multi-hop")
    run.add_argument("--no-decompose", action="store_true", help="disable query decomposition for comparison")
    run.add_argument("--systems", nargs="+", default=["rag", "baseline"], choices=["rag", "baseline"])
    run.add_argument("--limit", type=int)
    run.add_argument("--course-filter", action="store_true")

    s = sub.add_parser("summary")
    s.add_argument("run_csv")

    args = ap.parse_args()
    cfg = load_config(args.config)
    {"retrieval": cmd_retrieval, "run": cmd_run, "summary": cmd_summary}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
