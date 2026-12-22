"""Test the murderer prediction on stories whose solution is known.

The bookmark never passes the point where the story starts to reveal the murderer.
Baselines: a random suspect, and the suspect who is mentioned most often.
Usage: python -m src.detective_eval [--read 50 100] [--files orchard_en.txt]
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.book import Book, mentions
from src.config import load_config, resolve
from src.detective import Detective


def same_person(a: str, b: str) -> bool:
    return bool(mentions(a.split()[-1], b) or mentions(b.split()[-1], a))


def bookmark(book: Book, reveal: str, percent: float) -> int:
    """100 means everything before the solution."""
    end = book.text.index(reveal)
    return end if percent >= 100 else min(end, book.cutoff(percent * end / len(book.text)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--read", type=float, nargs="+", default=[50, 100], help="percent of the text before the solution")
    ap.add_argument("--files", nargs="+")
    args = ap.parse_args()
    cfg = load_config()
    settings, detective, rows = cfg["detective"], Detective(cfg), []
    cases = pd.read_csv(resolve(settings["cases_file"]))
    if args.files:
        cases = cases[cases["file"].isin(args.files)]
    out = resolve(settings["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for case in cases.to_dict("records"):
        book = detective.load(case["file"], (resolve(settings["samples_dir"]) / case["file"]).read_bytes())
        people = case["suspects"].split(";")
        for percent in args.read:
            cutoff = bookmark(book, case["reveal"], percent)
            res = detective.predict(book, cutoff=cutoff)
            names = [p["name"] for p in res["ranking"]]
            place = next((i for i, n in enumerate(names, 1) if same_person(case["killer"], n)), 0)
            loudest = max(people, key=lambda n: mentions(n.split()[-1], book.text[:cutoff]))
            rows.append({"file": case["file"], "split": case["split"], "read_before_solution": percent, "killer": case["killer"],
                         "predicted": names[0] if names else "", "killer_place": place, "top1": place == 1,
                         "top2": place in (1, 2), "most_mentioned_top1": loudest == case["killer"],
                         "random_top1": round(1 / len(people), 2), "suspects": "; ".join(
                             f"{p['name']} {p['share']}" for p in res["ranking"]), "latency_s": res["latency_s"]})
            print(rows[-1], flush=True)
            for p in res["ranking"]:
                print("   ", p["name"], "| motive:", p["motive"], "| alibi:", p["alibi"], p["alibi_confirmed"],
                      "| lie:", p["lie"], "| analysis:", p["analysis"], "| clues:", len(p["clues"]), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / ("partial.csv" if args.files else "predictions.csv"), index=False)
    print(table.groupby(["split", "read_before_solution"])[["top1", "top2", "most_mentioned_top1", "random_top1", "latency_s"]].mean())


if __name__ == "__main__":
    main()
