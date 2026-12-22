"""Build the frozen five-course report from stored runs and review decisions."""
import json
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluate import ROOT, gold_pairs, mcnemar_exact

OUT = ROOT / "results/final"


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def fingerprint(row):
    fields = [row[k] for k in ("question", "reference_answer", "answer", "evidence")]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def review(path, decisions, questions, systems):
    df = read(path)
    keys = ["id", "system"]
    expected = {(i, s) for i in questions.index for s in systems}
    if len(df) != len(expected) or set(zip(df.id, df.system)) != expected:
        raise ValueError(f"Incomplete or duplicate answers in {path}")
    df = df.merge(decisions, on=keys, how="left", validate="one_to_one")
    if not df.apply(fingerprint, axis=1).eq(df.sha256).all():
        raise ValueError("Missing review or answers changed. Review the new run separately.")
    for field in ["course", "type", "reference_answer", "question"]:
        if not df[field].eq(df.id.map(questions[field])).all():
            raise ValueError(f"Mismatched {field}")
    if not df.grade.isin(list("cnwpau")).all():
        raise ValueError("Unknown review code")
    if (df.grade.eq("a") & df.id.map(questions.source_file).ne("")).any():
        raise ValueError("Refusal marked correct for an answerable question")
    df["correct"] = df.grade.isin(["c", "a", "u"]).astype(int)
    df["unsupported_claim"] = df.grade.isin(["w", "u"]).astype(int)
    cited = df.evidence.map(json.loads).map(bool)
    if not df.support.isin(["0", "1", ""]).all() or not cited.eq(df.support.ne("")).all():
        raise ValueError("Review citation support for every cited answer")
    df["citation_supports"] = pd.to_numeric(df.support)
    df["language"] = df.question.str.contains("[а-яА-ЯёЁ]").map({True: "RU", False: "EN"})
    return df.drop(columns=["support", "sha256"])


def citations(df, questions):
    pages = {}
    with (ROOT / "data/processed/chunks_400.jsonl").open(encoding="utf8") as chunks:
        for line in chunks:
            doc = json.loads(line)
            key = f"{doc['course']}/{doc['file']}:{doc['page']}"
            pages.setdefault(key, []).append(" ".join(doc["text"].split()))
    records = []
    for row in df.itertuples():
        gold = gold_pairs(questions.loc[row.id])
        for fact in json.loads(row.evidence):
            src = json.loads(row.sources)[fact["id"] - 1]
            name, page = src.rsplit(":", 1)
            quote = " ".join(fact["quote"].split())
            records.append(dict(id=row.id, source=src, quote=quote, claim=fact["answer"],
                                verbatim=bool(quote) and any(quote in t for t in pages[src]),
                                linked=fact["citation"] == f"[{name}, p. {page}]",
                                gold=any(src == f"{row.course}/{f}:{p}" for f, p in gold)))
    return pd.DataFrame(records)


def aggregate(df, groups):
    return df.groupby(groups).agg(n=("correct", "size"), correct=("correct", "sum"),
        accuracy=("correct", "mean"), unsupported=("unsupported_claim", "mean"),
        cited=("citation_supports", "count"), support=("citation_supports", "mean"),
        median_s=("latency_s", "median"), p95_s=("latency_s", lambda x: x.quantile(.95)))


def plot(df, search):
    colors = ["#64748b", "#007e79"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, key, title in zip(axes, ["course", "type"], ["По предметам", "По типам вопросов"]):
        table = df.groupby([key, "system"]).correct.mean().unstack() * 100
        table.columns = ["Qwen", "RAG"]
        table.plot.barh(ax=ax, color=colors, width=.78)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
        ax.set(xlim=(0, 115), xlabel="Верные ответы, %", ylabel="", title=title)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.09), ncol=2, frameon=False)
    fig.savefig(OUT / "answers.png", dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, mode, title in zip(axes, ["all", "filtered"], ["Весь корпус", "Задан предмет"]):
        for (method, part), color in zip(search[search["mode"] == mode].groupby("method"),
                                         ["#ca661c", "#425bb5", "#007e79", "#853c89"]):
            ax.plot(part.k, part.recall * 100, marker="o", label=method, color=color)
        ax.set(xticks=[1, 3, 5, 10], xlabel="Число фрагментов k", title=title, ylim=(0, 102))
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, ncol=2)
    axes[0].set_ylabel("Средняя полнота, %")
    fig.savefig(OUT / "retrieval.png", dpi=155)
    plt.close(fig)

def main():
    questions = read(ROOT / "data/eval/questions.csv").set_index("id")
    if not questions.index.is_unique:
        raise ValueError("Duplicate evaluation question IDs")
    runs = json.loads((OUT / "runs.json").read_text())
    labels = pd.read_csv(OUT / "labels.csv", dtype=str, keep_default_na=False)
    multi = questions[questions.type == "multi-hop"]
    if (questions.course.value_counts().tolist() != [40] * 5 or len(multi) != 20
            or questions.source_file.eq("").sum() != 10):
        raise ValueError("Unexpected evaluation split")
    def load(key, subset, systems):
        return review(ROOT / "results/runs" / runs[key], labels[labels.run == key], subset, systems)
    df = load("paired", questions, ["rag", "baseline"])
    single = load("single", multi, ["rag"])
    search = read(OUT / "retrieval.csv")
    groups = ["method", "mode", "k"]
    ids = set(questions[questions.source_file != ""].index)
    if (set(search.method) != {"bm25", "dense", "hybrid", "rerank"}
            or set(search["mode"]) != {"filtered", "all"} or set(search.k) != {1, 3, 5, 10}
            or search.duplicated(groups + ["id"]).any() or search.groupby(groups).ngroups != 32
            or not all(set(g.id) == ids for _, g in search.groupby(groups))):
        raise ValueError("Incomplete retrieval grid")
    summary = search.groupby(groups).agg(hit=("hit", "mean"), recall=("recall", "mean"),
        full=("full", "mean"), mrr=("rr", "mean"), median_ms=("latency_ms", "median")).reset_index()
    summary.to_csv(OUT / "search.csv", index=False)
    for data, name in [(df, "answers_reviewed"), (single, "single_reviewed"),
                       (citations(df, questions), "citations")]:
        data.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    for group in [[], ["course"], ["type"], ["language"]]:
        aggregate(df, group + ["system"]).to_csv(OUT / (group[0] + ".csv" if group else "overall.csv"))
    rag = df[df.system == "rag"].copy()
    ab = pd.concat([rag[rag.id.isin(multi.index)], single], ignore_index=True)
    ab["split"] = ab.steps.map(json.loads).map(bool)
    ab["full_at_5"] = pd.to_numeric(ab.full_at_5)
    ab.groupby("run").agg(n=("id","size"), split=("split","sum"), correct=("correct","sum"),
        accuracy=("correct","mean"), full=("full_at_5","mean"),
        median_s=("latency_s","median")).to_csv(OUT / "multihop_comparison.csv")
    pairs = df.pivot(index="id", columns="system", values="correct")
    b = int((pairs.rag > pairs.baseline).sum())
    c = int((pairs.rag < pairs.baseline).sum())
    pd.DataFrame([dict(rag_only=b, baseline_only=c, both=int(pairs.prod(axis=1).sum()),
                       neither=int((pairs.sum(axis=1)==0).sum()), p=mcnemar_exact(b,c),
                       difference=(b-c)/len(pairs))]).to_csv(OUT / "paired.csv", index=False)
    errors = rag[rag.correct == 0].copy()
    errors["coverage"] = pd.to_numeric(errors.full_at_5).map({1:"full",0:"incomplete"}).fillna("no_gold")
    errors[["id", "coverage", "status", "grade", "question", "reference_answer", "answer"]].to_csv(
        OUT / "errors.csv", index=False, encoding="utf-8-sig")
    plot(df, summary)
    print(aggregate(df, ["system"]).round(4).to_string())


if __name__ == "__main__":
    main()
