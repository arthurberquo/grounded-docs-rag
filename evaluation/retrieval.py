"""Compare the four search modes on the same questions. Runs locally, without an API key.

    uv run python -m evaluation.retrieval

Writes evaluation/results/retrieval.json and refreshes the table in README.md.
"""

import json
import statistics
import time
from pathlib import Path

import numpy as np

from evaluation.dataset import Question, contains_evidence, load_questions
from grounded_docs.retriever import EMBEDDING_MODEL, RERANKER_MODEL, Mode, Retriever

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results" / "retrieval.json"
README = ROOT / "README.md"
START, END = "<!-- retrieval:start -->", "<!-- retrieval:end -->"
KINDS = ("identifier", "paraphrase", "lookup")
TOP_K = 5
DEPTH = 10
LABELS = {
    Mode.BM25: "BM25 only",
    Mode.DENSE: "Vector only",
    Mode.HYBRID: "Hybrid (RRF)",
    Mode.HYBRID_RERANK: "Hybrid + reranker",
}


def first_hit(retriever: Retriever, question: Question, mode: Mode) -> int | None:
    chunks = retriever.search(question.question, mode, top_k=DEPTH)
    return next((r for r, c in enumerate(chunks, 1) if contains_evidence(c.text, question)), None)


def recall(ranks: list[int | None], k: int = TOP_K) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def paired_interval(
    a: list[int | None], b: list[int | None], samples: int = 10_000
) -> tuple[float, float]:
    """95% bootstrap interval for recall@5 of `a` minus `b`, resampling whole questions."""
    hits = [np.array([r is not None and r <= TOP_K for r in ranks], float) for ranks in (a, b)]
    difference = hits[0] - hits[1]
    picks = np.random.default_rng(0).integers(0, len(difference), (samples, len(difference)))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def evaluate(retriever: Retriever, questions: list[Question]) -> dict:
    ranks: dict[Mode, list[int | None]] = {}
    modes = {}
    for mode in Mode:
        retriever.search(questions[0].question, mode)  # load models before timing
        ranks[mode], latencies = [], []
        for question in questions:
            started = time.perf_counter()
            ranks[mode].append(first_hit(retriever, question, mode))
            latencies.append((time.perf_counter() - started) * 1000)
        by_kind = {
            kind: recall([r for r, q in zip(ranks[mode], questions, strict=True) if q.kind == kind])
            for kind in KINDS
        }
        modes[mode.value] = {
            "recall_at_1": recall(ranks[mode], 1),
            "recall_at_5": recall(ranks[mode]),
            "mrr_at_10": statistics.mean(1 / r if r else 0.0 for r in ranks[mode]),
            "recall_at_5_by_kind": by_kind,
            "median_latency_ms": statistics.median(latencies),
        }
    return {
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "chunks": len(retriever.chunks),
        "questions": len(questions),
        "modes": modes,
        "interval_vs_dense": {
            mode.value: paired_interval(ranks[mode], ranks[Mode.DENSE])
            for mode in Mode
            if mode is not Mode.DENSE
        },
        "misses": [
            {"question": q.question, "kind": q.kind, "missed_by": missed}
            for i, q in enumerate(questions)
            if (missed := [m.value for m in Mode if not (ranks[m][i] and ranks[m][i] <= TOP_K)])
        ],
    }


def render(result: dict) -> str:
    lines = [
        "| Search | Recall@5 | Identifiers | Paraphrases | Lookups | MRR@10 | Median latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, label in LABELS.items():
        row = result["modes"][mode.value]
        kinds = " | ".join(f"{row['recall_at_5_by_kind'][k]:.0%}" for k in KINDS)
        lines.append(
            f"| {label} | {row['recall_at_5']:.0%} | {kinds} | {row['mrr_at_10']:.2f} "
            f"| {row['median_latency_ms']:.0f} ms |"
        )
    low, high = result["interval_vs_dense"][Mode.HYBRID_RERANK.value]
    lines += [
        "",
        f"{result['questions']} questions over {result['chunks']} chunks. Hybrid + reranker "
        f"minus vector only, recall@5: 95% interval from {low * 100:+.0f} to {high * 100:+.0f} "
        "points.",
    ]
    return "\n".join(lines)


def update_readme(table: str) -> None:
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"README.md needs the markers {START} and {END}")
    before, rest = text.split(START, 1)
    after = rest.split(END, 1)[1]
    README.write_text(f"{before}{START}\n{table}\n{END}{after}", encoding="utf-8")


def main() -> None:
    questions = [q for q in load_questions() if q.kind != "unanswerable"]
    result = evaluate(Retriever.from_docs(), questions)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    table = render(result)
    update_readme(table)
    print(table)


if __name__ == "__main__":
    main()
