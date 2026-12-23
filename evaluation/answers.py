"""Measure generated answers: refusals, invented quotes and cost. Needs an API key.

    uv run python -m evaluation.answers --limit 5   # try a few first
    uv run python -m evaluation.answers

Writes evaluation/results/answers.json only when every question ran.
"""

import argparse
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from evaluation.dataset import contains_evidence, load_questions
from grounded_docs.answer import MODEL, GenerationError, answer_question
from grounded_docs.retriever import Retriever

RESULTS = Path(__file__).with_name("results") / "answers.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    limit = parser.parse_args().limit
    load_dotenv()

    questions = load_questions()[:limit]
    retriever, client = Retriever.from_docs(), anthropic.Anthropic()
    rows = []
    for question in questions:
        chunks = retriever.search(question.question)
        sources = {c.id: c.text for c in chunks}
        row = {"question": question.question, "kind": question.kind}
        try:
            answer = answer_question(question.question, chunks, client)
        except GenerationError as error:
            rows.append(row | {"error": str(error)})
            continue
        rows.append(
            row
            | {
                "answered": answer.answerable,
                "cites_evidence": any(
                    contains_evidence(sources[c.chunk_id], question) for c in answer.claims
                ),
                "claims": [c.model_dump() for c in answer.claims],
                "dropped_claims": len(answer.rejected),
                "attempts": answer.attempts,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
            }
        )
        print(f"{'answered' if answer.answerable else 'refused ':8} {question.question}")

    done = [r for r in rows if "error" not in r]
    covered = [r for r in done if r["kind"] != "unanswerable"]
    outside = [r for r in done if r["kind"] == "unanswerable"]
    summary = {
        "model": MODEL,
        "questions": len(rows),
        "errors": len(rows) - len(done),
        "answers_citing_evidence": f"{sum(r['cites_evidence'] for r in covered)}/{len(covered)}",
        "wrong_refusals": f"{sum(not r['answered'] for r in covered)}/{len(covered)}",
        "correct_refusals": f"{sum(not r['answered'] for r in outside)}/{len(outside)}",
        "questions_retried": sum(r["attempts"] > 1 for r in done),
        "dropped_claims": sum(r["dropped_claims"] for r in done),
        "input_tokens": sum(r["input_tokens"] for r in done),
        "output_tokens": sum(r["output_tokens"] for r in done),
    }
    print(json.dumps(summary, indent=2))
    if limit is None:
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
