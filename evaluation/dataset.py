"""Evaluation questions and the rule that decides whether a chunk answers one."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

QUESTIONS_FILE = Path(__file__).with_name("questions.yaml")


class Question(BaseModel):
    kind: Literal["identifier", "paraphrase", "lookup", "unanswerable"]
    question: str
    evidence: list[str] = []

    @model_validator(mode="after")
    def evidence_matches_kind(self) -> "Question":
        if (self.kind == "unanswerable") == bool(self.evidence):
            raise ValueError(f"evidence does not fit kind {self.kind!r}: {self.question}")
        return self


def collapse(text: str) -> str:
    return " ".join(text.split())


def contains_evidence(text: str, question: Question) -> bool:
    collapsed = collapse(text)
    return any(collapse(passage) in collapsed for passage in question.evidence)


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    return [Question.model_validate(q) for q in yaml.safe_load(path.read_text(encoding="utf-8"))]
