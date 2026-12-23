"""Check in code, not with another model, that every claim is backed by its source."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(description="One factual statement that answers part of the question")
    chunk_id: str = Field(description="Id of the source that supports the statement")
    quote: str = Field(description="Exact words copied from that source")


@dataclass(frozen=True)
class CitationCheck:
    supported: list[Claim]
    rejected: list[Claim]


def verify_claims(claims: Sequence[Claim], sources: Mapping[str, str]) -> CitationCheck:
    """Separate claims whose quote really is in the cited source from the others.

    `sources` maps the id of each retrieved chunk to its text. A claim is supported when:
    - its chunk_id is one of the retrieved chunks, and
    - its quote, with any run of whitespace treated as one space, appears in that chunk

    A blank quote is rejected: the empty string is inside every text. Matching is case
    sensitive, because `delta.appendOnly` and `delta.appendonly` are different names.
    Keep the original order in both lists.
    """
    supported, rejected = [], []
    for claim in claims:
        quote = _one_line(claim.quote)
        source = _one_line(sources.get(claim.chunk_id, ""))
        (supported if quote and quote in source else rejected).append(claim)
    return CitationCheck(supported, rejected)


def _one_line(text: str) -> str:
    return " ".join(text.split())
