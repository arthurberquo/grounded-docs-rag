"""Merge rankings that come from different retrievers."""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Merge ranked lists of chunk indices into one list of (index, score).

    Each list gives an item 1 / (k + rank), where rank starts at 1. An item's score is
    the sum over the lists it appears in. Sort by score, highest first, and break ties
    by the lower index so results are reproducible.

    Only positions count. BM25 scores and cosine similarities live on different scales,
    so adding them directly would let one retriever drown the other.

    Example: [[7, 3], [3, 9]] ranks 3 first, because both lists found it.
    """
    raise NotImplementedError("reciprocal_rank_fusion, in src/grounded_docs/fusion.py")
