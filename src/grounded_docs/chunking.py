"""Turn sections into chunks that fit the embedding model."""

from dataclasses import dataclass

from grounded_docs.corpus import Section

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class Chunk:
    id: str
    page: str
    heading: str
    text: str

    @property
    def indexed_text(self) -> str:
        """Text sent to the indexes. The heading gives a mid-section chunk its context."""
        return f"{self.heading}\n{self.text}"


def window_spans(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return the (start, end) spans of a sliding window over `length` characters.

    Rules:
    - the first window starts at 0
    - each next window starts `size - overlap` characters after the previous one
    - the last window ends exactly at `length`, and nothing comes after it
    - length 0 returns []
    - raise ValueError unless size > 0 and 0 <= overlap < size

    Example: length=8, size=5, overlap=2 returns [(0, 5), (3, 8)].
    A third window (6, 8) would only repeat text the second one already has.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    spans = []
    for start in range(0, length, size - overlap):
        end = min(start + size, length)
        spans.append((start, end))
        if end == length:
            break
    return spans


def chunk_sections(
    sections: list[Section], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    chunks: list[Chunk] = []
    per_page: dict[str, int] = {}
    for section in sections:
        for start, end in window_spans(len(section.text), size, overlap):
            number = per_page.get(section.page, 0)
            per_page[section.page] = number + 1
            heading = (
                section.title
                if section.heading == section.title
                else f"{section.title} > {section.heading}"
            )
            chunks.append(
                Chunk(f"{section.page}#{number}", section.page, heading, section.text[start:end])
            )
    return chunks
