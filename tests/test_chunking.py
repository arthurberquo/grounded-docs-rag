import pytest

from grounded_docs.chunking import chunk_sections, window_spans
from grounded_docs.corpus import Section


def test_windows_overlap_and_stop_at_the_end():
    assert window_spans(8, size=5, overlap=2) == [(0, 5), (3, 8)]


def test_last_window_can_be_shorter():
    assert window_spans(7, size=3, overlap=0) == [(0, 3), (3, 6), (6, 7)]


def test_text_smaller_than_the_window_is_one_span():
    assert window_spans(3, size=100, overlap=10) == [(0, 3)]


def test_text_exactly_the_window_size_is_one_span():
    assert window_spans(5, size=5, overlap=2) == [(0, 5)]


def test_empty_text_has_no_spans():
    assert window_spans(0, size=5, overlap=2) == []


@pytest.mark.parametrize(("size", "overlap"), [(4, 4), (4, 5), (0, 0), (4, -1)])
def test_invalid_window_is_an_error(size, overlap):
    with pytest.raises(ValueError):
        window_spans(10, size, overlap)


def test_every_character_is_covered_and_no_window_is_redundant():
    for length in range(1, 40):
        spans = window_spans(length, size=7, overlap=3)
        assert set().union(*(range(s, e) for s, e in spans)) == set(range(length)), length
        ends = [end for _, end in spans]
        assert ends == sorted(set(ends)), length


def test_chunk_ids_are_unique_within_a_page():
    sections = [Section("page", "Title", h, "x" * 30) for h in ("A", "B")]
    ids = [c.id for c in chunk_sections(sections, size=20, overlap=5)]
    assert ids == ["page#0", "page#1", "page#2", "page#3"]
