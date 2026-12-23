import pytest

from grounded_docs.fusion import reciprocal_rank_fusion


def test_item_found_by_both_lists_wins():
    assert [i for i, _ in reciprocal_rank_fusion([[7, 3], [3, 9]])] == [3, 7, 9]


def test_score_is_the_sum_of_reciprocal_ranks():
    scores = dict(reciprocal_rank_fusion([[1, 2], [2]], k=60))
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_ties_are_broken_by_the_lower_index():
    assert [i for i, _ in reciprocal_rank_fusion([[5], [2]])] == [2, 5]


def test_one_empty_list_keeps_the_other_order():
    assert [i for i, _ in reciprocal_rank_fusion([[], [4, 1, 9]])] == [4, 1, 9]


def test_no_rankings_is_an_empty_result():
    assert reciprocal_rank_fusion([]) == []
