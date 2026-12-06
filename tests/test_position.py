import pytest

from judge_the_judge.agreement import Labels
from judge_the_judge.experiment import Judgment
from judge_the_judge.position import (
    binomial_p,
    change_rate,
    repeat_labels,
    repeats,
    slot_picks,
    swap_labels,
)
from judge_the_judge.schemas import Verdict

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE
PAIR = (1, "m1", "m2")


def judgment(order, verdict, *, sample=0, error=None) -> Judgment:
    return Judgment(
        experiment="e",
        judge="j",
        question_id=1,
        model_a="m1",
        model_b="m2",
        order=order,
        sample=sample,
        verdict=verdict,
        retried=False,
        error=error,
        prompt_version="v",
        cache_key=None,
    )


# ---- Swaps and repeats -----------------------------------------------


def test_swap_labels_has_one_row_per_pair():
    both = {(1, "x", "y"): (A, B), (2, "x", "y"): (A, A)}

    assert swap_labels(both) == [Labels(1, A, B), Labels(2, A, A)]


def test_repeats_pair_up_the_same_order_asked_twice():
    judgments = [
        judgment("AB", A),
        judgment("AB", B, sample=1),
        judgment("BA", A),
        judgment("BA", A, sample=1),
    ]

    assert repeats(judgments) == {(PAIR, "AB"): (A, B), (PAIR, "BA"): (A, A)}


def test_repeats_skip_failed_or_missing_calls():
    judgments = [
        judgment("AB", A),
        judgment("AB", None, sample=1, error="429"),  # repeat failed
        judgment("BA", A),  # repeat never ran
    ]

    assert repeats(judgments) == {}


def test_repeat_labels_has_one_row_per_repeated_call():
    reps = {(PAIR, "AB"): (A, B), (PAIR, "BA"): (A, A)}

    assert repeat_labels(reps) == [Labels(1, A, B), Labels(1, A, A)]


def test_change_rate_is_the_share_of_differing_verdicts():
    rows = [Labels(1, A, A), Labels(1, A, B), Labels(2, TIE, A), Labels(2, B, B)]

    assert change_rate(rows) == 0.5


# ---- Direction -------------------------------------------------------


def test_slot_picks_counts_first_and_second_position_wins():
    both = {
        (1, "x", "y"): (A, B),  # first shown won both times
        (2, "x", "y"): (A, B),
        (3, "x", "y"): (B, A),  # second shown won both times
        (4, "x", "y"): (A, A),  # consistent: no position preference
        (5, "x", "y"): (A, TIE),  # a flip, but not a clear direction
    }

    assert slot_picks(both) == (2, 1)


@pytest.mark.parametrize(
    ("k", "n", "expected"),
    [
        (5, 10, 1.0),  # a perfect 50/50 split
        (10, 10, 2 / 1024),  # all one way: only 10/10 or 0/10 as extreme
        (8, 10, 0.109375),  # 2 * P(X >= 8) = 2 * 56 / 1024
        (2, 10, 0.109375),  # the test is two-sided
        (0, 0, 1.0),  # nothing to test
    ],
)
def test_binomial_p_matches_hand_calculations(k, n, expected):
    assert binomial_p(k, n) == pytest.approx(expected)
