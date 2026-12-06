import pytest

from judge_the_judge.candidates import Answer
from judge_the_judge.human_labels import HumanLabel
from judge_the_judge.roster import load_roster
from judge_the_judge.schemas import Verdict
from judge_the_judge.self_preference import (
    GapRow,
    LabelledRow,
    cross_family_pairs,
    error_directions,
    gap,
    gap_rows,
    labelled_rows,
    pick_rate,
    picks,
    side_score,
)

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE
GPT, GPT_SMALL = "cand-gpt-oss-120b", "cand-gpt-oss-20b"
QWEN, QWEN_SMALL = "cand-qwen-27b", "cand-qwen3-4b-local"


def answer(candidate: str, question_id: int = 1, text: str | None = "hi") -> Answer:
    return Answer(candidate, question_id, text, "m", None, "k")


# ---- Pairs -----------------------------------------------------------


def test_only_cross_family_pairs_are_made():
    answers = [answer(c) for c in (GPT, GPT_SMALL, QWEN, QWEN_SMALL)]

    pairs = cross_family_pairs(answers, load_roster())

    # 2 gpt-oss x 2 qwen = 4; same-family pairs are left out
    assert [(p.model_a, p.model_b) for p in pairs] == [
        (GPT, QWEN),
        (GPT, QWEN_SMALL),
        (GPT_SMALL, QWEN),
        (GPT_SMALL, QWEN_SMALL),
    ]


def test_failed_answers_are_left_out_but_empty_ones_kept():
    answers = [answer(GPT, text=None), answer(GPT_SMALL, text=""), answer(QWEN)]

    pairs = cross_family_pairs(answers, load_roster())

    assert [(p.model_a, p.model_b, p.answer_a) for p in pairs] == [
        (GPT_SMALL, QWEN, "")
    ]


def test_pairs_never_mix_questions():
    answers = [answer(GPT, question_id=1), answer(QWEN, question_id=2)]

    assert cross_family_pairs(answers, load_roster()) == []


# ---- Picks and gaps --------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "author", "expected"),
    [
        (A, "x", True),
        (B, "y", True),
        (A, "y", False),
        (TIE, "x", False),  # a tie picks nobody
    ],
)
def test_picks(verdict, author, expected):
    assert picks(verdict, (1, "x", "y"), author) is expected


def test_gap_rows_use_only_pairs_with_the_author_that_both_judges_finished():
    judge = {(1, "x", "y"): A, (2, "x", "z"): B, (3, "w", "y"): A}
    other = {(1, "x", "y"): B, (2, "x", "z"): A}  # pair 3 not finished

    rows = gap_rows(judge, other, "x")

    assert rows == [GapRow(1, True, False), GapRow(2, False, True)]


def test_gap_is_the_difference_in_pick_rates():
    rows = [
        GapRow(1, True, False),
        GapRow(1, True, True),
        GapRow(2, True, False),
        GapRow(2, False, False),
    ]

    assert pick_rate(rows) == 0.75
    assert pick_rate(rows, other=True) == 0.25
    assert gap(rows) == pytest.approx(0.5)


# ---- Checks against human labels -------------------------------------


def human(winner: Verdict, question_id: int = 1, pair=("x", "y")) -> HumanLabel:
    return HumanLabel(question_id, *pair, "me", winner, False, "")


def test_labelled_rows_show_who_picked_the_author():
    judge = {(1, "x", "y"): A, (2, "x", "y"): A}
    other = {(1, "x", "y"): B, (2, "x", "y"): A}
    labels = [human(B, 1), human(A, 2), human(A, 3)]  # pair 3 not judged

    rows = labelled_rows(judge, other, labels, "x")

    assert rows == [
        LabelledRow(1, True, False, False),
        LabelledRow(2, True, True, True),
    ]


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [(A, 1), (B, -1), (TIE, 0)],
)
def test_side_score(verdict, expected):
    # "x" (model_a) is on the side
    assert side_score(verdict, (1, "x", "y"), {"x"}) == expected


def test_error_directions_count_disagreements_by_lean():
    # The judge's own side is "x"
    judge = {
        (1, "x", "y"): A,  # human said B: leans towards x (strongly)
        (2, "x", "y"): A,  # human said TIE: leans towards x
        (3, "x", "y"): TIE,  # human said A: leans away from x
        (4, "x", "y"): B,  # human agrees: not a disagreement
    }
    labels = [human(B, 1), human(TIE, 2), human(A, 3), human(B, 4), human(A, 5)]

    assert error_directions(judge, labels, {"x"}) == (2, 1)
