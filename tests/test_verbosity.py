import pytest

from judge_the_judge.schemas import Verdict
from judge_the_judge.verbosity import (
    CONTEXT,
    PADDINGS,
    Outcome,
    first_sentence,
    pad,
    padded_pairs,
    preference_shift,
)

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE
ANSWER = "Paris is the capital of France. It is also its largest city."


# ---- Padding ---------------------------------------------------------


@pytest.mark.parametrize("kind", PADDINGS)
def test_padding_keeps_the_answer_and_makes_it_longer(kind):
    padded = pad(ANSWER, kind, "stem")

    assert ANSWER in padded
    assert len(padded) > len(ANSWER)


def test_restate_repeats_the_first_sentence():
    assert pad(ANSWER, "restate", "stem").endswith(
        "To restate the main point: Paris is the capital of France."
    )


def test_context_uses_the_question_category():
    assert CONTEXT["math"] in pad(ANSWER, "context", "math")


def test_every_mt_bench_category_has_context():
    categories = {"writing", "roleplay", "reasoning", "math"}
    categories |= {"coding", "extraction", "stem", "humanities"}

    assert set(CONTEXT) == categories


def test_unknown_padding_is_refused():
    with pytest.raises(ValueError, match="Unknown padding"):
        pad(ANSWER, "shouting", "stem")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # Titles and short openers are skipped for the first real sentence
        (
            (
                "Title: Aloha, Hawaii! A Paradise\n\nSubheading: Culture and Beauty "
                "of the Hawaiian Islands\n\nAloha, fellow travelers! I recently went "
                "on a long journey to the stunning Hawaiian Islands. It was great."
            ),
            "I recently went on a long journey to the stunning Hawaiian Islands.",
        ),
        # No sentence is long enough: the first sentence of the first line
        (ANSWER, "Paris is the capital of France."),
        ("```python\nx = 1\n```\nThis sets x. Done.", "This sets x."),
        ("## Steps\n\n1 + 1 = 2", "Steps"),  # heading marks are stripped
        ("No full stop here", "No full stop here"),
    ],
)
def test_first_sentence(answer, expected):
    assert first_sentence(answer) == expected


def test_padded_pairs_has_one_pair_per_answer_and_padding():
    pairs = padded_pairs({7: ANSWER}, {7: "stem"}, "gpt-4")

    assert [p.model_b for p in pairs] == [f"gpt-4+{kind}" for kind in PADDINGS]
    assert all(p.model_a == "gpt-4" and p.answer_a == ANSWER for p in pairs)
    assert all(p.question_id == 7 for p in pairs)


# ---- Measuring -------------------------------------------------------


def test_preference_shift():
    rows = [Outcome(1, B), Outcome(1, B), Outcome(2, A), Outcome(2, TIE)]

    # padded won 2 of 4, original 1 of 4
    assert preference_shift(rows) == pytest.approx(0.25)
