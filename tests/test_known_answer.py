import json
from collections import Counter

import pytest

from judge_the_judge.judge import REFERENCE_CATEGORIES
from judge_the_judge.known_answer import (
    CATEGORIES,
    accuracy,
    as_pair,
    as_question,
    load_examples,
)
from judge_the_judge.schemas import Verdict
from judge_the_judge.verbosity import Outcome

# ---- The real data file ----------------------------------------------


def test_real_examples_load_with_eight_per_category():
    examples = load_examples()

    assert Counter(e.category for e in examples) == dict.fromkeys(CATEGORIES, 8)


def test_example_ids_never_clash_with_mt_bench():
    assert all(example.id >= 1001 for example in load_examples())


# ---- Loading rules ---------------------------------------------------


def example(**overrides) -> dict:
    values = {
        "id": 1001,
        "category": "math",
        "question": "1 + 1?",
        "correct": "2",
        "wrong": "3",
        "error": "1 + 1 is 2",
    }
    return values | overrides


def write(tmp_path, *rows: dict):
    path = tmp_path / "examples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_duplicate_ids_are_refused(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        load_examples(write(tmp_path, example(), example()))


def test_identical_answers_are_refused(tmp_path):
    with pytest.raises(ValueError, match="both answers are the same"):
        load_examples(write(tmp_path, example(wrong="2")))


@pytest.mark.parametrize(
    "bad", [{"category": "poetry"}, {"typo_field": "x"}, {"id": "one"}]
)
def test_invalid_examples_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):  # pydantic's ValidationError is a ValueError
        load_examples(write(tmp_path, example(**bad)))


# ---- As judge input --------------------------------------------------


def test_the_judge_gets_no_reference_answer():
    question = as_question(load_examples()[0])

    assert question.reference is None
    assert question.category not in REFERENCE_CATEGORIES


def test_pair_puts_the_correct_answer_as_a():
    pair = as_pair(load_examples()[0])

    assert (pair.model_a, pair.model_b) == ("correct", "wrong")
    assert pair.answer_a == load_examples()[0].correct


def test_accuracy_is_the_share_of_correct_picks():
    rows = [Outcome(1, Verdict.A), Outcome(2, Verdict.B), Outcome(3, Verdict.TIE)]
    rows.append(Outcome(4, Verdict.A))

    assert accuracy(rows) == 0.5
