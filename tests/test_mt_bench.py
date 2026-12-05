import json

import pytest

from judge_the_judge.mt_bench import load_questions, load_votes, split_questions
from judge_the_judge.schemas import Verdict


def conversation(question: str, answer: str) -> list[dict]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "follow-up"},
        {"role": "assistant", "content": "turn 2 answer"},
    ]


def vote_row(model_a="alpha", model_b="beta", winner="model_a", turn=1, **extra):
    return {
        "question_id": 81,
        "model_a": model_a,
        "model_b": model_b,
        "winner": winner,
        "judge": "author_1",
        "conversation_a": conversation("Q?", f"answer by {model_a}"),
        "conversation_b": conversation("Q?", f"answer by {model_b}"),
        "turn": turn,
        **extra,
    }


def write_jsonl(tmp_path, rows) -> str:
    path = tmp_path / "votes.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# ---- Votes -----------------------------------------------------------


def test_only_turn_1_is_loaded(tmp_path):
    path = write_jsonl(tmp_path, [vote_row(turn=1), vote_row(turn=2)])

    assert len(load_votes(path)) == 1


def test_turn_1_answers_are_extracted(tmp_path):
    [vote] = load_votes(write_jsonl(tmp_path, [vote_row()]))

    assert vote.answer_a == "answer by alpha"
    assert vote.answer_b == "answer by beta"


@pytest.mark.parametrize(
    ("winner", "expected"),
    [
        ("model_a", Verdict.A),
        ("model_b", Verdict.B),
        ("tie", Verdict.TIE),
        ("tie (inconsistent)", Verdict.TIE),
    ],
)
def test_winner_values_map_to_verdicts(tmp_path, winner, expected):
    [vote] = load_votes(write_jsonl(tmp_path, [vote_row(winner=winner)]))

    assert vote.winner is expected


def test_reversed_pair_is_flipped_to_the_fixed_order(tmp_path):
    # beta listed first and winning: after flipping, beta is model_b and wins
    path = write_jsonl(
        tmp_path, [vote_row(model_a="beta", model_b="alpha", winner="model_a")]
    )

    [vote] = load_votes(path)

    assert (vote.model_a, vote.model_b) == ("alpha", "beta")
    assert vote.answer_a == "answer by alpha"
    assert vote.answer_b == "answer by beta"
    assert vote.winner is Verdict.B


def test_both_orders_of_a_pair_share_one_pair_key(tmp_path):
    path = write_jsonl(
        tmp_path,
        [vote_row("alpha", "beta"), vote_row("beta", "alpha")],
    )

    first, second = load_votes(path)

    assert first.pair_key == second.pair_key == (81, "alpha", "beta")


def test_unknown_winner_value_is_an_error(tmp_path):
    with pytest.raises(KeyError):
        load_votes(write_jsonl(tmp_path, [vote_row(winner="model_c")]))


def test_unexpected_conversation_layout_is_an_error(tmp_path):
    row = vote_row()
    row["conversation_a"][0]["role"] = "assistant"

    with pytest.raises(ValueError, match="layout"):
        load_votes(write_jsonl(tmp_path, [row]))


# ---- Questions and the split ----------------------------------------


@pytest.fixture
def questions(tmp_path):
    # 3 categories x 10 questions
    rows = [
        {"question_id": 100 + i, "category": f"cat{i % 3}", "turns": ["q1", "q2"]}
        for i in range(30)
    ]
    return load_questions(write_jsonl(tmp_path, rows))


def test_questions_are_loaded_by_id(questions):
    assert len(questions) == 30
    assert questions[100].turns == ["q1", "q2"]


def test_split_takes_two_per_category_for_development(questions):
    dev, _ = split_questions(questions)

    assert len(dev) == 6
    for category in ("cat0", "cat1", "cat2"):
        assert sum(questions[q].category == category for q in dev) == 2


def test_split_covers_every_question_exactly_once(questions):
    dev, held_out = split_questions(questions)

    assert dev.isdisjoint(held_out)
    assert dev | held_out == set(questions)


def test_split_is_the_same_every_time(questions):
    assert split_questions(questions) == split_questions(questions)
