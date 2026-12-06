from types import SimpleNamespace

from judge_the_judge.candidates import (
    Answer,
    AnswerStore,
    generate_answers,
    select_questions,
)
from judge_the_judge.errors import RejectedResponse
from judge_the_judge.mt_bench import Question


def question(question_id: int, category: str) -> Question:
    return Question(
        question_id=question_id, category=category, turns=[f"Q{question_id}?"]
    )


QUESTIONS = {
    1: question(1, "math"),
    2: question(2, "math"),
    3: question(3, "math"),
    4: question(4, "writing"),
    5: question(5, "writing"),
}


class FakeGateway:
    """Answers "<alias> says hi"; raises the errors given for an alias."""

    def __init__(self, failing: dict[str, Exception] | None = None):
        self.failing = failing or {}
        self.calls = []

    def call(self, alias, messages, *, sample=0):
        self.calls.append((alias, messages[0].content))
        if alias in self.failing:
            raise self.failing[alias]
        return SimpleNamespace(
            text=f"{alias} says hi", model_used=f"id/{alias}", cache_key="k"
        )


# ---- Choosing questions ----------------------------------------------


def test_same_number_of_questions_from_each_category():
    chosen = select_questions(set(QUESTIONS), QUESTIONS, per_category=2)

    categories = [QUESTIONS[q].category for q in chosen]
    assert sorted(categories) == ["math", "math", "writing", "writing"]


def test_question_choice_is_the_same_every_time():
    first = select_questions(set(QUESTIONS), QUESTIONS, per_category=1)

    assert select_questions(set(QUESTIONS), QUESTIONS, per_category=1) == first


def test_small_category_gives_what_it_has():
    chosen = select_questions({1, 4}, QUESTIONS, per_category=3)

    assert chosen == [1, 4]


# ---- Generating answers ----------------------------------------------


def test_every_candidate_answers_every_question(tmp_path):
    store = AnswerStore(tmp_path / "results.db")
    gateway = FakeGateway()

    finished = generate_answers(gateway, store, ["c1", "c2"], [1, 4], QUESTIONS)

    assert finished is True
    assert gateway.calls == [("c1", "Q1?"), ("c2", "Q1?"), ("c1", "Q4?"), ("c2", "Q4?")]
    answer = next(a for a in store.load() if (a.candidate, a.question_id) == ("c2", 4))
    assert answer == Answer("c2", 4, "c2 says hi", "id/c2", None, "k")


def test_failed_answer_is_saved_with_its_error(tmp_path):
    store = AnswerStore(tmp_path / "results.db")
    gateway = FakeGateway(failing={"c2": RejectedResponse("wrong model")})

    finished = generate_answers(gateway, store, ["c1", "c2"], [1], QUESTIONS)

    failed = next(a for a in store.load() if a.candidate == "c2")
    assert finished is True
    assert failed.text is None
    assert "wrong model" in failed.error


def test_run_stops_after_repeated_failures(tmp_path):
    store = AnswerStore(tmp_path / "results.db")
    gateway = FakeGateway(failing={"c1": RejectedResponse("down")})

    finished = generate_answers(
        gateway, store, ["c1"], [1, 2, 3, 4, 5], QUESTIONS, max_consecutive_errors=2
    )

    assert finished is False
    assert len(gateway.calls) == 2


# ---- Storage ---------------------------------------------------------


def test_saving_the_same_answer_again_replaces_it(tmp_path):
    store = AnswerStore(tmp_path / "results.db")

    store.save(Answer("c1", 1, None, None, "rate limited", None))
    store.save(Answer("c1", 1, "hi", "id/c1", None, "k"))

    assert store.load() == [Answer("c1", 1, "hi", "id/c1", None, "k")]
