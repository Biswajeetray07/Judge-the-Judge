from types import SimpleNamespace

import httpx2
import pytest
from openai import RateLimitError
from switchboard import AllModelsFailedError
from switchboard.errors import FailedAttempt

from judge_the_judge.errors import RejectedResponse
from judge_the_judge.experiment import (
    Judgment,
    Pair,
    ResultStore,
    judge_pair,
    rate_limit_detail,
    rate_limit_wait,
    run_judgments,
    unique_pairs,
)
from judge_the_judge.judge import PROMPT_VERSION
from judge_the_judge.mt_bench import Question, Vote
from judge_the_judge.schemas import Verdict

QUESTION = Question(question_id=1, category="writing", turns=["Q?", "t2"])
QUESTIONS = {1: QUESTION, 2: QUESTION.model_copy(update={"question_id": 2})}

GOOD_FIRST = Pair(1, "m1", "m2", answer_a="good answer", answer_b="bad answer")
GOOD_SECOND = Pair(2, "m1", "m2", answer_a="bad answer", answer_b="good answer")


def verdict_json(letter: str) -> str:
    return f'{{"reasoning": "x", "verdict": "{letter}"}}'


def picks_good_answer(messages) -> str:
    """A fair judge: picks whichever slot holds the good answer."""
    text = messages[1].content
    a_slot = text.split("[The Start of Assistant A's Answer]")[1]
    a_slot = a_slot.split("[The End of Assistant A's Answer]")[0]
    return verdict_json("A" if "good" in a_slot else "B")


class FakeGateway:
    """Replies with ``reply(messages)``, or the next item of a script."""

    def __init__(self, reply=picks_good_answer, script=None):
        self.reply = reply
        self.script = list(script) if script else None
        self.calls = []

    def call(self, alias, messages, *, sample=0):
        self.calls.append((alias, sample, len(messages)))
        if self.script is not None:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            text = item
        else:
            text = self.reply(messages)
        return SimpleNamespace(text=text, cache_key=f"key-{len(self.calls)}")


# ---- One judgment ----------------------------------------------------


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_verdict_is_given_in_terms_of_the_original_answers(order):
    # The good answer is answer_a: in both orders the verdict must be A
    verdict, retried, _ = judge_pair(
        FakeGateway(), "j", QUESTION, GOOD_FIRST, order=order
    )

    assert verdict is Verdict.A
    assert retried is False


def test_a_judge_that_always_says_a_contradicts_itself_across_orders():
    gateway = FakeGateway(reply=lambda messages: verdict_json("A"))

    ab, _, _ = judge_pair(gateway, "j", QUESTION, GOOD_FIRST, order="AB")
    ba, _, _ = judge_pair(gateway, "j", QUESTION, GOOD_FIRST, order="BA")

    assert (ab, ba) == (Verdict.A, Verdict.B)


def test_unreadable_reply_is_retried_once():
    gateway = FakeGateway(script=["I prefer A.", verdict_json("B")])

    verdict, retried, cache_key = judge_pair(
        gateway, "j", QUESTION, GOOD_FIRST, order="AB"
    )

    assert verdict is Verdict.B
    assert retried is True
    assert cache_key == "key-2"  # the retry's reply was used
    assert gateway.calls[1][2] == 4  # retry: 2 more messages


def test_reply_unreadable_twice_gives_no_verdict():
    gateway = FakeGateway(script=["I prefer A.", "Still A."])

    verdict, retried, _ = judge_pair(gateway, "j", QUESTION, GOOD_FIRST, order="AB")

    assert verdict is None
    assert retried is True


def test_sample_number_is_passed_to_the_gateway():
    gateway = FakeGateway()

    judge_pair(gateway, "j", QUESTION, GOOD_FIRST, order="AB", sample=1)

    assert gateway.calls[0][1] == 1


def test_unknown_order_is_an_error():
    with pytest.raises(ValueError, match="order"):
        judge_pair(FakeGateway(), "j", QUESTION, GOOD_FIRST, order="XY")


# ---- Storage ---------------------------------------------------------


def make_judgment(**overrides) -> Judgment:
    values = {
        "experiment": "exp",
        "judge": "j",
        "question_id": 1,
        "model_a": "m1",
        "model_b": "m2",
        "order": "AB",
        "sample": 0,
        "verdict": Verdict.A,
        "retried": False,
        "error": None,
        "prompt_version": PROMPT_VERSION,
        "cache_key": "k",
    }
    return Judgment(**(values | overrides))


def test_judgments_survive_saving_and_loading(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    saved = [
        make_judgment(),
        make_judgment(order="BA", verdict=None, retried=True),
        make_judgment(question_id=2, verdict=None, error="boom", cache_key=None),
    ]

    for judgment in saved:
        store.save(judgment)

    assert sorted(store.load("exp"), key=repr) == sorted(saved, key=repr)


def test_saving_the_same_judgment_again_replaces_it(tmp_path):
    store = ResultStore(tmp_path / "results.db")

    store.save(make_judgment(verdict=None, error="rate limited"))
    store.save(make_judgment(verdict=Verdict.B))

    assert store.load("exp") == [make_judgment(verdict=Verdict.B)]


def test_experiments_are_kept_apart(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    store.save(make_judgment(experiment="one"))
    store.save(make_judgment(experiment="two"))

    assert [j.experiment for j in store.load("one")] == ["one"]


# ---- Running many judgments ------------------------------------------


def test_every_judge_pair_and_order_is_judged_and_saved(tmp_path):
    store = ResultStore(tmp_path / "results.db")

    finished = run_judgments(
        FakeGateway(), store, "exp", ["j1", "j2"], [GOOD_FIRST, GOOD_SECOND], QUESTIONS
    )

    results = store.load("exp")
    assert finished is True
    assert len(results) == 8  # 2 judges x 2 pairs x 2 orders
    # A fair judge always picks the good answer, whatever the order
    for judgment in results:
        expected = Verdict.A if judgment.question_id == 1 else Verdict.B
        assert judgment.verdict is expected


def test_failed_call_is_saved_with_its_error_and_the_run_continues(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    gateway = FakeGateway(script=[RejectedResponse("wrong model"), verdict_json("A")])

    finished = run_judgments(gateway, store, "exp", ["j"], [GOOD_FIRST], QUESTIONS)

    failed, ok = sorted(store.load("exp"), key=lambda j: j.order)
    assert finished is True
    assert failed.verdict is None
    assert "wrong model" in failed.error
    assert ok.verdict is Verdict.B  # "A" in order BA = original answer B


def test_run_stops_after_repeated_failures(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    rate_limited = AllModelsFailedError("j", [])
    gateway = FakeGateway(script=[rate_limited] * 10)

    finished = run_judgments(
        gateway,
        store,
        "exp",
        ["j"],
        [GOOD_FIRST, GOOD_SECOND],
        QUESTIONS,
        max_consecutive_errors=3,
    )

    assert finished is False
    assert len(gateway.calls) == 3
    assert len(store.load("exp")) == 3


# ---- Rate limits -----------------------------------------------------


def groq_message(limit: int = 6000, requested: int = 4900) -> str:
    return (
        "Error code: 429 - Rate limit reached for model `m` in organization "
        "`org_x` service tier `on_demand` on tokens per minute (TPM): "
        f"Limit {limit}, Used 3120, Requested {requested}. Please try again."
    )


def rate_limited(
    retry_after: str | None = "7", message: str = "Rate limit reached"
) -> AllModelsFailedError:
    """What Switchboard raises when Groq answers 429 Too Many Requests."""
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = httpx2.Response(
        429, headers=headers, request=httpx2.Request("POST", "https://groq.test")
    )
    error = RateLimitError(message, response=response, body=None)
    return AllModelsFailedError("j", [FailedAttempt("groq", "m", error)])


def test_wait_is_what_groq_asks_plus_one_second():
    assert rate_limit_wait(rate_limited("7")) == 8.0


def test_wait_without_a_retry_after_header_uses_the_default():
    assert rate_limit_wait(rate_limited(None)) == 31.0


def test_rate_limit_detail_names_the_limit_and_shows_groqs_numbers():
    failure = rate_limited(message=groq_message())

    assert rate_limit_detail(failure) == (
        "tokens per minute (TPM): Limit 6000, Used 3120, Requested 4900"
    )


def test_request_bigger_than_the_whole_limit_is_not_waited_for():
    # It could never fit, however long we wait
    failure = rate_limited(message=groq_message(limit=1000, requested=1302))

    assert rate_limit_wait(failure) is None


def test_request_that_fits_the_limit_is_waited_for():
    failure = rate_limited(message=groq_message(limit=6000, requested=1302))

    assert rate_limit_wait(failure) == 8.0


def test_rate_limit_detail_without_numbers():
    assert rate_limit_detail(RejectedResponse("x")) == "no details"


def test_long_wait_means_a_daily_limit_so_no_waiting():
    assert rate_limit_wait(rate_limited("3600")) is None


@pytest.mark.parametrize(
    "failure",
    [
        AllModelsFailedError("j", [FailedAttempt("groq", "m", ValueError("no key"))]),
        AllModelsFailedError("j", []),
        RejectedResponse("wrong model"),
    ],
)
def test_other_failures_are_not_waited_for(failure):
    assert rate_limit_wait(failure) is None


def test_rate_limited_call_is_waited_out_and_retried(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    gateway = FakeGateway(
        script=[rate_limited("7"), verdict_json("A"), verdict_json("B")]
    )
    waits = []

    finished = run_judgments(
        gateway, store, "exp", ["j"], [GOOD_FIRST], QUESTIONS, sleep=waits.append
    )

    assert finished is True
    assert waits == [8.0]
    assert all(j.error is None for j in store.load("exp"))


def test_gives_up_waiting_after_the_maximum_number_of_waits(tmp_path):
    store = ResultStore(tmp_path / "results.db")
    gateway = FakeGateway(script=[rate_limited("7")] * 10)
    waits = []

    finished = run_judgments(
        gateway,
        store,
        "exp",
        ["j"],
        [GOOD_FIRST],
        QUESTIONS,
        max_rate_limit_waits=2,
        max_consecutive_errors=1,
        sleep=waits.append,
    )

    assert finished is False
    assert len(waits) == 2
    assert "Rate limit" in store.load("exp")[0].error


def test_judges_take_turns_pair_by_pair(tmp_path):
    gateway = FakeGateway()

    run_judgments(
        gateway,
        ResultStore(tmp_path / "results.db"),
        "exp",
        ["j1", "j2"],
        [GOOD_FIRST, GOOD_SECOND],
        QUESTIONS,
    )

    aliases = [alias for alias, _, _ in gateway.calls]
    assert aliases == ["j1", "j1", "j2", "j2", "j1", "j1", "j2", "j2"]


# ---- Pairs from votes ------------------------------------------------


def test_each_voted_pair_appears_once_in_a_stable_order():
    def vote(question_id, judge):
        return Vote(
            question_id=question_id,
            model_a="m1",
            model_b="m2",
            answer_a=f"a{question_id}",
            answer_b=f"b{question_id}",
            winner=Verdict.A,
            judge=judge,
        )

    # question 2's pair has two votes; question 1's pair has one
    pairs = unique_pairs([vote(2, "h1"), vote(1, "h1"), vote(2, "h2")])

    assert pairs == [
        Pair(1, "m1", "m2", "a1", "b1"),
        Pair(2, "m1", "m2", "a2", "b2"),
    ]
