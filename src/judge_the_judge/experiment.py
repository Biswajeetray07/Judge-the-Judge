"""
Running judges over pairs of answers, and storing every verdict.

Each pair is judged in both orders: "AB" shows answer_a as Assistant A,
"BA" shows it as Assistant B. Verdicts are always stored in terms of the
ORIGINAL answers (a "BA" verdict is converted with Verdict.swapped()), so
the two orders can be compared directly.
"""

import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import NamedTuple

from openai import RateLimitError
from switchboard import AllModelsFailedError

from judge_the_judge.errors import RejectedResponse
from judge_the_judge.gateway import Gateway
from judge_the_judge.judge import (
    PROMPT_VERSION,
    build_messages,
    parse_verdict,
    retry_messages,
)
from judge_the_judge.mt_bench import Question, Vote
from judge_the_judge.paths import PROJECT_ROOT
from judge_the_judge.schemas import Verdict

RESULTS_PATH = PROJECT_ROOT / "data" / "experiments" / "results.db"

# Groq's free tier limits tokens per minute; waits are in seconds
DEFAULT_RATE_LIMIT_WAIT = 30.0
MAX_RATE_LIMIT_WAIT = 120.0

# Groq's 429 message, e.g. "... on tokens per minute (TPM): Limit 8000,
# Used 7413, Requested 1302. Please try again in 5.2s."
_GROQ_LIMIT = re.compile(
    r"on (?P<kind>[\w ]+\(\w+\)): Limit (?P<limit>\d+), "
    r"(?:Used (?P<used>\d+), )?Requested (?P<requested>\d+)"
)


class Pair(NamedTuple):
    question_id: int
    model_a: str
    model_b: str
    answer_a: str
    answer_b: str


def unique_pairs(votes: list[Vote]) -> list[Pair]:
    """Each voted-on pair once, in a stable order (sorted by pair key)."""

    pairs = {
        vote.pair_key: Pair(*vote.pair_key, vote.answer_a, vote.answer_b)
        for vote in votes
    }
    return [pairs[key] for key in sorted(pairs)]


@dataclass(frozen=True)
class Judgment:
    """One judge's verdict on one pair, in one order."""

    experiment: str
    judge: str
    question_id: int
    model_a: str
    model_b: str
    order: str  # "AB" or "BA"
    sample: int  # 0, or 1, 2, ... for deliberate repeats
    # In terms of the original answers. None: the call failed (see error)
    # or the reply could not be read even after one retry.
    verdict: Verdict | None
    retried: bool  # the first reply could not be read
    error: str | None
    prompt_version: str
    cache_key: str | None  # the call whose reply was used

    @property
    def pair_key(self) -> tuple[int, str, str]:
        return (self.question_id, self.model_a, self.model_b)


def judge_pair(
    gateway: Gateway,
    judge: str,
    question: Question,
    pair: Pair,
    *,
    order: str,
    sample: int = 0,
) -> tuple[Verdict | None, bool, str]:
    """
    One judge call (plus one retry if the reply can't be read).

    Returns (verdict in terms of the original answers, retried, cache key).
    """

    if order == "AB":
        first, second = pair.answer_a, pair.answer_b
    elif order == "BA":
        first, second = pair.answer_b, pair.answer_a
    else:
        raise ValueError(f"order must be 'AB' or 'BA', not {order!r}")

    messages = build_messages(question, first, second)
    result = gateway.call(judge, messages, sample=sample)
    verdict = parse_verdict(result.text)
    retried = verdict is None

    if retried:
        result = gateway.call(
            judge, retry_messages(messages, result.text), sample=sample
        )
        verdict = parse_verdict(result.text)

    if verdict is not None and order == "BA":
        verdict = verdict.swapped()

    return verdict, retried, result.cache_key


def rate_limit_wait(failure: Exception) -> float | None:
    """
    Seconds to wait before trying again, or None if waiting won't help.

    Only a rate limit (HTTP 429) is worth waiting for, and only a short
    one: Groq's "retry-after" header says how long. A wait over
    MAX_RATE_LIMIT_WAIT means a daily limit, so None.
    """

    attempts = getattr(failure, "failures", None)
    if not attempts:
        return None

    waits = []
    for attempt in attempts:
        if not isinstance(attempt.error, RateLimitError):
            return None

        # A request bigger than the whole limit can never fit: don't wait
        match = _GROQ_LIMIT.search(str(attempt.error))
        if match and int(match.group("requested")) > int(match.group("limit")):
            return None

        header = attempt.error.response.headers.get("retry-after")
        try:
            waits.append(float(header))
        except (TypeError, ValueError):  # missing or not a number of seconds
            waits.append(DEFAULT_RATE_LIMIT_WAIT)

    wait = max(waits) + 1  # one extra second so the window has really reset
    return wait if wait <= MAX_RATE_LIMIT_WAIT else None


def rate_limit_detail(failure: Exception) -> str:
    """
    Which limit was hit and Groq's numbers, e.g. "tokens per minute (TPM):
    Limit 6000, Used 3120, Requested 4900". Read from the provider's own
    error: Switchboard's summary message is cut short.
    """

    attempts = getattr(failure, "failures", None)
    match = _GROQ_LIMIT.search(str(attempts[-1].error)) if attempts else None
    return match.group(0).removeprefix("on ") if match else "no details"


def call_patiently[T](
    call: Callable[[], T],
    label: str,
    *,
    max_rate_limit_waits: int = 10,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[T | None, str | None]:
    """
    Run ``call()``. A short rate limit ("tokens per minute") is waited out
    and the call tried again; other failures are not retried here.

    Returns (result, None) on success, or (None, error text) on failure.
    """

    for attempt in range(max_rate_limit_waits + 1):
        try:
            return call(), None
        except (AllModelsFailedError, RejectedResponse) as failure:
            wait = rate_limit_wait(failure)
            if wait is not None and attempt < max_rate_limit_waits:
                print(
                    f"  rate limited ({label}, {rate_limit_detail(failure)}), "
                    f"waiting {wait:.0f} s"
                )
                sleep(wait)
                continue
            return None, f"{type(failure).__name__}: {failure}"
    raise AssertionError("unreachable: the last attempt always returns")


def run_judgments(
    gateway: Gateway,
    store: "ResultStore",
    experiment: str,
    judges: list[str],
    pairs: list[Pair],
    questions: dict[int, Question],
    *,
    orders: tuple[str, ...] = ("AB", "BA"),
    sample: int = 0,
    max_consecutive_errors: int = 3,
    # A per-minute limit always clears, so be patient; daily limits are
    # caught earlier by rate_limit_wait() returning None
    max_rate_limit_waits: int = 10,
    on_judgment: Callable[[Judgment], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """
    Judge every pair with every judge in every order, saving each result.

    Judges take turns pair by pair, which spreads the load across models
    (Groq's rate limits are per model).

    A short rate limit ("tokens per minute") is waited out and the same
    call is tried again. Other failures are saved with their error; after
    ``max_consecutive_errors`` of them in a row (e.g. a daily limit) the
    run stops and returns False. Running again later is safe: finished
    calls come back from the cache at no cost.
    """

    consecutive_errors = 0

    for pair in pairs:
        for judge in judges:
            for order in orders:
                result, error = call_patiently(
                    partial(
                        judge_pair,
                        gateway,
                        judge,
                        questions[pair.question_id],
                        pair,
                        order=order,
                        sample=sample,
                    ),
                    judge,
                    max_rate_limit_waits=max_rate_limit_waits,
                    sleep=sleep,
                )
                verdict, retried, cache_key = result or (None, False, None)
                consecutive_errors = consecutive_errors + 1 if error else 0

                judgment = Judgment(
                    experiment=experiment,
                    judge=judge,
                    question_id=pair.question_id,
                    model_a=pair.model_a,
                    model_b=pair.model_b,
                    order=order,
                    sample=sample,
                    verdict=verdict,
                    retried=retried,
                    error=error,
                    prompt_version=PROMPT_VERSION,
                    cache_key=cache_key,
                )
                store.save(judgment)
                if on_judgment is not None:
                    on_judgment(judgment)

                if consecutive_errors >= max_consecutive_errors:
                    return False
    return True


def progress_printer(calls: int) -> Callable[[Judgment], None]:
    """For run_judgments(on_judgment=...): one line per finished judgment."""

    done = 0

    def show(judgment: Judgment) -> None:
        nonlocal done
        done += 1
        outcome = judgment.verdict.value if judgment.verdict else "UNREADABLE"
        if judgment.error:
            # The last line names the real cause, e.g. the rate limit hit
            outcome = f"ERROR {judgment.error.splitlines()[-1].strip()[:200]}"
        retried = " (retried)" if judgment.retried else ""
        print(
            f"[{done}/{calls}] {judgment.judge} q{judgment.question_id} "
            f"{judgment.model_a} vs {judgment.model_b} {judgment.order}: "
            f"{outcome}{retried}"
        )

    return show


class ResultStore:
    """
    One SQLite table, one row per Judgment. Saving the same judge / pair /
    order / sample again replaces the old row, so a re-run fills in what
    failed before.
    """

    COLUMNS = tuple(field.name for field in fields(Judgment))

    def __init__(self, path: str | Path = RESULTS_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = ["experiment", "judge", "question_id", "model_a", "model_b"]
        key += ["order", "sample"]
        self._execute(
            "CREATE TABLE IF NOT EXISTS judgments ("
            f"{', '.join(map(_quote, self.COLUMNS))}, recorded_at, "
            f"PRIMARY KEY ({', '.join(map(_quote, key))}))"
        )

    def save(self, judgment: Judgment) -> None:
        row = asdict(judgment)
        row["verdict"] = judgment.verdict.value if judgment.verdict else None
        row["recorded_at"] = datetime.now(UTC).isoformat()
        names = list(row)
        self._execute(
            f"INSERT OR REPLACE INTO judgments ({', '.join(map(_quote, names))}) "
            f"VALUES ({', '.join('?' * len(names))})",
            tuple(row.values()),
        )

    def load(self, experiment: str) -> list[Judgment]:
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(map(_quote, self.COLUMNS))} FROM judgments "
                "WHERE experiment = ?",
                (experiment,),
            ).fetchall()

        judgments = []
        for row in rows:
            values = dict(zip(self.COLUMNS, row, strict=True))
            values["verdict"] = (
                Verdict(values["verdict"]) if values["verdict"] else None
            )
            values["retried"] = bool(values["retried"])
            judgments.append(Judgment(**values))
        return judgments

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(sql, params)


def _quote(name: str) -> str:
    # "order" is an SQL keyword, so every column name is quoted
    return f'"{name}"'
