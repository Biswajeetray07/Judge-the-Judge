"""
Candidate answers for the self-preference experiment (Phase 6).

Each candidate model answers the turn-1 question of a set of MT-Bench
questions, sent as a plain user message (no system prompt). Every answer
is saved with the alias that wrote it and the model that really answered,
so each later verdict can be traced back to its author.
"""

import random
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from switchboard import Message

from judge_the_judge.experiment import RESULTS_PATH, call_patiently
from judge_the_judge.gateway import Gateway
from judge_the_judge.mt_bench import Question


@dataclass(frozen=True)
class Answer:
    """One candidate's answer to one question."""

    candidate: str  # the alias, e.g. "cand-qwen-27b"
    question_id: int
    text: str | None  # None: the call failed (see error)
    model_used: str | None  # as reported by the provider
    error: str | None
    cache_key: str | None


def select_questions(
    question_ids: set[int],
    questions: dict[int, Question],
    per_category: int,
    seed: int = 0,
) -> list[int]:
    """
    ``per_category`` questions from each category, so every kind of task
    (writing, maths, coding, ...) is represented equally. Same seed, same
    questions.
    """

    rng = random.Random(seed)
    by_category: dict[str, list[int]] = {}
    for question_id in sorted(question_ids):
        by_category.setdefault(questions[question_id].category, []).append(question_id)

    chosen = []
    for category in sorted(by_category):
        ids = by_category[category]
        chosen += rng.sample(ids, min(per_category, len(ids)))
    return sorted(chosen)


def generate_answers(
    gateway: Gateway,
    store: "AnswerStore",
    candidates: list[str],
    question_ids: list[int],
    questions: dict[int, Question],
    *,
    max_consecutive_errors: int = 3,
    max_rate_limit_waits: int = 10,
    on_answer: Callable[[Answer], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """
    Every candidate answers every question; each answer is saved.

    Candidates take turns question by question (rate limits are per
    model). Same rules as run_judgments: short rate limits are waited out;
    after ``max_consecutive_errors`` failures in a row the run stops and
    returns False. Running again is safe: finished calls come from the
    cache at no cost.
    """

    consecutive_errors = 0
    for question_id in question_ids:
        messages = [Message(role="user", content=questions[question_id].turns[0])]
        for candidate in candidates:
            result, error = call_patiently(
                partial(gateway.call, candidate, messages),
                candidate,
                max_rate_limit_waits=max_rate_limit_waits,
                sleep=sleep,
            )
            consecutive_errors = consecutive_errors + 1 if error else 0

            answer = Answer(
                candidate=candidate,
                question_id=question_id,
                text=result.text if result else None,
                model_used=result.model_used if result else None,
                error=error,
                cache_key=result.cache_key if result else None,
            )
            store.save(answer)
            if on_answer is not None:
                on_answer(answer)

            if consecutive_errors >= max_consecutive_errors:
                return False
    return True


class AnswerStore:
    """
    The "answers" table, next to the judgments in the results database.
    One row per candidate and question; saving again replaces the row.
    """

    COLUMNS = tuple(field.name for field in fields(Answer))

    def __init__(self, path: str | Path = RESULTS_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._execute(
            f"CREATE TABLE IF NOT EXISTS answers ({', '.join(self.COLUMNS)}, "
            "recorded_at, PRIMARY KEY (candidate, question_id))"
        )

    def save(self, answer: Answer) -> None:
        row = asdict(answer) | {"recorded_at": datetime.now(UTC).isoformat()}
        self._execute(
            f"INSERT OR REPLACE INTO answers ({', '.join(row)}) "
            f"VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()),
        )

    def load(self) -> list[Answer]:
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(self.COLUMNS)} FROM answers"
            ).fetchall()
        return [Answer(*row) for row in rows]

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(sql, params)
