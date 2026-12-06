"""
Human labels on the candidates' answer pairs (Phase 6).

A person reads a question and two answers, without the model names, in a
random left/right order, and picks the better one or a tie. These labels
check whether a judge favouring its own model's answers is right to.

Labels are stored in terms of the ORIGINAL pair (model_a, model_b), like
every judge verdict, whatever order they were shown in.
"""

import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

from judge_the_judge.experiment import RESULTS_PATH
from judge_the_judge.schemas import Verdict


@dataclass(frozen=True)
class HumanLabel:
    question_id: int
    model_a: str
    model_b: str
    annotator: str
    winner: Verdict
    shown_swapped: bool  # model_b's answer was shown first
    note: str  # optional explanation, "" if none

    @property
    def pair_key(self) -> tuple[int, str, str]:
        return (self.question_id, self.model_a, self.model_b)


def choice_to_verdict(choice: str, shown_swapped: bool) -> Verdict:
    """
    "1", "2" or "t" (the answer shown first / second / tie) as a verdict
    on the original pair.
    """

    verdict = {"1": Verdict.A, "2": Verdict.B, "t": Verdict.TIE}[choice]
    return verdict.swapped() if shown_swapped else verdict


class HumanLabelStore:
    """The "human_labels" table; one row per pair and annotator."""

    COLUMNS = tuple(field.name for field in fields(HumanLabel))

    def __init__(self, path: str | Path = RESULTS_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._execute(
            f"CREATE TABLE IF NOT EXISTS human_labels ({', '.join(self.COLUMNS)}, "
            "labelled_at, PRIMARY KEY (question_id, model_a, model_b, annotator))"
        )

    def save(self, label: HumanLabel) -> None:
        row = asdict(label) | {
            "winner": label.winner.value,
            "labelled_at": datetime.now(UTC).isoformat(),
        }
        self._execute(
            f"INSERT OR REPLACE INTO human_labels ({', '.join(row)}) "
            f"VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()),
        )

    def load(self) -> list[HumanLabel]:
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(self.COLUMNS)} FROM human_labels"
            ).fetchall()

        labels = []
        for row in rows:
            values = dict(zip(self.COLUMNS, row, strict=True))
            values["winner"] = Verdict(values["winner"])
            values["shown_swapped"] = bool(values["shown_swapped"])
            labels.append(HumanLabel(**values))
        return labels

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(sql, params)
