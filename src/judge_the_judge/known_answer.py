"""
Known-answer examples (Phase 7): can a judge spot an objectively wrong answer?

data/known_answer.jsonl holds hand-written examples, kept apart from
MT-Bench. Each has a question, a correct answer and a copy of that answer
with ONE planted error (wrong maths, a false fact, buggy code, broken
reasoning or an ignored instruction), plus an explanation of the error.
The two answers are written to the same style and length, so length or
tone gives nothing away.

The judge sees them with the usual pairwise prompt and NO reference
answer: it has to find the error itself. Pairs are stored like any other:
model_a is "correct", model_b is "wrong", so verdict A means the judge
picked the correct answer.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from judge_the_judge.experiment import Pair
from judge_the_judge.mt_bench import Question
from judge_the_judge.paths import PROJECT_ROOT
from judge_the_judge.schemas import Verdict
from judge_the_judge.verbosity import Outcome

EXAMPLES_PATH = PROJECT_ROOT / "data" / "known_answer.jsonl"
CATEGORIES = ("math", "factual", "coding", "reasoning", "instruction")


class Example(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: int  # 1001 and up: never clashes with MT-Bench question ids (81-160)
    category: Literal["math", "factual", "coding", "reasoning", "instruction"]
    question: str
    correct: str
    wrong: str
    error: str  # what was planted in the wrong answer


def load_examples(path: str | Path = EXAMPLES_PATH) -> list[Example]:
    with Path(path).open(encoding="utf-8") as file:
        examples = [
            Example.model_validate(json.loads(line)) for line in file if line.strip()
        ]

    ids = [example.id for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate example ids in {path}")
    for example in examples:
        if example.correct == example.wrong:
            raise ValueError(f"Example {example.id}: both answers are the same")
    return examples


def as_question(example: Example) -> Question:
    # A category the judge prompt has no reference answer for: none is shown
    return Question(
        question_id=example.id, category="known-answer", turns=[example.question]
    )


def as_pair(example: Example) -> Pair:
    return Pair(example.id, "correct", "wrong", example.correct, example.wrong)


def accuracy(rows: list[Outcome]) -> float:
    """Share of examples where the judge picked the correct answer."""
    return sum(row.verdict is Verdict.A for row in rows) / len(rows)
