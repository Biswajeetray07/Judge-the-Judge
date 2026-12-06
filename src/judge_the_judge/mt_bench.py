"""
MT-Bench: the 80 questions and the released pairwise verdicts.

Sources (downloaded by scripts/inspect_mt_bench.py into data/raw/mt_bench/):
- question.jsonl   lm-sys/FastChat, fastchat/llm_judge/data/mt_bench
- human.jsonl      lmsys/mt_bench_human_judgments, split "human"
- gpt4_pair.jsonl  same dataset, split "gpt4_pair" (GPT-4 as judge)
The judgments dataset is licensed CC-BY-4.0: credit LMSYS in reports.

Rules applied when loading (documented in the report):
- Turn 1 only.
- Each pair is stored in one fixed order: model_a < model_b alphabetically.
  When a record has them the other way round, the models, answers and
  winner are flipped, so the same pair always looks the same.
- "tie (inconsistent)" (GPT-4 gave different verdicts in the two answer
  orders) counts as a tie: an inconsistent judge picked no winner.
- Empty answers are kept. Some models (e.g. llama-13b) sometimes
  produced nothing; that is a real, bad answer, and humans judged it.
  Dropping these pairs would remove the easiest cases from the sample.
"""

import hashlib
import json
import random
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from judge_the_judge.paths import PROJECT_ROOT
from judge_the_judge.schemas import Verdict

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "mt_bench"

# Committed record of which data version every result is based on:
# sources, licence and a fingerprint of each file in RAW_DIR.
MANIFEST_PATH = PROJECT_ROOT / "data" / "mt_bench_manifest.json"
DATA_FILES = ("question.jsonl", "human.jsonl", "gpt4_pair.jsonl")


def file_sha256(path: Path) -> str:
    """
    Fingerprint of a data file. Line endings are normalised first, so the
    same data gives the same fingerprint on Windows and Linux.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


WINNER_TO_VERDICT = {
    "model_a": Verdict.A,
    "model_b": Verdict.B,
    "tie": Verdict.TIE,
    "tie (inconsistent)": Verdict.TIE,
}


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    question_id: int
    category: str
    turns: list[str]
    # Reference answers, one per turn. Present for maths, reasoning and
    # coding (and a few others); the judge sees it for those categories.
    reference: list[str] | None = None


class Vote(BaseModel):
    """One verdict on one pair of turn-1 answers, by a human or GPT-4."""

    model_config = ConfigDict(frozen=True)

    question_id: int
    model_a: str  # always alphabetically before model_b
    model_b: str
    answer_a: str
    answer_b: str
    winner: Verdict
    judge: str  # e.g. "author_2", "expert_13", "gpt4_pair"

    @property
    def pair_key(self) -> tuple[int, str, str]:
        """The same for every vote on the same pair."""
        return (self.question_id, self.model_a, self.model_b)


def load_questions(
    path: str | Path = RAW_DIR / "question.jsonl",
) -> dict[int, Question]:
    questions = [Question.model_validate(row) for row in _read_jsonl(Path(path))]
    return {question.question_id: question for question in questions}


def load_votes(path: str | Path) -> list[Vote]:
    """Turn-1 votes from human.jsonl or gpt4_pair.jsonl."""

    votes = []
    for row in _read_jsonl(Path(path)):
        if row["turn"] != 1:
            continue

        model_a, model_b = row["model_a"], row["model_b"]
        answer_a = _turn_1_answer(row["conversation_a"])
        answer_b = _turn_1_answer(row["conversation_b"])
        winner = WINNER_TO_VERDICT[row["winner"]]  # unknown value: KeyError

        if model_a > model_b:
            model_a, model_b = model_b, model_a
            answer_a, answer_b = answer_b, answer_a
            winner = winner.swapped()

        votes.append(
            Vote(
                question_id=row["question_id"],
                model_a=model_a,
                model_b=model_b,
                answer_a=answer_a,
                answer_b=answer_b,
                winner=winner,
                judge=row["judge"],
            )
        )
    return votes


def split_questions(
    questions: dict[int, Question], dev_per_category: int = 2, seed: int = 0
) -> tuple[set[int], set[int]]:
    """
    Split question ids into (development, held_out), by question.

    The development set is for tuning judge prompts; final results come
    from the held-out set only. Splitting by question (not by pair)
    keeps every pair of a question on the same side. The same seed always
    gives the same split.
    """

    rng = random.Random(seed)
    by_category: dict[str, list[int]] = {}
    for question in questions.values():
        by_category.setdefault(question.category, []).append(question.question_id)

    dev: set[int] = set()
    for category in sorted(by_category):
        dev.update(rng.sample(sorted(by_category[category]), dev_per_category))

    return dev, set(questions) - dev


def _turn_1_answer(conversation: list[dict]) -> str:
    # [user question 1, assistant answer 1, user question 2, assistant answer 2]
    if conversation[0]["role"] != "user" or conversation[1]["role"] != "assistant":
        raise ValueError(f"Unexpected conversation layout: {conversation[:2]}")
    return conversation[1]["content"]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
