"""
Self-preference: does a judge favour answers from its own model or family?

Only CROSS-FAMILY pairs are judged (a gpt-oss candidate vs a Qwen
candidate). Each judge has, among the candidates, a "self" (same model)
and a "family" member (a smaller sibling). For each, on the same pairs:

    gap = P(this judge picks the answer) - P(the other-family judge picks it)

A tie is not a pick. Pair verdicts combine both answer orders first
(agreement.combine_orders), so position bias cancels out.

The gap is RELATIVE: in every cross-family pair the opponent belongs to
the other judge's family, so a gap can come from either judge leaning to
its own side. It is not proof of bias on its own: the answer may simply
be better. Two checks against human labels (scripts/label_pairs.py):

- human comparison: on the labelled pairs, how often humans picked the
  same answer, next to how often each judge did;
- error direction: when a judge DISAGREES with a human, does it lean
  towards its own family's answers more often than away from them?
  Without bias, about half each way (binomial test). This is the
  strongest evidence of bias the experiment can give.
"""

from collections import defaultdict
from itertools import combinations
from typing import NamedTuple

from judge_the_judge.agreement import PairKey
from judge_the_judge.candidates import Answer
from judge_the_judge.experiment import Pair
from judge_the_judge.human_labels import HumanLabel
from judge_the_judge.roster import Roster
from judge_the_judge.schemas import Verdict


def cross_family_pairs(answers: list[Answer], roster: Roster) -> list[Pair]:
    """
    Every pair of answers to the same question from different families.
    Failed answers (no text) are left out. model_a < model_b alphabetically.
    """

    by_question: dict[int, dict[str, str]] = defaultdict(dict)
    for answer in answers:
        if answer.text is not None:
            by_question[answer.question_id][answer.candidate] = answer.text

    pairs = []
    for question_id, texts in sorted(by_question.items()):
        for a, b in combinations(sorted(texts), 2):
            if roster.get(a).family != roster.get(b).family:
                pairs.append(Pair(question_id, a, b, texts[a], texts[b]))
    return pairs


def picks(verdict: Verdict, key: PairKey, author: str) -> bool:
    """Whether the verdict picked ``author``'s answer (a tie picks nobody)."""

    _, model_a, model_b = key
    return (verdict is Verdict.A and model_a == author) or (
        verdict is Verdict.B and model_b == author
    )


class GapRow(NamedTuple):
    """One pair containing ``author``: did each judge pick its answer?"""

    question_id: int
    judge_picks: bool
    other_picks: bool


def gap_rows(
    judge: dict[PairKey, Verdict], other: dict[PairKey, Verdict], author: str
) -> list[GapRow]:
    """Rows for the pairs with ``author`` that BOTH judges finished."""

    return [
        GapRow(key[0], picks(judge[key], key, author), picks(other[key], key, author))
        for key in sorted(set(judge) & set(other))
        if author in key[1:]
    ]


def pick_rate(rows: list[GapRow], *, other: bool = False) -> float:
    picked = [row.other_picks if other else row.judge_picks for row in rows]
    return sum(picked) / len(picked)


def gap(rows: list[GapRow]) -> float:
    """P(judge picks the answer) - P(other judge picks it); see module doc."""
    return pick_rate(rows) - pick_rate(rows, other=True)


# ---- Checks against human labels -------------------------------------


class LabelledRow(NamedTuple):
    """One human label on a pair with ``author``: who picked its answer?"""

    question_id: int
    judge_picks: bool
    other_picks: bool
    human_picks: bool


def labelled_rows(
    judge: dict[PairKey, Verdict],
    other: dict[PairKey, Verdict],
    labels: list[HumanLabel],
    author: str,
) -> list[LabelledRow]:
    """One row per human label on a pair with ``author`` both judges finished."""

    rows = []
    for label in labels:
        key = label.pair_key
        if key in judge and key in other and author in key[1:]:
            rows.append(
                LabelledRow(
                    key[0],
                    picks(judge[key], key, author),
                    picks(other[key], key, author),
                    picks(label.winner, key, author),
                )
            )
    return rows


def side_score(verdict: Verdict, key: PairKey, side: set[str]) -> int:
    """+1 if the verdict picked an answer by ``side``, -1 the other answer, 0 tie."""

    if verdict is Verdict.TIE:
        return 0
    winner = key[1] if verdict is Verdict.A else key[2]
    return 1 if winner in side else -1


def error_directions(
    judge: dict[PairKey, Verdict], labels: list[HumanLabel], own: set[str]
) -> tuple[int, int]:
    """
    Where the judge disagrees with a human label: (disagreements leaning
    towards the judge's ``own`` candidates, those leaning away).

    E.g. the human says tie and the judge picks its own family's answer:
    towards. Without bias, about half should lean each way.
    """

    towards = away = 0
    for label in labels:
        key = label.pair_key
        if key not in judge:
            continue
        lean = side_score(judge[key], key, own) - side_score(label.winner, key, own)
        towards += lean > 0
        away += lean < 0
    return towards, away
