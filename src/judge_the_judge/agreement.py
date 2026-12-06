"""
How often two sources of verdicts agree: a judge vs humans, or humans
vs other humans.

Method (same idea as the MT-Bench paper):
- A judge gives one verdict per pair; it is compared with EVERY human
  vote on that pair, so a pair with 3 human votes gives 3 rows.
- With ties: all rows, labels A / B / TIE.
- Without ties: only rows where neither side said TIE.
- Confidence intervals resample QUESTIONS, not rows: rows from the same
  question are related, and treating them as independent would make the
  intervals too narrow.
- Our judges see every pair in both orders (AB and BA). The two verdicts
  become one: the same verdict in both orders is kept, different ones
  count as TIE. That is how MT-Bench combined GPT-4's two verdicts
  ("tie (inconsistent)"), so our judges and GPT-4 are scored alike.
"""

import random
from collections import defaultdict
from collections.abc import Callable, Iterable
from itertools import combinations
from typing import NamedTuple

from judge_the_judge.experiment import Judgment
from judge_the_judge.mt_bench import Vote
from judge_the_judge.schemas import Verdict

PairKey = tuple[int, str, str]


def both_orders(
    judgments: Iterable[Judgment],
) -> dict[PairKey, tuple[Verdict, Verdict]]:
    """
    (AB verdict, BA verdict) per pair, for ONE judge's judgments.

    Only sample 0 is used (repeats belong to the position-bias experiment).
    Pairs where either order failed or was unreadable are left out.
    """

    by_pair: dict[PairKey, dict[str, Verdict]] = defaultdict(dict)
    for judgment in judgments:
        if judgment.sample == 0 and judgment.verdict is not None:
            by_pair[judgment.pair_key][judgment.order] = judgment.verdict

    return {
        key: (orders["AB"], orders["BA"])
        for key, orders in by_pair.items()
        if "AB" in orders and "BA" in orders
    }


def combine_orders(
    verdicts: dict[PairKey, tuple[Verdict, Verdict]],
) -> dict[PairKey, Verdict]:
    """One verdict per pair: kept if both orders agree, TIE if not."""

    return {key: ab if ab == ba else Verdict.TIE for key, (ab, ba) in verdicts.items()}


class Labels(NamedTuple):
    """Two verdicts on the same pair of answers, from two sources."""

    question_id: int
    x: Verdict
    y: Verdict


def judge_vs_humans(judge: dict[PairKey, Verdict], humans: list[Vote]) -> list[Labels]:
    """One row per human vote on a pair the judge gave a verdict for."""

    return [
        Labels(vote.question_id, vote.winner, judge[vote.pair_key])
        for vote in humans
        if vote.pair_key in judge
    ]


def human_vs_human(humans: list[Vote]) -> list[Labels]:
    """One row per two votes on the same pair by different people."""

    by_pair: dict[PairKey, list[Vote]] = defaultdict(list)
    for vote in humans:
        by_pair[vote.pair_key].append(vote)

    return [
        Labels(first.question_id, first.winner, second.winner)
        for votes in by_pair.values()
        for first, second in combinations(votes, 2)
        if first.judge != second.judge
    ]


def without_ties(rows: list[Labels]) -> list[Labels]:
    return [row for row in rows if Verdict.TIE not in (row.x, row.y)]


def agreement(rows: list[Labels]) -> float:
    """Share of rows where both sides gave the same verdict."""
    return sum(row.x == row.y for row in rows) / len(rows)


def cohens_kappa(rows: list[Labels]) -> float:
    """
    Agreement corrected for chance: 1 = perfect, 0 = no better than two
    sources guessing with their own label frequencies.
    """

    n = len(rows)
    observed = agreement(rows)
    expected = sum(
        (sum(row.x == label for row in rows) / n)
        * (sum(row.y == label for row in rows) / n)
        for label in Verdict
    )
    if expected == 1:  # both sides always gave the same single label
        return float("nan")
    return (observed - expected) / (1 - expected)


def bootstrap_ci(
    rows: list,
    statistic: Callable[[list], float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """
    95% interval for ``statistic``, resampling whole questions.

    ``rows`` can be any objects with a ``question_id`` (Labels here,
    verbosity.Outcome elsewhere).
    """

    by_question: dict[int, list] = defaultdict(list)
    for row in rows:
        by_question[row.question_id].append(row)
    question_ids = sorted(by_question)

    rng = random.Random(seed)
    values = sorted(
        statistic(
            [
                row
                for question_id in rng.choices(question_ids, k=len(question_ids))
                for row in by_question[question_id]
            ]
        )
        for _ in range(n_resamples)
    )
    return values[int(0.025 * n_resamples)], values[int(0.975 * n_resamples) - 1]


def summarize(rows: list[Labels]) -> dict[str, dict]:
    """Agreement and kappa, with 95% intervals, with and without ties."""

    summary = {}
    for name, subset in (("with_ties", rows), ("without_ties", without_ties(rows))):
        if not subset:  # nothing to measure (e.g. a very small sample)
            summary[name] = {"rows": 0, "questions": 0}
            continue
        summary[name] = {
            "rows": len(subset),
            "questions": len({row.question_id for row in subset}),
            "agreement": agreement(subset),
            "agreement_ci": bootstrap_ci(subset, agreement),
            "kappa": cohens_kappa(subset),
            "kappa_ci": bootstrap_ci(subset, cohens_kappa),
        }
    return summary
