"""
Position bias: does a judge's verdict depend on which answer is shown first?

A verdict can change after a swap for two reasons: the position, or
ordinary randomness. So two rates are measured on the same pairs:

- swap change rate: the AB and BA verdicts (both in terms of the ORIGINAL
  answers) differ;
- repeat change rate: the SAME order asked twice (sample 0 and sample 1)
  gives different verdicts. This is the baseline for randomness.

Only a swap rate clearly above the repeat rate points to position bias.

Direction: a pair judged A in AB and B in BA means the judge picked
whichever answer was shown FIRST both times; (B, A) means it picked the
SECOND both times. With no position bias both are equally likely, which a
two-sided binomial test checks.
"""

from collections import defaultdict
from collections.abc import Iterable
from math import comb

from judge_the_judge.agreement import Labels, PairKey, agreement
from judge_the_judge.experiment import Judgment
from judge_the_judge.schemas import Verdict


def swap_labels(both: dict[PairKey, tuple[Verdict, Verdict]]) -> list[Labels]:
    """One row per pair: (AB verdict, BA verdict). See agreement.both_orders."""

    return [Labels(key[0], ab, ba) for key, (ab, ba) in sorted(both.items())]


def repeats(
    judgments: Iterable[Judgment],
) -> dict[tuple[PairKey, str], tuple[Verdict, Verdict]]:
    """
    (sample 0 verdict, sample 1 verdict) per (pair, order), for ONE judge.

    Left out when either call failed or was unreadable.
    """

    by_call: dict[tuple[PairKey, str], dict[int, Verdict]] = defaultdict(dict)
    for judgment in judgments:
        if judgment.verdict is not None:
            by_call[(judgment.pair_key, judgment.order)][judgment.sample] = (
                judgment.verdict
            )

    return {
        key: (samples[0], samples[1])
        for key, samples in by_call.items()
        if 0 in samples and 1 in samples
    }


def repeat_labels(
    reps: dict[tuple[PairKey, str], tuple[Verdict, Verdict]],
) -> list[Labels]:
    """One row per repeated call: (first answer, repeat)."""

    return [Labels(key[0][0], v0, v1) for key, (v0, v1) in sorted(reps.items())]


def change_rate(rows: list[Labels]) -> float:
    """Share of rows where the two verdicts differ."""
    return 1 - agreement(rows)


def slot_picks(both: dict[PairKey, tuple[Verdict, Verdict]]) -> tuple[int, int]:
    """
    (pairs where the FIRST shown answer won in both orders,
     pairs where the SECOND shown answer won in both orders).
    """

    first = sum((ab, ba) == (Verdict.A, Verdict.B) for ab, ba in both.values())
    second = sum((ab, ba) == (Verdict.B, Verdict.A) for ab, ba in both.values())
    return first, second


def binomial_p(k: int, n: int) -> float:
    """
    Two-sided exact binomial test against 50/50: the chance of a split at
    least as uneven as k out of n if there were no preference.
    """

    if n == 0:
        return 1.0
    probabilities = [comb(n, i) / 2**n for i in range(n + 1)]
    observed = probabilities[k]
    # The small tolerance keeps outcomes exactly as likely as k
    return min(1.0, sum(p for p in probabilities if p <= observed * (1 + 1e-9)))
