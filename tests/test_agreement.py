import math

import pytest

from judge_the_judge.agreement import (
    Labels,
    agreement,
    bootstrap_ci,
    both_orders,
    cohens_kappa,
    combine_orders,
    human_vs_human,
    judge_vs_humans,
    summarize,
    without_ties,
)
from judge_the_judge.experiment import Judgment
from judge_the_judge.mt_bench import Vote
from judge_the_judge.schemas import Verdict

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE


def rows(*pairs, question_id=1) -> list[Labels]:
    return [Labels(question_id, x, y) for x, y in pairs]


def vote(question_id=1, judge="h1", winner=A, models=("m1", "m2")) -> Vote:
    return Vote(
        question_id=question_id,
        model_a=models[0],
        model_b=models[1],
        answer_a="a",
        answer_b="b",
        winner=winner,
        judge=judge,
    )


# ---- Agreement and kappa ---------------------------------------------


def test_agreement_is_the_share_of_matching_verdicts():
    assert agreement(rows((A, A), (B, B), (A, B), (TIE, B))) == 0.5


def test_kappa_matches_a_hand_calculation():
    # observed 0.7; x says A half the time, y says A 60% of the time
    # expected = 0.5 * 0.6 + 0.5 * 0.4 = 0.5 -> kappa = (0.7-0.5)/(1-0.5)
    data = rows(*[(A, A)] * 20, *[(A, B)] * 5, *[(B, A)] * 10, *[(B, B)] * 15)

    assert cohens_kappa(data) == pytest.approx(0.4)


def test_kappa_is_1_for_perfect_agreement():
    assert cohens_kappa(rows((A, A), (B, B), (TIE, TIE))) == pytest.approx(1.0)


def test_kappa_is_undefined_when_both_sides_use_one_label():
    assert math.isnan(cohens_kappa(rows((A, A), (A, A))))


def test_without_ties_drops_rows_where_either_side_said_tie():
    data = rows((A, A), (TIE, A), (B, TIE), (TIE, TIE), (A, B))

    assert without_ties(data) == rows((A, A), (A, B))


# ---- Building rows ---------------------------------------------------


def test_judge_verdict_is_compared_with_every_human_vote_on_the_pair():
    humans = [vote(judge="h1", winner=A), vote(judge="h2", winner=B)]
    judge = {(1, "m1", "m2"): A}

    assert judge_vs_humans(judge, humans) == rows((A, A), (B, A))


def test_pairs_the_judge_did_not_see_are_skipped():
    humans = [vote(models=("m1", "m3"))]

    assert judge_vs_humans({(1, "m1", "m2"): A}, humans) == []


def test_human_vs_human_pairs_up_votes_by_different_people():
    humans = [
        vote(judge="h1", winner=A),
        vote(judge="h2", winner=B),
        vote(judge="h3", winner=A),
    ]

    # 3 people -> 3 pairings
    assert sorted(human_vs_human(humans)) == sorted(rows((A, B), (A, A), (B, A)))


def test_two_votes_by_the_same_person_are_not_compared():
    humans = [vote(judge="h1", winner=A), vote(judge="h1", winner=B)]

    assert human_vs_human(humans) == []


# ---- Combining the two answer orders ---------------------------------


def judgment(order, verdict, *, question_id=1, sample=0, error=None) -> Judgment:
    return Judgment(
        experiment="e",
        judge="j",
        question_id=question_id,
        model_a="m1",
        model_b="m2",
        order=order,
        sample=sample,
        verdict=verdict,
        retried=False,
        error=error,
        prompt_version="v",
        cache_key=None,
    )


def test_both_orders_pairs_up_ab_and_ba():
    judgments = [judgment("AB", A), judgment("BA", B)]

    assert both_orders(judgments) == {(1, "m1", "m2"): (A, B)}


def test_pairs_missing_an_order_are_left_out():
    judgments = [
        judgment("AB", A, question_id=1),  # BA never ran
        judgment("AB", A, question_id=2),
        judgment("BA", None, question_id=2, error="429"),  # BA failed
    ]

    assert both_orders(judgments) == {}


def test_repeats_are_ignored():
    judgments = [judgment("AB", A), judgment("BA", A), judgment("AB", B, sample=1)]

    assert both_orders(judgments) == {(1, "m1", "m2"): (A, A)}


def test_same_verdict_in_both_orders_is_kept_and_a_flip_becomes_tie():
    verdicts = {(1, "x", "y"): (A, A), (2, "x", "y"): (A, B), (3, "x", "y"): (TIE, TIE)}

    assert combine_orders(verdicts) == {
        (1, "x", "y"): A,
        (2, "x", "y"): TIE,
        (3, "x", "y"): TIE,
    }


# ---- Confidence intervals --------------------------------------------


def mixed_rows() -> list[Labels]:
    # 20 questions, agreement varies from question to question
    data = []
    for q in range(20):
        data += rows((A, A), (B, B), question_id=q)
        data += rows((A, B) if q % 3 == 0 else (TIE, TIE), question_id=q)
    return data


def test_interval_contains_the_estimate():
    data = mixed_rows()

    low, high = bootstrap_ci(data, agreement)

    assert low <= agreement(data) <= high
    assert low < high


def test_interval_is_the_same_every_time():
    data = mixed_rows()

    assert bootstrap_ci(data, agreement) == bootstrap_ci(data, agreement)


def test_perfect_agreement_has_no_uncertainty():
    data = [Labels(q, A, A) for q in range(10)]

    assert bootstrap_ci(data, agreement) == (1.0, 1.0)


def test_summarize_reports_both_tie_settings():
    summary = summarize(mixed_rows())

    assert summary["with_ties"]["rows"] == 60
    assert summary["without_ties"]["rows"] == 47  # 13 tie rows dropped
    assert summary["with_ties"]["questions"] == 20


def test_summarize_handles_nothing_to_compare():
    summary = summarize(rows((TIE, A)))  # no rows left once ties are dropped

    assert summary["without_ties"] == {"rows": 0, "questions": 0}
