"""
Checks against the real downloaded MT-Bench files.

The files are gitignored, so these tests are skipped in CI and wherever
the data hasn't been downloaded (scripts/inspect_mt_bench.py).
"""

import json

import pytest

from judge_the_judge.agreement import (
    agreement,
    human_vs_human,
    judge_vs_humans,
    without_ties,
)
from judge_the_judge.judge import REFERENCE_CATEGORIES
from judge_the_judge.mt_bench import (
    DATA_FILES,
    MANIFEST_PATH,
    RAW_DIR,
    file_sha256,
    load_questions,
    load_votes,
    split_questions,
)

pytestmark = pytest.mark.skipif(
    not (RAW_DIR / "gpt4_pair.jsonl").exists(),
    reason="MT-Bench data not downloaded",
)


def test_files_match_the_recorded_data_version():
    # If this fails, a data file changed since the manifest was written:
    # results would no longer be based on the recorded data version.
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for name in DATA_FILES:
        assert file_sha256(RAW_DIR / name) == manifest["sha256"][name], name


@pytest.fixture(scope="module")
def questions():
    return load_questions()


@pytest.fixture(scope="module")
def human():
    return load_votes(RAW_DIR / "human.jsonl")


@pytest.fixture(scope="module")
def gpt4():
    return load_votes(RAW_DIR / "gpt4_pair.jsonl")


def test_80_questions_in_8_categories_of_10(questions):
    categories = [q.category for q in questions.values()]

    assert len(questions) == 80
    assert all(categories.count(c) == 10 for c in set(categories))
    assert len(set(categories)) == 8


def test_turn_1_vote_counts_match_the_inspection(human, gpt4):
    assert len(human) == 1689
    assert len(gpt4) == 1200


def test_gpt4_judged_every_pair_exactly_once(gpt4):
    # 80 questions x 15 model pairs
    assert len({vote.pair_key for vote in gpt4}) == 1200


def test_every_human_pair_was_also_judged_by_gpt4(human, gpt4):
    assert {v.pair_key for v in human} <= {v.pair_key for v in gpt4}


def test_every_vote_is_in_fixed_order_with_a_known_question(questions, human, gpt4):
    for vote in human + gpt4:
        assert vote.question_id in questions
        assert vote.model_a < vote.model_b


def test_empty_answers_are_rare(human, gpt4):
    # Empty answers are real model outputs (e.g. llama-13b on question 127)
    # and are kept. This checks they stay an edge case, not a data problem.
    for votes in (human, gpt4):
        empty = [v for v in votes if not v.answer_a.strip() or not v.answer_b.strip()]
        assert len(empty) / len(votes) < 0.05


def test_known_reference_category_questions_without_a_reference(questions):
    # These use the general prompt. If this list changes, the data changed.
    missing = sorted(
        q.question_id
        for q in questions.values()
        if q.category in REFERENCE_CATEGORIES and not q.reference
    )

    assert missing == [123]


def test_split_is_16_development_and_64_held_out(questions):
    dev, held_out = split_questions(questions)

    assert (len(dev), len(held_out)) == (16, 64)


def test_agreement_code_reproduces_the_mt_bench_paper(human, gpt4):
    # The MT-Bench paper (Zheng et al., 2023), turn 1: GPT-4 vs humans
    # 66% with ties / 85% without, humans vs humans 64% / 82%. Matching
    # them checks our agreement code on real data before trusting it with
    # our own judges.
    gpt4_verdicts = {vote.pair_key: vote.winner for vote in gpt4}
    judge_rows = judge_vs_humans(gpt4_verdicts, human)
    human_rows = human_vs_human(human)

    assert agreement(judge_rows) == pytest.approx(0.666, abs=0.001)
    assert agreement(without_ties(judge_rows)) == pytest.approx(0.859, abs=0.001)
    assert agreement(human_rows) == pytest.approx(0.641, abs=0.001)
    assert agreement(without_ties(human_rows)) == pytest.approx(0.820, abs=0.001)
