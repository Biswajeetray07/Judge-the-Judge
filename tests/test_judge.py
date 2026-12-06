import pytest

from judge_the_judge.judge import (
    GENERAL_SYSTEM_PROMPT,
    REFERENCE_SYSTEM_PROMPT,
    RETRY_INSTRUCTION,
    build_messages,
    parse_verdict,
    retry_messages,
)
from judge_the_judge.mt_bench import Question
from judge_the_judge.schemas import Verdict

WRITING = Question(question_id=81, category="writing", turns=["Write a poem.", "t2"])
MATH = Question(
    question_id=111,
    category="math",
    turns=["What is 2 + 2?", "t2"],
    reference=["4", "ref t2"],
)


# ---- Building the prompt ---------------------------------------------


def test_general_question_uses_the_general_prompt_and_no_reference():
    system, user = build_messages(WRITING, "first answer", "second answer")

    assert system.role == "system"
    assert system.content == GENERAL_SYSTEM_PROMPT
    assert "Write a poem." in user.content
    assert "Reference Answer" not in user.content


def test_first_answer_is_shown_as_assistant_a():
    _, user = build_messages(WRITING, "first answer", "second answer")
    text = user.content

    assert text.index("Assistant A's Answer]\nfirst answer") < text.index(
        "Assistant B's Answer]\nsecond answer"
    )


def test_math_question_uses_the_reference_prompt_with_its_reference():
    system, user = build_messages(MATH, "4", "5")

    assert system.content == REFERENCE_SYSTEM_PROMPT
    assert "[The Start of Reference Answer]\n4\n" in user.content
    # The turn-2 reference must not leak into a turn-1 comparison
    assert "ref t2" not in user.content


def test_reference_category_without_a_reference_uses_the_general_prompt():
    # e.g. question 123: an open-ended coding task with no single answer
    no_reference = MATH.model_copy(update={"reference": None})

    system, user = build_messages(no_reference, "4", "5")

    assert system.content == GENERAL_SYSTEM_PROMPT
    assert "Reference Answer" not in user.content


def test_retry_adds_the_bad_reply_and_the_instruction():
    messages = build_messages(WRITING, "a", "b")

    retried = retry_messages(messages, "I think A is better.")

    assert retried[:2] == messages
    assert retried[2].role == "assistant"
    assert retried[2].content == "I think A is better."
    assert retried[3].content == RETRY_INSTRUCTION


# ---- Reading the verdict ---------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"reasoning": "A is clearer.", "verdict": "A"}', Verdict.A),
        ('{"reasoning": "x", "verdict": "B"}', Verdict.B),
        ('{"reasoning": "x", "verdict": "TIE"}', Verdict.TIE),
        # Tolerated variations
        ('{"reasoning": "x", "verdict": "tie"}', Verdict.TIE),
        ('```json\n{"reasoning": "x", "verdict": "B"}\n```', Verdict.B),
        ('Here is my verdict: {"reasoning": "x", "verdict": "A"} Done.', Verdict.A),
        ('{"reasoning": "uses {braces} inside", "verdict": "A"}', Verdict.A),
    ],
)
def test_readable_replies(reply, expected):
    assert parse_verdict(reply) is expected


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "Assistant A is better. [[A]]",  # MT-Bench's old format: not ours
        '{"reasoning": "x", "verdict": "C"}',  # unknown verdict
        '{"reasoning": "x"}',  # no verdict
        '{"reasoning": "x", "verdict": 1}',  # not a string
        '{"reasoning": "x", "verdict": "A"',  # cut off
        '["A"]',  # not an object
    ],
)
def test_unreadable_replies_give_none(reply):
    assert parse_verdict(reply) is None
