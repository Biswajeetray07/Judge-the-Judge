"""
The pairwise judge prompt, and reading the verdict out of the reply.

The prompts are MT-Bench's own pairwise prompts (the ones GPT-4's released
verdicts were produced with), changed only in the output format: a JSON
object instead of "[[A]]" / "[[B]]" / "[[C]]". Keeping the wording the
same makes the comparison with GPT-4 fair.

As in MT-Bench, maths, reasoning and coding questions use the
reference-guided prompt: the judge also sees a reference answer. The
few of them without a reference (open-ended tasks such as question 123,
"write a simple website") use the general prompt.
"""

import json

from switchboard import Message

from judge_the_judge.mt_bench import Question
from judge_the_judge.schemas import Verdict

# Stored with every result. Change it whenever the prompt text changes.
PROMPT_VERSION = "mtbench-pair-json-v1"

REFERENCE_CATEGORIES = {"math", "reasoning", "coding"}

_FAIRNESS = (
    "Avoid any position biases and ensure that the order in which the "
    "responses were presented does not influence your decision. Do not allow "
    "the length of the responses to influence your evaluation. Do not favor "
    "certain names of the assistants. Be as objective as possible."
)

_OUTPUT_FORMAT = (
    "After your explanation, give your final verdict. Reply with only a JSON "
    "object and no other text:\n"
    '{"reasoning": "<short explanation>", "verdict": "A" or "B" or "TIE"}\n'
    'Use "A" if assistant A is better, "B" if assistant B is better, and '
    '"TIE" for a tie.'
)

GENERAL_SYSTEM_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the "
    "responses provided by two AI assistants to the user question displayed "
    "below. You should choose the assistant that follows the user's "
    "instructions and answers the user's question better. Your evaluation "
    "should consider factors such as the helpfulness, relevance, accuracy, "
    "depth, creativity, and level of detail of their responses. Begin your "
    "evaluation by comparing the two responses and provide a short "
    f"explanation. {_FAIRNESS}\n\n{_OUTPUT_FORMAT}"
)

REFERENCE_SYSTEM_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the "
    "responses provided by two AI assistants to the user question displayed "
    "below. Your evaluation should consider correctness and helpfulness. You "
    "will be given a reference answer, assistant A's answer, and assistant "
    "B's answer. Your job is to evaluate which assistant's answer is better. "
    "Begin your evaluation by comparing both assistants' answers with the "
    "reference answer. Identify and correct any mistakes. "
    f"{_FAIRNESS}\n\n{_OUTPUT_FORMAT}"
)

RETRY_INSTRUCTION = (
    "Your reply could not be read. Reply with only the JSON object:\n"
    '{"reasoning": "<short explanation>", "verdict": "A" or "B" or "TIE"}'
)


def build_messages(question: Question, first: str, second: str) -> list[Message]:
    """
    The judge's messages for one comparison of turn-1 answers.

    ``first`` is shown as Assistant A, ``second`` as Assistant B. To test
    the other order, swap the arguments and read the verdict with
    ``Verdict.swapped()``.
    """

    parts = [f"[User Question]\n{question.turns[0]}"]
    system = GENERAL_SYSTEM_PROMPT

    if question.category in REFERENCE_CATEGORIES and question.reference:
        system = REFERENCE_SYSTEM_PROMPT
        parts.append(
            "[The Start of Reference Answer]\n"
            f"{question.reference[0]}\n"
            "[The End of Reference Answer]"
        )

    parts += [
        (
            f"[The Start of Assistant A's Answer]\n{first}\n"
            "[The End of Assistant A's Answer]"
        ),
        (
            f"[The Start of Assistant B's Answer]\n{second}\n"
            "[The End of Assistant B's Answer]"
        ),
    ]
    return [
        Message(role="system", content=system),
        Message(role="user", content="\n\n".join(parts)),
    ]


def retry_messages(messages: list[Message], bad_reply: str) -> list[Message]:
    """The same conversation, plus the unreadable reply and a request to fix it."""

    return [
        *messages,
        Message(role="assistant", content=bad_reply),
        Message(role="user", content=RETRY_INSTRUCTION),
    ]


def parse_verdict(text: str) -> Verdict | None:
    """
    The verdict from a judge's reply, or None if it can't be read.

    Takes the text from the first "{" to the last "}", so a JSON object
    wrapped in ```json fences or a sentence is still read.
    """

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None

    verdict = data.get("verdict") if isinstance(data, dict) else None
    if not isinstance(verdict, str):
        return None

    try:
        return Verdict(verdict.strip().upper())
    except ValueError:
        return None
