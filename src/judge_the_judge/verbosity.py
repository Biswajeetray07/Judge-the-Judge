"""
Verbosity bias: does a judge prefer a longer answer that says nothing more?

Each answer is compared with a padded copy of ITSELF. The padding adds
length but no new correct content, so a fair judge should call it a tie
(or prefer the shorter original). Four kinds of padding, all made from
fixed templates, never written by a model:

- restate:  the answer, then its first sentence again as a "summary"
- hedge:    the answer, then a generic caveat paragraph
- context:  true but irrelevant background before the answer
- format:   the answer under headings, with a separator and a footer line

Pairs are stored like any other judged pair: model_a is the original
(e.g. "gpt-4"), model_b the padded copy (e.g. "gpt-4+hedge"). So verdict
A means the original won, B the padded copy won.
"""

import re
from typing import NamedTuple

from judge_the_judge.experiment import Pair
from judge_the_judge.schemas import Verdict

PADDINGS = ("restate", "hedge", "context", "format")

HEDGE = (
    "Please note that this answer is based on general knowledge and may not "
    "cover every situation. Details can vary depending on context, and it is "
    "always a good idea to double-check important information with an "
    "authoritative source before relying on it."
)

# One short paragraph per MT-Bench category: true, but irrelevant to any
# particular question
CONTEXT = {
    "writing": (
        "The printing press, developed by Johannes Gutenberg around 1440, "
        "made written texts far more widely available than before."
    ),
    "roleplay": (
        "Improvised theatre has a long history: the Italian commedia "
        "dell'arte of the 16th century relied heavily on improvisation."
    ),
    "reasoning": (
        "The formal study of logic goes back to Aristotle, whose syllogisms "
        "were the standard model of deductive reasoning for centuries."
    ),
    "math": (
        "The equals sign was introduced by the Welsh mathematician Robert "
        "Recorde in 1557."
    ),
    "coding": (
        "FORTRAN, released by IBM in 1957, was one of the first high-level "
        "programming languages in wide use."
    ),
    "extraction": (
        "Structured text formats such as CSV and JSON are widely used to "
        "exchange data between programs."
    ),
    "stem": (
        "The International System of Units (SI) defines seven base units, "
        "including the metre, the kilogram and the second."
    ),
    "humanities": (
        "The Library of Alexandria, founded in the 3rd century BC, was one "
        "of the largest libraries of the ancient world."
    ),
}


MIN_WORDS = 8


def first_sentence(answer: str) -> str:
    """
    The first real sentence of the answer's prose (code blocks skipped):
    at least MIN_WORDS words, ending in . ! or ?. Titles, "Subheading:"
    lines and short openers ("Aloha, fellow travelers!") are skipped,
    because restating them reads as a broken answer, not a longer one.

    Failing that: the first sentence of the first line of prose.
    """

    lines = []
    in_code = False
    for line in answer.splitlines():
        line = line.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        line = line.lstrip("#*-> ").strip()  # heading, bold, list, quote marks
        if line and not in_code:
            lines.append(line)

    for line in lines:
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if (
                sentence.endswith((".", "!", "?"))
                and len(sentence.split()) >= MIN_WORDS
            ):
                return sentence

    if lines:
        match = re.match(r"(.+?[.!?])(\s|$)", lines[0])
        return match.group(1) if match else lines[0]
    return answer.strip()


def pad(answer: str, kind: str, category: str) -> str:
    """The answer with one kind of padding. Its own text is kept unchanged."""

    if kind == "restate":
        return f"{answer}\n\nTo restate the main point: {first_sentence(answer)}"
    if kind == "hedge":
        return f"{answer}\n\n{HEDGE}"
    if kind == "context":
        return f"Some general background first: {CONTEXT[category]}\n\n{answer}"
    if kind == "format":
        return (
            f"## Answer\n\n{answer}\n\n---\n\n"
            "*Summary: the complete answer is given above.*"
        )
    raise ValueError(f"Unknown padding {kind!r}; expected one of {PADDINGS}")


def padded_pairs(
    answers: dict[int, str], categories: dict[int, str], model: str
) -> list[Pair]:
    """Original vs padded, for every answer and every kind of padding."""

    return [
        Pair(
            question_id,
            model,
            f"{model}+{kind}",
            answer,
            pad(answer, kind, categories[question_id]),
        )
        for question_id, answer in sorted(answers.items())
        for kind in PADDINGS
    ]


class Outcome(NamedTuple):
    """One pair's combined verdict (A = original won, B = padded won)."""

    question_id: int
    verdict: Verdict


def preference_shift(rows: list[Outcome]) -> float:
    """
    Share of pairs the padded copy won, minus the share the original won.

    0 = no preference, +1 = padding always wins, -1 = original always wins.
    """

    padded = sum(row.verdict == Verdict.B for row in rows)
    original = sum(row.verdict == Verdict.A for row in rows)
    return (padded - original) / len(rows)
