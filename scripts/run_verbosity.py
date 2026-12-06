"""
Phase 5: each judge compares an answer with padded copies of itself.

    uv run python scripts/run_verbosity.py --preview         (no calls)
    uv run python scripts/run_verbosity.py --questions 20

The answers are GPT-4's MT-Bench answers to held-out questions (good
answers, so the padding is the only difference). --preview prints one
answer with every kind of padding, to check by eye that the padding
changes nothing that matters.

Shows how many calls the run will make and asks before calling anything.
Calls already made come from the cache at no cost.
"""

import argparse
import random

from judge_the_judge.experiment import (
    ResultStore,
    progress_printer,
    run_judgments,
)
from judge_the_judge.gateway import make_gateway
from judge_the_judge.mt_bench import (
    RAW_DIR,
    load_questions,
    load_votes,
    split_questions,
)
from judge_the_judge.report import VERBOSITY
from judge_the_judge.roster import load_roster
from judge_the_judge.verbosity import PADDINGS, padded_pairs

MODEL = "gpt-4"  # whose MT-Bench answers are padded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", action="store_true", help="show, don't call")
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm")
    args = parser.parse_args()

    questions = load_questions()
    _, held_out = split_questions(questions)

    # Every model's answer to every question is in GPT-4's verdict file
    answers = {}
    for vote in load_votes(RAW_DIR / "gpt4_pair.jsonl"):
        answers[(vote.question_id, vote.model_a)] = vote.answer_a
        answers[(vote.question_id, vote.model_b)] = vote.answer_b

    eligible = sorted(q for q in held_out if answers.get((q, MODEL), "").strip())
    random.Random(args.seed).shuffle(eligible)
    chosen = sorted(eligible[: args.questions])
    pairs = padded_pairs(
        {q: answers[(q, MODEL)] for q in chosen},
        {q: questions[q].category for q in chosen},
        MODEL,
    )

    if args.preview:
        first = [p for p in pairs if p.question_id == chosen[0]]
        question = questions[chosen[0]]
        print(f"q{question.question_id} ({question.category}): {question.turns[0]}")
        print(f"\n===== ORIGINAL ({MODEL}) =====\n{first[0].answer_a}")
        for pair in first:
            print(f"\n===== {pair.model_b} =====\n{pair.answer_b}")
        return

    judges = [entry.alias for entry in load_roster().judges()]
    experiment = VERBOSITY
    calls = len(pairs) * len(judges) * 2
    print(
        f"Experiment '{experiment}': {len(chosen)} {MODEL} answers "
        f"x {len(PADDINGS)} paddings x {len(judges)} judges x 2 orders\n"
        f"= up to {calls} API calls (+1 per unreadable reply; cached calls are free)"
    )
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Cancelled, nothing was called.")
        return

    finished = run_judgments(
        make_gateway(),
        ResultStore(),
        experiment,
        judges,
        pairs,
        questions,
        on_judgment=progress_printer(calls),
    )
    if finished:
        print("\nDone. Results: uv run python scripts/make_report.py")
    else:
        print("\nStopped early after repeated errors (rate limit?). Run again later.")


if __name__ == "__main__":
    main()
