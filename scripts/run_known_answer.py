"""
Phase 7: the judges compare correct answers with planted-error copies.

    uv run python scripts/run_known_answer.py

Every example of data/known_answer.jsonl, every judge, both orders.
Shows how many calls the run will make and asks before calling anything.
Calls already made come from the cache at no cost.
"""

import argparse

from judge_the_judge.experiment import ResultStore, progress_printer, run_judgments
from judge_the_judge.gateway import make_gateway
from judge_the_judge.known_answer import as_pair, as_question, load_examples
from judge_the_judge.report import KNOWN_ANSWER as EXPERIMENT
from judge_the_judge.roster import load_roster


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm")
    args = parser.parse_args()

    examples = load_examples()
    judges = [entry.alias for entry in load_roster().judges()]
    calls = len(examples) * len(judges) * 2
    print(
        f"Experiment '{EXPERIMENT}': {len(examples)} examples "
        f"x {len(judges)} judges x 2 orders\n"
        f"= up to {calls} API calls (+1 per unreadable reply; cached calls are free)"
    )
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Cancelled, nothing was called.")
        return

    finished = run_judgments(
        make_gateway(),
        ResultStore(),
        EXPERIMENT,
        judges,
        [as_pair(example) for example in examples],
        {example.id: as_question(example) for example in examples},
        on_judgment=progress_printer(calls),
    )
    if finished:
        print("\nDone. Results: uv run python scripts/make_report.py")
    else:
        print("\nStopped early after repeated errors (rate limit?). Run again later.")


if __name__ == "__main__":
    main()
