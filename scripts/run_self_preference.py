"""
Phase 6, step 2: the judges compare the candidates' answers.

    uv run python scripts/run_self_preference.py

Needs the answers from run_candidates.py. Judges every cross-family pair
(a gpt-oss answer vs a Qwen answer) in both orders.

Shows how many calls the run will make and asks before calling anything.
Calls already made come from the cache at no cost.
"""

import argparse

from judge_the_judge.candidates import AnswerStore
from judge_the_judge.experiment import ResultStore, progress_printer, run_judgments
from judge_the_judge.gateway import make_gateway
from judge_the_judge.mt_bench import load_questions
from judge_the_judge.report import SELF_PREFERENCE as EXPERIMENT
from judge_the_judge.roster import load_roster
from judge_the_judge.self_preference import cross_family_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm")
    args = parser.parse_args()

    roster = load_roster()
    pairs = cross_family_pairs(AnswerStore().load(), roster)
    if not pairs:
        print("No candidate answers yet: run run_candidates.py first.")
        return

    judges = [entry.alias for entry in roster.judges()]
    calls = len(pairs) * len(judges) * 2
    print(
        f"Experiment '{EXPERIMENT}': {len(pairs)} cross-family pairs "
        f"({len({p.question_id for p in pairs})} questions) "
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
        pairs,
        load_questions(),
        on_judgment=progress_printer(calls),
    )
    if finished:
        print("\nDone. Results: uv run python scripts/make_report.py")
    else:
        print("\nStopped early after repeated errors (rate limit?). Run again later.")


if __name__ == "__main__":
    main()
