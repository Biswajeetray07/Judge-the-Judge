"""
Phase 3: judge MT-Bench pairs that humans voted on, in both answer orders.

    uv run python scripts/run_agreement.py --split dev --pairs 20      (pilot)
    uv run python scripts/run_agreement.py --split held-out --pairs 150

Phase 4 (position bias) asks the same pairs a second time, in the same
orders, to measure ordinary randomness:

    uv run python scripts/run_agreement.py --split held-out --pairs 50 --sample 1

The pairs are always the first N of one fixed shuffle, so these 50 are
among the 150 above.

Shows how many calls the run will make and asks before calling anything.
Calls already made come from the cache at no cost, so a run that stopped
(e.g. rate limit) can simply be started again.
"""

import argparse
import random
from collections import Counter

from judge_the_judge.experiment import (
    ResultStore,
    progress_printer,
    run_judgments,
    unique_pairs,
)
from judge_the_judge.gateway import make_gateway
from judge_the_judge.mt_bench import (
    RAW_DIR,
    load_questions,
    load_votes,
    split_questions,
)
from judge_the_judge.roster import load_roster


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "held-out"], default="dev")
    parser.add_argument("--pairs", type=int, default=20, help="random sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="0 = normal run; 1 = repeat of the same calls (position bias)",
    )
    args = parser.parse_args()

    questions = load_questions()
    dev, held_out = split_questions(questions)
    in_split = dev if args.split == "dev" else held_out

    humans = [
        v for v in load_votes(RAW_DIR / "human.jsonl") if v.question_id in in_split
    ]
    pairs = unique_pairs(humans)
    # Shuffle once with a fixed seed, then take the first N: a bigger N
    # later extends the same sample, so finished (cached) calls are reused
    shuffled = pairs[:]
    random.Random(args.seed).shuffle(shuffled)
    chosen = shuffled[: args.pairs]
    judges = [entry.alias for entry in load_roster().judges()]

    experiment = f"agreement-{args.split}"
    calls = len(chosen) * len(judges) * 2
    print(
        f"Experiment '{experiment}', sample {args.sample}: "
        f"{len(chosen)} of {len(pairs)} pairs "
        f"x {len(judges)} judges ({', '.join(judges)}) x 2 orders\n"
        f"= up to {calls} API calls (+1 per unreadable reply; cached calls are free)"
    )
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Cancelled, nothing was called.")
        return

    store = ResultStore()
    finished = run_judgments(
        make_gateway(),
        store,
        experiment,
        judges,
        chosen,
        questions,
        sample=args.sample,
        on_judgment=progress_printer(calls),
    )

    results = [
        j
        for j in store.load(experiment)
        if j.pair_key in {p[:3] for p in chosen} and j.sample == args.sample
    ]
    print("\nSummary (these pairs):")
    for judge in judges:
        mine = [j for j in results if j.judge == judge]
        verdicts = Counter(j.verdict.value for j in mine if j.verdict)
        print(
            f"  {judge}: {len(mine)} judgments, verdicts {dict(verdicts)}, "
            f"retried {sum(j.retried for j in mine)}, "
            f"unreadable {sum(j.verdict is None and not j.error for j in mine)}, "
            f"errors {sum(bool(j.error) for j in mine)}"
        )
    if not finished:
        print("\nStopped early after repeated errors (rate limit?). Run again later.")


if __name__ == "__main__":
    main()
