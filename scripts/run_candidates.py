"""
Phase 6, step 1: the candidate models answer MT-Bench questions.

    uv run python scripts/run_candidates.py --per-category 3

Held-out questions only, the same number from each category. The local
candidate (cand-qwen3-4b-local) needs Ollama running; its calls are free.

Shows how many calls the run will make and asks before calling anything.
Calls already made come from the cache at no cost.
"""

import argparse
from collections import Counter

from judge_the_judge.candidates import AnswerStore, generate_answers, select_questions
from judge_the_judge.gateway import make_gateway
from judge_the_judge.mt_bench import load_questions, split_questions
from judge_the_judge.roster import load_roster


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--yes", action="store_true", help="don't ask to confirm")
    args = parser.parse_args()

    questions = load_questions()
    _, held_out = split_questions(questions)
    chosen = select_questions(held_out, questions, args.per_category, args.seed)
    roster = load_roster()
    candidates = [entry.alias for entry in roster.candidates()]
    local = [e.alias for e in roster.candidates() if e.provider == "ollama"]

    calls = len(chosen) * len(candidates)
    print(
        f"{len(chosen)} held-out questions ({args.per_category} per category) "
        f"x {len(candidates)} candidates = {calls} calls, "
        f"of which {len(chosen) * len(local)} local (free)\n"
        f"Candidates: {', '.join(candidates)}"
    )
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        print("Cancelled, nothing was called.")
        return

    done = 0

    def progress(answer) -> None:
        nonlocal done
        done += 1
        if answer.error:
            outcome = f"ERROR {answer.error.splitlines()[-1].strip()[:200]}"
        else:
            outcome = f"{len(answer.text)} characters"
        print(f"[{done}/{calls}] {answer.candidate} q{answer.question_id}: {outcome}")

    store = AnswerStore()
    finished = generate_answers(
        make_gateway(), store, candidates, chosen, questions, on_answer=progress
    )

    answers = [a for a in store.load() if a.question_id in chosen]
    print("\nSummary:")
    for candidate in candidates:
        mine = [a for a in answers if a.candidate == candidate]
        texts = [a.text for a in mine if a.text is not None]
        empty = sum(not t.strip() for t in texts)
        models = Counter(a.model_used for a in mine if a.model_used)
        average = sum(map(len, texts)) // len(texts) if texts else 0
        print(
            f"  {candidate}: {len(texts)} answered ({empty} empty), "
            f"{len(mine) - len(texts)} failed, average {average} characters, "
            f"model used {dict(models)}"
        )
    if not finished:
        print("\nStopped early after repeated errors (rate limit?). Run again later.")


if __name__ == "__main__":
    main()
