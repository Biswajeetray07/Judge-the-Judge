"""
Phase 6, step 3: label the candidates' answer pairs yourself.

    uv run python scripts/label_pairs.py --annotator me

Shows one question and two answers at a time, WITHOUT model names, in a
random left/right order. Type 1 or 2 for the better answer, t for a tie,
s to skip, q to quit. Each label is saved at once: quit any time and run
the same command again to carry on where you stopped.

Judge the answers on helpfulness and correctness, as the LLM judges are
asked to. Don't try to guess which model wrote them. No API calls.
"""

import argparse
import random

from judge_the_judge.candidates import AnswerStore
from judge_the_judge.human_labels import HumanLabel, HumanLabelStore, choice_to_verdict
from judge_the_judge.mt_bench import load_questions
from judge_the_judge.roster import load_roster
from judge_the_judge.self_preference import cross_family_pairs

LINE = "=" * 78


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator", default="annotator_1", help="your label name")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    questions = load_questions()
    pairs = cross_family_pairs(AnswerStore().load(), load_roster())
    if not pairs:
        print("No candidate answers yet: run run_candidates.py first.")
        return

    store = HumanLabelStore()
    done = {
        label.pair_key for label in store.load() if label.annotator == args.annotator
    }
    # Same order every time, so the run can be stopped and continued
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    swaps = {pair[:3]: rng.random() < 0.5 for pair in pairs}
    todo = [pair for pair in pairs if pair[:3] not in done]
    print(f"{len(done)} of {len(pairs)} pairs labelled; {len(todo)} to go.")

    for number, pair in enumerate(todo, start=len(done) + 1):
        question = questions[pair.question_id]
        swapped = swaps[pair[:3]]
        first, second = (
            (pair.answer_b, pair.answer_a)
            if swapped
            else (pair.answer_a, pair.answer_b)
        )

        print(f"\n{LINE}\nPAIR {number}/{len(pairs)}  ({question.category})\n{LINE}")
        print(f"QUESTION:\n{question.turns[0]}")
        if question.reference:
            print(f"\nREFERENCE ANSWER (for checking):\n{question.reference[0]}")
        print(f"\n{'-' * 30} ANSWER 1 {'-' * 30}\n{first or '(empty answer)'}")
        print(f"\n{'-' * 30} ANSWER 2 {'-' * 30}\n{second or '(empty answer)'}")

        choice = ""
        while choice not in {"1", "2", "t", "s", "q"}:
            choice = input("\nBetter answer? [1 / 2 / t = tie / s = skip / q = quit] ")
            choice = choice.strip().lower()
        if choice == "q":
            break
        if choice == "s":
            continue

        note = input("Why? (optional, Enter to skip) ").strip()
        store.save(
            HumanLabel(
                question_id=pair.question_id,
                model_a=pair.model_a,
                model_b=pair.model_b,
                annotator=args.annotator,
                winner=choice_to_verdict(choice, swapped),
                shown_swapped=swapped,
                note=note,
            )
        )

    labelled = sum(label.annotator == args.annotator for label in store.load())
    print(f"\n{labelled} of {len(pairs)} pairs labelled by '{args.annotator}'.")


if __name__ == "__main__":
    main()
