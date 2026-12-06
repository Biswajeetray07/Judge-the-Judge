import pytest

from judge_the_judge.human_labels import HumanLabel, HumanLabelStore, choice_to_verdict
from judge_the_judge.schemas import Verdict

A, B, TIE = Verdict.A, Verdict.B, Verdict.TIE


@pytest.mark.parametrize(
    ("choice", "shown_swapped", "expected"),
    [
        ("1", False, A),  # first shown was model_a's answer
        ("2", False, B),
        ("1", True, B),  # first shown was model_b's answer
        ("2", True, A),
        ("t", True, TIE),
    ],
)
def test_choice_is_turned_into_a_verdict_on_the_original_pair(
    choice, shown_swapped, expected
):
    assert choice_to_verdict(choice, shown_swapped) is expected


def label(**overrides) -> HumanLabel:
    values = {
        "question_id": 1,
        "model_a": "m1",
        "model_b": "m2",
        "annotator": "me",
        "winner": A,
        "shown_swapped": True,
        "note": "",
    }
    return HumanLabel(**(values | overrides))


def test_labels_survive_saving_and_loading(tmp_path):
    store = HumanLabelStore(tmp_path / "results.db")
    saved = [label(), label(question_id=2, winner=TIE, note="both fine")]

    for item in saved:
        store.save(item)

    assert sorted(store.load(), key=repr) == sorted(saved, key=repr)


def test_relabelling_a_pair_replaces_the_label(tmp_path):
    store = HumanLabelStore(tmp_path / "results.db")

    store.save(label(winner=A))
    store.save(label(winner=B))

    assert store.load() == [label(winner=B)]


def test_two_annotators_keep_separate_labels(tmp_path):
    store = HumanLabelStore(tmp_path / "results.db")

    store.save(label(annotator="me"))
    store.save(label(annotator="friend"))

    assert len(store.load()) == 2
