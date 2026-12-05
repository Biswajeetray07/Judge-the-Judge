import pytest
from pydantic import ValidationError
from switchboard import Usage

from judge_the_judge.schemas import LLMResult, Verdict

# ---- Verdict ---------------------------------------------------------


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        (Verdict.A, Verdict.B),
        (Verdict.B, Verdict.A),
        (Verdict.TIE, Verdict.TIE),
    ],
)
def test_swapped_maps_back_to_original_answers(verdict, expected):
    assert verdict.swapped() is expected


@pytest.mark.parametrize("verdict", list(Verdict))
def test_swapping_twice_gives_the_original(verdict):
    assert verdict.swapped().swapped() is verdict


def test_verdict_parses_from_its_string_value():
    assert Verdict("A") is Verdict.A
    assert Verdict("TIE") is Verdict.TIE


# ---- LLMResult -------------------------------------------------------


def make_result(**overrides) -> LLMResult:
    fields = {
        "alias": "judge-x",
        "provider": "groq",
        "requested_model": "x/model",
        "request_params": {"temperature": 0, "max_tokens": 4096},
        "sample": 0,
        "text": '{"verdict": "A"}',
        "model_used": "x/model",
        "usage": Usage(input_tokens=100, output_tokens=20, reasoning_tokens=15),
        "cost_usd": 0.0001,
        "latency_ms": 850,
        "attempts": 1,
        "cache_key": "abc123",
    }
    return LLMResult(**(fields | overrides))


def test_llm_result_survives_a_json_round_trip():
    # The cache stores results as JSON, so nothing may be lost on the way
    result = make_result()

    restored = LLMResult.model_validate_json(result.model_dump_json())

    assert restored == result


def test_llm_result_is_read_only():
    # A stored result is a record of what happened: it must not change
    result = make_result()

    with pytest.raises(ValidationError):
        result.text = "edited"


@pytest.mark.parametrize(
    "bad_field",
    [
        {"sample": -1},
        {"latency_ms": -5},
        {"attempts": 0},
        {"unexpected_field": 1},
    ],
)
def test_llm_result_rejects_invalid_values(bad_field):
    with pytest.raises(ValidationError):
        make_result(**bad_field)
