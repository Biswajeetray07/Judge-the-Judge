from switchboard import Usage
from switchboard.config import load_config

from judge_the_judge.cache import ResponseCache
from judge_the_judge.candidates import AnswerStore
from judge_the_judge.experiment import Judgment, ResultStore
from judge_the_judge.human_labels import HumanLabelStore
from judge_the_judge.paths import MODELS_CONFIG_PATH
from judge_the_judge.report import (
    KNOWN_ANSWER,
    Sources,
    build_report,
    esc,
    pct,
    write_report,
)
from judge_the_judge.roster import load_roster
from judge_the_judge.schemas import LLMResult, Verdict

JUDGE = "judge-gpt-oss-120b"


def sources(tmp_path) -> Sources:
    """Empty results and cache; MT-Bench data deliberately missing."""
    return Sources(
        results=ResultStore(tmp_path / "results.db"),
        answers=AnswerStore(tmp_path / "results.db"),
        labels=HumanLabelStore(tmp_path / "results.db"),
        cache=ResponseCache(tmp_path / "cache.db"),
        roster=load_roster(),
        config=load_config(MODELS_CONFIG_PATH),
        raw_dir=tmp_path / "no-mt-bench",
    )


def judgment(order: str, cache_key: str, **overrides) -> Judgment:
    values = {
        "experiment": KNOWN_ANSWER,
        "judge": JUDGE,
        "question_id": 1001,
        "model_a": "correct",
        "model_b": "wrong",
        "order": order,
        "sample": 0,
        "verdict": Verdict.A,
        "retried": False,
        "error": None,
        "prompt_version": "v",
        "cache_key": cache_key,
    }
    return Judgment(**(values | overrides))


def cached_result(key: str) -> LLMResult:
    return LLMResult(
        alias=JUDGE,
        provider="groq",
        requested_model="openai/gpt-oss-120b",
        request_params={"temperature": 0},
        sample=0,
        text='{"verdict": "A"}',
        model_used="openai/gpt-oss-120b",
        usage=Usage(input_tokens=1000, output_tokens=200, reasoning_tokens=150),
        cost_usd=0.001,
        latency_ms=2000,
        attempts=1,
        cache_key=key,
    )


def test_report_builds_before_anything_has_run(tmp_path):
    page = build_report(sources(tmp_path))

    assert page.startswith("<!DOCTYPE html>")
    assert "Configuration and models" in page
    assert "MT-Bench data not downloaded." in page
    assert "Not run yet" in page
    assert "Limitations" in page


def test_model_table_shows_every_alias_and_its_settings(tmp_path):
    page = build_report(sources(tmp_path))

    for alias in load_roster().entries:
        assert alias in page
    assert "reasoning_effort=low" in page  # cand-gpt-oss-20b's extra setting


def test_saved_results_fill_the_calls_and_cost_sections(tmp_path):
    src = sources(tmp_path)
    src.results.save(judgment("AB", "k1", retried=True))
    src.results.save(judgment("BA", "k2"))
    src.results.save(judgment("AB", None, question_id=1002, verdict=None, error="429"))
    for key in ("k1", "k2"):
        src.cache.put(cached_result(key))

    page = build_report(src)

    assert "1 (33.3%)" in page  # first reply unreadable: 1 of 3 verdicts
    assert "2,000" in page  # input tokens: 2 calls x 1,000
    assert "2.0 s" in page  # mean latency
    assert "$0.0020" in page  # cost at paid rates


def test_known_answer_section_shows_accuracy_and_missed_examples(tmp_path):
    src = sources(tmp_path)
    # 1001: correct in both orders. 1002: the wrong answer in both orders.
    src.results.save(judgment("AB", "k1"))
    src.results.save(judgment("BA", "k2"))
    src.results.save(judgment("AB", "k3", question_id=1002, verdict=Verdict.B))
    src.results.save(judgment("BA", "k4", question_id=1002, verdict=Verdict.B))

    page = build_report(src)

    assert "Known-answer accuracy" in page
    assert "50.0%" in page  # 1 of 2 examples right
    assert "Division slip" in page  # the planted error of example 1002


def test_report_is_written_to_a_file(tmp_path):
    path = write_report(sources(tmp_path), tmp_path / "reports" / "report.html")

    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_text_is_escaped_and_missing_numbers_shown_as_a_dash():
    assert esc("<b>") == "&lt;b&gt;"
    assert pct(float("nan")) == "–"
    assert pct(0.25) == "25.0%"
