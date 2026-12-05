import pytest
from switchboard.config import SwitchboardConfig

from judge_the_judge.errors import ConfigError
from judge_the_judge.roster import load_roster

# ---- The real project files -----------------------------------------


def test_real_config_files_load():
    roster = load_roster()

    assert len(roster.entries) == 6
    assert len(roster.judges()) == 2
    assert len(roster.candidates()) == 4


def test_each_family_has_one_judge_and_two_candidates():
    roster = load_roster()

    for family in ("qwen", "gpt-oss"):
        judges = [e for e in roster.judges() if e.family == family]
        candidates = [e for e in roster.candidates() if e.family == family]

        assert len(judges) == 1
        assert len(candidates) == 2


@pytest.mark.parametrize(
    ("judge", "author", "expected"),
    [
        # Each judge has a "self" candidate (same model, other settings) ...
        ("judge-qwen-27b", "cand-qwen-27b", "self"),
        ("judge-gpt-oss-120b", "cand-gpt-oss-120b", "self"),
        # ... a smaller sibling from its own family ...
        ("judge-qwen-27b", "cand-qwen3-4b-local", "family"),
        ("judge-gpt-oss-120b", "cand-gpt-oss-20b", "family"),
        # ... and two candidates from the other family.
        ("judge-qwen-27b", "cand-gpt-oss-120b", "other"),
        ("judge-qwen-27b", "cand-gpt-oss-20b", "other"),
        ("judge-gpt-oss-120b", "cand-qwen-27b", "other"),
        ("judge-gpt-oss-120b", "cand-qwen3-4b-local", "other"),
    ],
)
def test_relation_between_judges_and_candidates(judge, author, expected):
    assert load_roster().relation(judge, author) == expected


def test_unknown_alias_is_a_config_error():
    with pytest.raises(ConfigError, match="Unknown alias"):
        load_roster().get("no-such-alias")


# ---- Broken configs are refused -------------------------------------


def make_config(aliases: dict[str, list[str]]) -> SwitchboardConfig:
    """A minimal valid Switchboard config with two models, m1 and m2."""

    model = {"provider": "p", "price_per_million": {"input": 0, "output": 0}}
    return SwitchboardConfig.model_validate(
        {
            "providers": {"p": {"base_url": "http://localhost"}},
            "models": {"m1": {**model, "id": "x/m1"}, "m2": {**model, "id": "x/m2"}},
            "aliases": aliases,
            "retry": {"max_attempts": 1, "backoff_seconds": [], "timeout_seconds": 1},
        }
    )


def write_roster(tmp_path, text: str):
    path = tmp_path / "roster.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_alias_with_fallback_chain_is_refused(tmp_path):
    config = make_config({"j": ["m1", "m2"]})
    roster = write_roster(
        tmp_path, "families: [f]\nmodels:\n  j: {role: judge, family: f}\n"
    )

    with pytest.raises(ConfigError, match="exactly one"):
        load_roster(roster, config)


def test_alias_missing_from_roster_is_refused(tmp_path):
    config = make_config({"j": ["m1"], "c": ["m2"]})
    roster = write_roster(
        tmp_path, "families: [f]\nmodels:\n  j: {role: judge, family: f}\n"
    )

    with pytest.raises(ConfigError, match="no role/family"):
        load_roster(roster, config)


def test_roster_alias_missing_from_config_is_refused(tmp_path):
    config = make_config({"j": ["m1"]})
    roster = write_roster(
        tmp_path,
        "families: [f]\nmodels:\n"
        "  j: {role: judge, family: f}\n"
        "  ghost: {role: candidate, family: f}\n",
    )

    with pytest.raises(ConfigError, match="not found in models.yaml"):
        load_roster(roster, config)


@pytest.mark.parametrize(
    "entry",
    [
        "{role: judge, family: undeclared}",  # family not in the list
        "{role: referee, family: f}",  # unknown role
        "{role: judge, family: f, famliy: f}",  # typo'd extra key
    ],
)
def test_invalid_roster_entries_are_refused(tmp_path, entry):
    config = make_config({"j": ["m1"]})
    roster = write_roster(tmp_path, f"families: [f]\nmodels:\n  j: {entry}\n")

    with pytest.raises(ConfigError, match="Invalid roster file"):
        load_roster(roster, config)
