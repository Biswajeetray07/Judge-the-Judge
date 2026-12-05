import pytest
from switchboard import AllModelsFailedError, ChatResponse, Message, Usage
from switchboard.config import SwitchboardConfig

from judge_the_judge.cache import ResponseCache
from judge_the_judge.errors import ConfigError, RejectedResponse
from judge_the_judge.gateway import Gateway, make_gateway

MESSAGES = [Message(role="user", content="Which answer is better?")]


class FakeSwitchboard:
    """Stands in for Switchboard: no network, counts calls."""

    def __init__(self, model_used="x/judge", fell_back=False, error=None):
        self.model_used = model_used
        self.fell_back = fell_back
        self.error = error
        self.calls = 0

    def chat(self, messages, *, alias):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ChatResponse(
            text='{"verdict": "A"}',
            model_used=self.model_used,
            provider="p",
            usage=Usage(input_tokens=100, output_tokens=20, reasoning_tokens=15),
            cost_usd=0.0001,
            latency_ms=850,
            attempts=1,
            fell_back=self.fell_back,
        )


def make_config() -> SwitchboardConfig:
    model = {"provider": "p", "price_per_million": {"input": 0, "output": 0}}
    return SwitchboardConfig.model_validate(
        {
            "providers": {"p": {"base_url": "http://localhost"}},
            "models": {
                "judge": {
                    **model,
                    "id": "x/judge",
                    "request_params": {"temperature": 0},
                },
                "backup": {**model, "id": "x/backup"},
            },
            "aliases": {"judge": ["judge"], "with-fallback": ["judge", "backup"]},
            "retry": {"max_attempts": 1, "backoff_seconds": [], "timeout_seconds": 1},
        }
    )


@pytest.fixture
def cache(tmp_path):
    return ResponseCache(tmp_path / "cache.db")


def make(client, cache) -> Gateway:
    return Gateway(client, make_config(), cache)


# ---- Normal calls and the cache --------------------------------------


def test_first_call_asks_the_model_and_records_everything(cache):
    client = FakeSwitchboard()

    result = make(client, cache).call("judge", MESSAGES)

    assert client.calls == 1
    assert result.cache_hit is False
    assert result.text == '{"verdict": "A"}'
    assert result.alias == "judge"
    assert result.requested_model == result.model_used == "x/judge"
    assert result.request_params == {"temperature": 0}
    assert result.usage.reasoning_tokens == 15
    assert result.cost_usd == 0.0001


def test_identical_call_comes_from_the_cache(cache):
    client = FakeSwitchboard()
    gateway = make(client, cache)

    first = gateway.call("judge", MESSAGES)
    second = gateway.call("judge", MESSAGES)

    assert client.calls == 1
    assert second.cache_hit is True
    assert second.text == first.text


def test_deliberate_repeat_is_a_fresh_call(cache):
    client = FakeSwitchboard()
    gateway = make(client, cache)

    gateway.call("judge", MESSAGES, sample=0)
    repeat = gateway.call("judge", MESSAGES, sample=1)

    assert client.calls == 2
    assert repeat.cache_hit is False
    assert repeat.sample == 1


# ---- Answers from the wrong model are refused ------------------------


def test_fallback_answer_is_rejected_and_not_cached(cache):
    client = FakeSwitchboard(fell_back=True)
    gateway = make(client, cache)

    with pytest.raises(RejectedResponse, match="fell back"):
        gateway.call("judge", MESSAGES)

    # Not cached: asking again goes back to the model
    with pytest.raises(RejectedResponse):
        gateway.call("judge", MESSAGES)
    assert client.calls == 2


def test_answer_from_a_different_model_is_rejected(cache):
    client = FakeSwitchboard(model_used="x/some-other-model")

    with pytest.raises(RejectedResponse, match="x/some-other-model"):
        make(client, cache).call("judge", MESSAGES)


# ---- Unsafe aliases never reach the model ----------------------------


@pytest.mark.parametrize(
    ("alias", "message"),
    [("with-fallback", "exactly one"), ("no-such-alias", "Unknown alias")],
)
def test_unsafe_or_unknown_alias_is_refused_before_calling(cache, alias, message):
    client = FakeSwitchboard()

    with pytest.raises(ConfigError, match=message):
        make(client, cache).call(alias, MESSAGES)

    assert client.calls == 0


# ---- Switchboard failures --------------------------------------------


def test_switchboard_failure_passes_through_and_nothing_is_cached(cache):
    failing = FakeSwitchboard(error=AllModelsFailedError("judge", []))
    gateway = make(failing, cache)

    with pytest.raises(AllModelsFailedError):
        gateway.call("judge", MESSAGES)

    # Once the model works again, the call goes through normally
    gateway.client = FakeSwitchboard()
    assert gateway.call("judge", MESSAGES).cache_hit is False


# ---- The real setup --------------------------------------------------


def test_make_gateway_builds_from_the_project_config(tmp_path):
    # Builds the real Switchboard client; makes no API call
    gateway = make_gateway(cache_path=tmp_path / "cache.db")

    assert "judge-gpt-oss-120b" in gateway.config.aliases
