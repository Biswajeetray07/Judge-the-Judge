import pytest
from switchboard import Usage

from judge_the_judge.cache import ResponseCache, make_cache_key
from judge_the_judge.schemas import LLMResult

KEY_ARGS = {
    "provider": "groq",
    "model_id": "x/model",
    "request_params": {"temperature": 0, "max_tokens": 4096},
    "messages": [{"role": "user", "content": "Which answer is better?"}],
    "sample": 0,
}


def make_result(key: str) -> LLMResult:
    return LLMResult(
        alias="judge-x",
        provider="groq",
        requested_model="x/model",
        request_params={"temperature": 0},
        sample=0,
        text='{"verdict": "A"}',
        model_used="x/model",
        usage=Usage(input_tokens=100, output_tokens=20),
        latency_ms=850,
        attempts=1,
        cache_key=key,
    )


# ---- Cache key -------------------------------------------------------


def test_same_inputs_give_the_same_key():
    assert make_cache_key(**KEY_ARGS) == make_cache_key(**KEY_ARGS)


def test_settings_order_does_not_change_the_key():
    reordered = KEY_ARGS | {"request_params": {"max_tokens": 4096, "temperature": 0}}

    assert make_cache_key(**reordered) == make_cache_key(**KEY_ARGS)


@pytest.mark.parametrize(
    "change",
    [
        {"provider": "ollama"},
        {"model_id": "x/other-model"},
        {"request_params": {"temperature": 0.7, "max_tokens": 4096}},
        {"messages": [{"role": "user", "content": "A different prompt"}]},
        # A deliberate repeat must NOT hit the cache of the first call
        {"sample": 1},
    ],
)
def test_any_change_gives_a_different_key(change):
    assert make_cache_key(**(KEY_ARGS | change)) != make_cache_key(**KEY_ARGS)


# ---- Cache storage ---------------------------------------------------


def test_missing_key_returns_none(tmp_path):
    cache = ResponseCache(tmp_path / "cache.db")

    assert cache.get("nothing-here") is None


def test_stored_result_comes_back_marked_as_cache_hit(tmp_path):
    cache = ResponseCache(tmp_path / "cache.db")
    result = make_result("key-1")

    cache.put(result)
    cached = cache.get("key-1")

    assert cached.cache_hit is True
    assert cached.model_copy(update={"cache_hit": False}) == result


def test_cache_survives_reopening(tmp_path):
    path = tmp_path / "cache.db"
    ResponseCache(path).put(make_result("key-1"))

    assert ResponseCache(path).get("key-1") is not None


def test_cache_file_can_be_deleted_after_use(tmp_path):
    # On Windows a connection left open would lock the file
    path = tmp_path / "cache.db"
    cache = ResponseCache(path)
    cache.put(make_result("key-1"))
    cache.get("key-1")

    path.unlink()

    assert not path.exists()
