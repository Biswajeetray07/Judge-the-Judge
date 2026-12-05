"""
The only door from Judge the Judge to the models.

Every model call goes through ``Gateway.call()``, which adds three
guarantees on top of Switchboard:

1. The model that answered is the one that was asked for: fallbacks and
   mismatched models raise RejectedResponse.
2. An identical call is answered from the cache, at no cost.
3. A deliberate repeat (sample=1, 2, ...) is a fresh call.
"""

from pathlib import Path

from switchboard import Message, Switchboard
from switchboard.config import SwitchboardConfig, load_config

from judge_the_judge.cache import ResponseCache, make_cache_key
from judge_the_judge.errors import ConfigError, RejectedResponse
from judge_the_judge.paths import CACHE_PATH, MODELS_CONFIG_PATH
from judge_the_judge.schemas import LLMResult


class Gateway:
    def __init__(
        self,
        client: Switchboard,
        config: SwitchboardConfig,
        cache: ResponseCache,
    ):
        # client: anything with Switchboard's .chat(); tests pass a fake
        self.client = client
        self.config = config
        self.cache = cache

    def call(
        self, alias: str, messages: list[Message], *, sample: int = 0
    ) -> LLMResult:
        # 1. The alias must name exactly one model (no fallback chain)
        model_names = self.config.aliases.get(alias)
        if model_names is None:
            raise ConfigError(f"Unknown alias: '{alias}'")
        if len(model_names) != 1:
            raise ConfigError(f"Alias '{alias}' must list exactly one model")

        model = self.config.models[model_names[0]]

        # 2. Answer from the cache when this exact call was made before
        key = make_cache_key(
            provider=model.provider,
            model_id=model.id,
            request_params=model.request_params,
            messages=[message.model_dump() for message in messages],
            sample=sample,
        )
        if (cached := self.cache.get(key)) is not None:
            return cached

        # 3. Call the model. Switchboard's own errors (e.g. every attempt
        #    failed) pass through unchanged for the caller to record.
        response = self.client.chat(messages, alias=alias)

        # 4. Refuse an answer from any other model
        if response.fell_back:
            raise RejectedResponse(
                f"Alias '{alias}' fell back to '{response.model_used}'"
            )
        if response.model_used != model.id:
            raise RejectedResponse(
                f"Alias '{alias}' asked for '{model.id}' "
                f"but '{response.model_used}' answered"
            )

        # 5. Record and cache the answer
        result = LLMResult(
            alias=alias,
            provider=response.provider,
            requested_model=model.id,
            request_params=model.request_params,
            sample=sample,
            text=response.text,
            model_used=response.model_used,
            usage=response.usage,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            attempts=response.attempts,
            cache_key=key,
        )
        self.cache.put(result)
        return result


def make_gateway(
    config_path: str | Path = MODELS_CONFIG_PATH,
    cache_path: str | Path = CACHE_PATH,
) -> Gateway:
    """The real Gateway: the project's models.yaml + Switchboard + cache."""

    config = load_config(config_path)
    client = Switchboard(app="judge-the-judge", config=config)
    return Gateway(client, config, ResponseCache(cache_path))
