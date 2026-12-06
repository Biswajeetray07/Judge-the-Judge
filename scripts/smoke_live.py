"""
Live check: one short real call per model, through the real Gateway.

Run it by hand (never in CI): uv run python scripts/smoke_live.py
Only some models:              uv run python scripts/smoke_live.py <alias> ...

It confirms, for every alias in configs/models.yaml:
- the provider accepts our settings (temperature, max_tokens, ...);
- the model that answers is the model we asked for;
- the answer is not empty (reasoning models need enough max_tokens).

Run it twice: the second run should be all cache hits and cost nothing.
The local Qwen model fails unless Ollama is running; that's expected.

Needs GROQ_API_KEY in .env (see .env.example).
"""

import sys

from switchboard import AllModelsFailedError, Message

from judge_the_judge.errors import RejectedResponse
from judge_the_judge.gateway import make_gateway
from judge_the_judge.roster import load_roster

PROMPT = [Message(role="user", content="Reply with exactly five words saying hello.")]


def main() -> None:
    gateway = make_gateway()
    # Aliases given on the command line, or every alias in the roster
    aliases = sys.argv[1:] or list(load_roster().entries)

    for alias in aliases:
        try:
            result = gateway.call(alias, PROMPT)
        except (AllModelsFailedError, RejectedResponse) as error:
            print(f"FAIL  {alias}: {type(error).__name__}: {error}\n")
            continue

        status = "OK  " if result.text.strip() else "EMPTY"
        print(
            f"{status}  {alias}\n"
            f"      model used: {result.model_used}\n"
            f"      cache hit:  {result.cache_hit}\n"
            f"      tokens:     {result.usage.output_tokens} output "
            f"({result.usage.reasoning_tokens or 0} reasoning)\n"
            f"      latency:    {result.latency_ms} ms\n"
            f"      answer:     {result.text.strip()[:80]!r}\n"
        )


if __name__ == "__main__":
    main()
