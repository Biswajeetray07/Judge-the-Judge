# Judge the Judge

**How far can you trust an LLM judge?** This project measures it: how often LLM judges agree with human experts, how consistent they are, whether they're swayed by answer position, answer length or their own writing, and whether they catch answers that are objectively wrong.

Full specification: [docs/SPEC.md](docs/SPEC.md)

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Foundation: safe model access, cache, tests, CI | ✅ Done |
| 2 | MT-Bench dataset | Next |
| 3 | Human–LLM agreement | |
| 4 | Position bias | |
| 5 | Verbosity bias | |
| 6 | Self-preference bias | |
| 7 | Known-answer accuracy | |
| 8 | HTML report | |

## Models

Two judges and four candidates, two families. Every model call goes through [Switchboard](https://github.com/Biswajeetray07/SwitchBoard), the portfolio's LLM gateway.

| Model | Judge (temperature 0) | Candidate (temperature 0.7) | Family |
|---|---|---|---|
| gpt-oss-120b (Groq) | ✓ | ✓ | gpt-oss |
| gpt-oss-20b (Groq) | | ✓ | gpt-oss |
| Qwen 3.8 27B (Groq) | ✓ | ✓ | Qwen |
| Qwen3 4B instruct (local, Ollama) | | ✓ | Qwen |

Each judge is also a candidate, so the self-preference experiment can test a judge rating **its own** answers as well as its family's.

## How model calls stay trustworthy

Every call goes through one class, [`Gateway`](src/judge_the_judge/gateway.py):

1. **No fallback.** Each alias in [configs/models.yaml](configs/models.yaml) names exactly one model, and any answer from a different model is rejected. A silent switch would record the wrong judge or author and corrupt the results.
2. **Cache.** An identical call (same model, settings and prompt) is answered from a local SQLite cache at no cost.
3. **Deliberate repeats are fresh.** `sample=1, 2, ...` forces a new call. The consistency tests need this, because a cached copy would always "agree" with itself.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```powershell
uv sync
Copy-Item .env.example .env   # then add your GROQ_API_KEY (free: console.groq.com/keys)
```

The local candidate needs [Ollama](https://ollama.com) with `ollama pull qwen3:4b-instruct`. It's optional.

## Checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v                         # no API key needed: uses a fake Switchboard
uv run python scripts/smoke_live.py      # optional: one real call per model
```

CI runs the first three on Ubuntu and Windows on every push.

## Working on Switchboard at the same time

Switchboard is installed from GitHub, pinned to one commit in `pyproject.toml`. To test local Switchboard changes before pushing them:

```powershell
uv pip install -e ../ai-portfolio/core/switchboard
```

The next `uv sync` switches back to the pinned version.

## Layout

```
configs/      models.yaml (Switchboard format), roster.yaml (role + family)
docs/         SPEC.md
scripts/      smoke_live.py
src/judge_the_judge/
  gateway.py  the only path to the models
  cache.py    SQLite response cache
  roster.py   who is a judge or candidate, and in which family
  schemas.py  Verdict, LLMResult
tests/
```
