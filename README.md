# Judge the Judge

**How far can you trust an LLM judge?** This project measures it: how often LLM judges agree with human experts, how consistent they are, whether they're swayed by answer position, answer length or their own writing, and whether they catch answers that are objectively wrong.

Full specification: [docs/SPEC.md](docs/SPEC.md)

## Status

All eight phases are built and tested with a fake model gateway. The final experiment runs (about 1,700 calls on Groq's free tier) are in progress; the results will be in `reports/report.html`.

| Phase | Experiment | What it measures |
|---|---|---|
| 1–2 | Foundation, MT-Bench data | Safe model access; questions, answers and human votes, split by question |
| 3 | Human–LLM agreement | Agreement and Cohen's kappa with human votes, next to GPT-4 and human–human |
| 4 | Position bias | Verdict changes when answers swap places vs when the same order is asked again |
| 5 | Verbosity bias | Original answer vs padded copies of itself (4 template paddings) |
| 6 | Self-preference bias | How often each judge picks its own model's / family's answers, checked against human labels |
| 7 | Known-answer accuracy | Correct answer vs a copy with one planted error (maths, fact, code, reasoning, instruction) |
| 8 | HTML report | Every result with 95% confidence intervals, parse failures, cost and latency |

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

## Running the experiments

Every run script shows how many API calls it will make and asks before calling anything. Finished calls are cached, so a run stopped by a rate limit can simply be started again.

```powershell
uv run python scripts/inspect_mt_bench.py                         # download MT-Bench (once)
uv run python scripts/run_agreement.py --split held-out --pairs 150    # Phase 3
uv run python scripts/run_agreement.py --split held-out --pairs 50 --sample 1   # Phase 4 repeats
uv run python scripts/run_verbosity.py                            # Phase 5 (--preview: no calls)
uv run python scripts/run_candidates.py                           # Phase 6: candidate answers
uv run python scripts/run_self_preference.py                      # Phase 6: judging
uv run python scripts/label_pairs.py --annotator me               # Phase 6: your own labels
uv run python scripts/run_known_answer.py                         # Phase 7
uv run python scripts/make_report.py                              # Phase 8: reports/report.html
```

## Working on Switchboard at the same time

Switchboard is installed from GitHub, pinned to one commit in `pyproject.toml`. To test local Switchboard changes before pushing them:

```powershell
uv pip install -e ../ai-portfolio/core/switchboard
```

The next `uv sync` switches back to the pinned version.

## Layout

```
configs/           models.yaml (Switchboard format), roster.yaml (role + family)
data/              known_answer.jsonl (hand-written examples), mt_bench_manifest.json
docs/              SPEC.md
scripts/           run_*.py (experiments), label_pairs.py, make_report.py,
                   inspect_mt_bench.py (download), smoke_live.py (live check)
src/judge_the_judge/
  gateway.py         the only path to the models
  cache.py           SQLite response cache
  roster.py          who is a judge or candidate, and in which family
  schemas.py         Verdict, LLMResult
  mt_bench.py        MT-Bench loading and the dev / held-out split
  judge.py           judge prompt and verdict parsing
  experiment.py      runs judges over pairs in both orders, stores verdicts
  agreement.py       agreement, Cohen's kappa, question-level bootstrap
  position.py        position bias
  verbosity.py       padding templates, verbosity bias
  candidates.py      candidate answers
  self_preference.py self / family gaps, checks against human labels
  human_labels.py    human labels on candidate answer pairs
  known_answer.py    known-answer examples
  report.py          the HTML report
tests/
```

MT-Bench questions and human judgments are by LMSYS ([FastChat](https://github.com/lm-sys/FastChat), [mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments), CC-BY-4.0).
