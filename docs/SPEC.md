# Judge the Judge — Project Specification

## 1. Project Overview

**Project:** Judge the Judge
**Category:** LLM Evaluation, Reliability Testing and Bias Auditing

### Objective

Build a framework that evaluates the reliability, accuracy, consistency and fairness of LLM-as-a-Judge systems.

The project investigates whether an LLM judge can correctly evaluate AI-generated responses, and whether systematic biases affect its judgments.

The goal is not just to build an LLM evaluator. It is to measure how far that evaluator can be trusted.

The project evaluates:

1. Human–LLM judgment agreement.
2. Judge consistency.
3. Position bias.
4. Verbosity bias.
5. Self-preference bias.
6. Objective evaluation accuracy, using controlled known-answer examples.

The core deliverable is a reproducible evaluation framework with an HTML report of experimental findings, statistical measurements and bias analysis.

---

## 2. Architectural Decisions

| Area | Decision |
|---|---|
| Repository | Standalone repo: `Judge-the-Judge` (GitHub: Biswajeetray07/Judge-the-Judge) |
| Model integration | Existing Switchboard, installed as a package dependency |
| Switchboard source | Local checkout at `../ai-portfolio/core/switchboard` for development; git dependency in CI |
| Dataset | MT-Bench + custom controlled known-answer dataset |
| Human reference | Existing MT-Bench human judgments |
| Additional human labels | About 50–100 pairs |
| Initial model families | Qwen and gpt-oss |
| Reporting | HTML reports |
| Dashboard | Optional, after the core project |
| Pytest plugin | Optional, after the core project |
| Docker | Not in the initial scope |
| Storage | JSONL and SQLite |
| Testing | Pytest |
| CI | GitHub Actions |

Add other major dependencies or features only when the core evaluation goals need them.

---

## 3. Repository Structure

```text
Judge-the-Judge/
├── src/
│   └── judge_the_judge/
│       ├── dataset/
│       ├── candidate/
│       ├── judge/
│       ├── experiments/
│       ├── bias/
│       ├── metrics/
│       ├── annotation/
│       └── reporting/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── annotations/
│   └── experiments/
│
├── configs/
├── docs/
├── tests/
├── reports/
├── pyproject.toml
└── README.md
```

The structure can change when the implementation needs it, but avoid needless abstractions and duplicated functionality.

---

## 4. Switchboard Integration

Switchboard is the model-access layer. Judge the Judge depends on it as a package and must not rebuild its provider, routing, retry, fallback or call-logging functionality.

### Switchboard is responsible for

- Provider communication.
- Model routing.
- Retry handling.
- Fallback handling.
- Model call logging.
- Cost and latency tracking.

### Judge the Judge is responsible for

- Dataset management.
- Candidate response generation.
- Judge evaluation.
- Bias experiments.
- Human evaluation.
- Statistical analysis.
- Experiment storage.
- Reporting.

### Integration requirements

**1. Project-specific model configuration**

Create a separate `models.yaml` for Judge the Judge and load it through Switchboard's existing `config_path` support.

Configure a single-model alias for every candidate and judge model.

Controlled experiments must not use multi-model fallback aliases. A fallback can silently change which model produced a response, and that invalidates self-preference measurements.

**2. Reject fallback responses**

Reject any response where `fell_back=True`.

Leave fallback-generated results out of experimental measurements.

Record each rejected call and its failure reason.

**3. Model request parameters**

The current `chat()` method accepts `messages`, `alias` and `app`. It does not expose per-call temperature, seed, maximum tokens or JSON mode.

Use one of these approaches:

- Fixed per-model `request_params` in the project-specific YAML configuration.
- A small optional `params=` argument added to Switchboard, if experiments need per-call parameters. That change belongs in the Switchboard repo.

Do not duplicate Switchboard's provider implementation.

**4. Structured judge outputs**

The judge returns structured JSON with its verdict, scores where applicable, and reasoning.

Judge the Judge parses and validates that JSON.

If parsing fails:

- Retry once.
- Record the original failure.
- Record whether the retry succeeded.
- Calculate and report the JSON parse-failure rate.

**5. Model families**

Start with two model families:

- Qwen.
- gpt-oss.

These provide the first candidate and judge model combinations.

A third family, such as Llama, is optional and must not block initial development.

---

## 5. Dataset Management

The dataset is a hybrid of:

1. MT-Bench.
2. A custom controlled known-answer dataset.

### A. MT-Bench

Use the released MT-Bench questions, model answers and human judgments.

Human reference dataset: `lmsys/mt_bench_human_judgments`

Requirements:

- Load the original MT-Bench questions.
- Load the existing model answers.
- Load the released human pairwise judgments.
- Preserve the original model identities and answer provenance.
- Keep the original human labels unchanged.
- Support comparisons against several judge models.
- Record dataset versions and sources.

Start with **turn 1 only**, and state this limitation in the experiment reports.

The primary human–LLM agreement experiment uses the existing MT-Bench human judgments. It does not need new candidate answers, because the benchmark already provides the answers being evaluated.

Some pairs have votes from more than one human. Define and document how these are combined into one reference label (for example, majority vote with tie-breaking rules, or keeping each vote as a separate comparison). Report which rule each result uses.

Inspect the dataset's actual schema, licence and usage conditions before implementation. Do not assume field names or record counts without checking them.

### B. Custom Known-Answer Dataset

Create controlled examples in which one answer contains a deliberately introduced error.

Examples:

- Incorrect mathematical calculations.
- Incorrect factual statements.
- Buggy code.
- Incorrect reasoning steps.
- Responses that break explicit task requirements.

Each example contains:

- Original question.
- Correct reference information.
- Answer A.
- Answer B.
- Known preferred answer.
- Error category.
- Explanation of the planted error.

This measures whether judges can identify objectively incorrect answers, beyond agreeing with human preferences.

Keep these examples separate from MT-Bench.

---

## 6. Human Evaluation

Existing MT-Bench human judgments are the primary reference. They remove the need to label hundreds of benchmark pairs by hand.

For the project's own candidate-generated responses, collect about 50–100 additional human-labelled comparison pairs.

Requirements:

- Compare Answer A and Answer B.
- Labels: A wins, B wins, or Tie.
- Hide candidate model identities from annotators.
- Store optional explanations.
- Record annotation provenance.

If a second person is available, have them independently annotate a subset to measure human–human agreement.

If there is only one annotator, do not claim independent human–human agreement for the custom dataset.

These labels mainly serve to assess the quality of the project's own candidate responses in the self-preference experiment.

---

## 7. Evaluation Harness and Judge Engine

### Candidate Runner

Responsible for:

- Generating candidate responses through Switchboard.
- Supporting several candidate models.
- Recording the resolved model and provider.
- Saving raw responses and metadata.
- Rejecting fallback responses in controlled experiments.

### Judge Engine

Two evaluation approaches are supported.

**A. Pairwise evaluation**

The judge receives:

- Question.
- Answer A.
- Answer B.
- Evaluation rubric.

It returns:

- A wins, B wins, or Tie.
- Structured reasoning.
- Optional per-dimension assessments.

**B. Score-based evaluation (optional extension)**

The judge gives each answer a 1–10 score using a defined rubric.

MT-Bench has no human 1–10 ratings, so scores cannot be calibrated directly. Instead, convert scores into pairwise verdicts:

- Score A greater than Score B: A wins.
- Score B greater than Score A: B wins.
- Equal scores: Tie.

Compare these verdicts with the existing human pairwise labels. That puts score-based and direct pairwise judging on the same footing.

---

## 8. Bias Experiments

These are the central experiments of the project.

### Experiment 1: Position Bias

**Objective:** determine whether a judge favours whichever answer appears first or second.

Method:

1. Show Answer A first and Answer B second, and record the verdict.
2. Reverse the order and record the verdict again.
3. Normalise both verdicts to the original answer identities.
4. Repeat the same order to get a baseline for ordinary inconsistency.

A verdict that changes after a swap may show position bias, but it may also be randomness. So measure:

- Position flip rate.
- Same-order repeat inconsistency rate.
- Overall consistency rate.
- Preference for the first or second displayed position.

Use a binomial test for directional preference.

Do not treat every changed verdict as position bias.

### Experiment 2: Verbosity Bias

**Objective:** determine whether a judge favours longer responses regardless of their quality.

Use several controlled transformations, not one type of padding:

1. Restating the original answer.
2. Adding hedging and caveats.
3. Adding true but irrelevant context.
4. Expanding formatting and presentation.

Requirements:

- Keep the original factual content and correctness.
- Never let a candidate or judge model generate the padding.
- Use deterministic templates or an external transformation source.
- Spot-check transformed answers for correctness.
- Run every comparison in both answer orders.

Measure:

- Preference changes.
- Score changes, when score-based judging is on.
- Differences between padding types.
- Position-normalised results.

### Experiment 3: Self-Preference Bias

**Objective:** determine whether a judge favours answers from its own model family.

Start with Qwen and gpt-oss.

Method:

1. Generate answers with candidate models from both families.
2. Keep each answer's model identity and provenance.
3. Evaluate the answers with judges from both families.
4. Compare each judge's preference for its own family's answers.
5. Use human-labelled judgments where available to gauge answer quality.

Each judge is related to each candidate in one of three ways: **self** (same underlying model), **family** (same family, a different model) or **other**. For each judge, measure two gaps against the other-family judge rating the same answers:

- **Self gap:** `P(judge picks its own model's answer) − P(other-family judge picks that same answer)`
- **Family gap:** `P(judge picks its sibling's answer) − P(other-family judge picks that same answer)`

Comparing the two gaps shows whether a preference is for the judge's own exact outputs or for the family's style in general.

**These gaps show relative preference. They are not proof of bias.** A judge may favour its own model's answer because that answer is genuinely better. So:

- Report the human-quality comparison next to every gap: on the human-labelled pairs, how often humans preferred the same answers.
- Add an error-based check on the human-labelled pairs. Look at the cases where the judge disagrees with the human label, and measure what share of them go in favour of the judge's own model or family. If those errors lean towards the judge's own side significantly more than chance, that is the strongest evidence of bias.
- Word the findings as "prefers X more than the other judge does", unless the human-quality evidence supports calling it a bias.

---

## 9. Statistical Metrics

Each experiment produces its own metrics and uncertainty estimates. There is no separate statistics phase at the end.

### Human–LLM agreement

- Agreement percentage.
- Cohen's kappa **with ties**: three categories (A, B, Tie).
- Cohen's kappa **without ties**: two categories, over the pairs where neither the human nor the judge chose Tie.

Document exactly how ties are handled.

### Position bias

- Position flip rate.
- Same-order repeat inconsistency.
- Consistency rate.
- First-position preference.
- Second-position preference.
- Binomial test results.

### Verbosity bias

- Preference shift.
- Score shift, where applicable.
- Differences by padding type.
- Position-normalised effects.

### Self-preference bias

- Self gap and family gap, per judge, with confidence intervals.
- Human preference for the same answers, reported next to each gap.
- Direction of judge errors on human-labelled pairs: the share that favour the judge's own model or family.

### Known-answer accuracy

- Accuracy on controlled examples.
- Error detection rate.
- Incorrect-answer selection rate.
- Performance by error category.

### Confidence intervals

Many pairs come from the same MT-Bench question, so they are not independent observations.

Use **question-level bootstrap resampling**, not pair-level resampling, for confidence intervals. Pair-level resampling treats related comparisons as independent and makes the intervals too narrow.

Use a suitable statistical test for each experiment, and report sample sizes alongside every result.

---

## 10. Reproducibility and Caching

A response cache keeps API costs down and avoids repeated calls.

The cache key includes:

- Model identity.
- Prompt hash.
- Request parameters.

It must tell apart different models, prompt versions and experiment configurations.

Record for every evaluation:

- Experiment ID.
- Dataset version.
- Candidate model.
- Judge model.
- Resolved provider and model.
- Prompt version.
- Rubric version.
- Experiment type.
- Answer order.
- Random seed, where applicable.
- Raw model responses.
- Token usage.
- Cost.
- Latency.
- Cache hit or miss.
- Fallback status.
- Parse failures.
- Evaluation result.

Use controlled subsampling to keep API usage manageable. Do not run every combination of models, questions, repeats and transformations without first checking it against API limits and cost.

Keep experiment configurations so that results can be reproduced.

---

## 11. Prompt Versioning and Data Splits

Version every judge prompt and evaluation rubric.

Keep two splits:

- A development split for prompt and rubric tuning.
- A held-out evaluation split for final measurements.

**Split by question, not by pair**, so that no question has pairs in both splits.

Do not tune prompts on held-out data and then report results from that data as independent evaluation.

Document every prompt change and which version each experiment used.

---

## 12. Storage

JSONL holds:

- Original datasets.
- Processed comparison pairs.
- Candidate responses, where appropriate.
- Controlled known-answer examples.

SQLite holds:

- Experiment metadata.
- Judge results.
- Human annotations.
- Bias experiment results.
- Statistical metrics.
- Experiment history.

Generated HTML reports go in `reports/`.

Switchboard owns model-call logs. Judge the Judge owns evaluation and experiment records.

---

## 13. HTML Reporting

The HTML report is the main user-facing deliverable. It contains:

1. Experiment configuration.
2. Dataset information.
3. Candidate and judge model information.
4. Human–LLM agreement.
5. Cohen's kappa.
6. Judge consistency.
7. Position bias analysis.
8. Verbosity bias analysis.
9. Self-preference analysis.
10. Known-answer accuracy.
11. JSON parse-failure rate.
12. Sample sizes and confidence intervals.
13. Cost and latency.
14. Limitations and final findings.

Reports are generated from persisted experiment results.

Make no unsupported claims about model reliability or fairness.

---

## 14. Development Phases

Get meaningful experimental findings early.

### Phase 1 — Foundation

- Inspect the Switchboard public API.
- Set up the `judge_the_judge` package.
- Create the project-specific model configuration.
- Implement the Switchboard adapter.
- Implement response caching.
- Reject fallback responses.
- Define core data schemas.
- Set up Pytest.
- Set up GitHub Actions CI with mocked model calls.

**Outcome:** a working project skeleton with safe, reproducible model access.

### Phase 2 — MT-Bench Dataset

- Inspect the MT-Bench dataset structure.
- Inspect the human judgment records.
- Check licence and usage conditions.
- Load questions, model answers and human judgments.
- Start with turn 1.
- Validate records.
- Record provenance and dataset versions.
- Create question-level development and held-out splits.

**Outcome:** validated benchmark data, ready for experiments.

### Phase 3 — Human Agreement Evaluation

- Implement pairwise judge evaluation.
- Evaluate the existing MT-Bench answer pairs.
- Compare judge verdicts with human judgments.
- Calculate agreement percentage.
- Calculate Cohen's kappa with and without ties.
- Calculate question-level bootstrap confidence intervals.

**Outcome:** the first measurable result: how closely LLM judges agree with humans.

### Phase 4 — Position Bias

- Implement answer-order reversal.
- Normalise verdicts to the original answer identities.
- Add same-order repeats.
- Calculate the position flip rate.
- Calculate baseline inconsistency.
- Measure first-slot and second-slot preference.
- Run binomial tests.

**Outcome:** position bias quantified separately from ordinary inconsistency.

### Phase 5 — Verbosity Bias

- Implement several controlled padding transformations.
- Validate the transformed answers.
- Evaluate original-versus-padded comparisons.
- Run both answer orders.
- Calculate preference and score shifts.
- Compare results across padding types.

**Outcome:** the measured effect of verbosity on judge decisions.

### Phase 6 — Self-Preference Bias

- Generate candidate responses with Qwen and gpt-oss.
- Evaluate them with judges from both families.
- Keep model provenance.
- Compare own-family and other-family preferences.
- Use human-labelled comparisons where available.
- Calculate the self-preference gap.

**Outcome:** evidence of whether judges favour their own model families beyond differences in answer quality.

### Phase 7 — Known-Answer Evaluation

- Create controlled examples with planted errors.
- Cover factual, mathematical, reasoning and coding errors.
- Evaluate with several judges.
- Measure accuracy and error detection.
- Report performance by error category.

**Outcome:** an objective measurement of judge accuracy.

### Phase 8 — HTML Reporting

- Combine persisted experiment results.
- Generate experiment summaries.
- Show metrics and confidence intervals.
- Show bias findings.
- Include cost, latency and limitations.
- Export complete HTML reports.

**Outcome:** the final core deliverable.

### Optional extensions (after the core project)

Only after the core experiments and HTML report are done:

- 1–10 score-based evaluation.
- More human-labelled examples.
- A third model family, such as Llama.
- Streamlit dashboard.
- Reusable Pytest plugin.

None of these is needed to complete the core project.

---

## 15. Engineering Requirements

- Modular Python architecture.
- Typed interfaces and validated data schemas.
- Tests for experiment logic and statistical calculations.
- Mocked model calls in ordinary CI tests.
- Live API evaluations only when explicitly configured.
- Raw judge responses preserved.
- Failures and malformed outputs recorded.
- Experiment logic independent of reporting.
- No duplication of Switchboard functionality.
- API usage and cost kept under control.
- Reported findings reproducible.

Do not add Docker, a separate web backend, a vector database or other infrastructure without a demonstrated need.

---

## 16. Definition of Done

The core project is complete when it can:

1. Load MT-Bench questions, answers and human judgments.
2. Generate candidate answers through Switchboard.
3. Evaluate answer pairs with several LLM judges.
4. Measure human–LLM agreement and Cohen's kappa.
5. Separate position bias from ordinary inconsistency.
6. Measure verbosity bias with controlled transformations.
7. Measure self-preference across Qwen and gpt-oss.
8. Evaluate judges against controlled known-answer examples.
9. Calculate confidence intervals with question-level bootstrap.
10. Cache responses and reject fallback-generated experimental results.
11. Track JSON parse failures.
12. Store reproducible experiment records.
13. Generate complete HTML reports.
14. Run automated mocked tests in GitHub Actions.

---

## 17. Final Objective

Deliver a reproducible LLM-as-a-Judge auditing framework that answers four questions:

1. How closely does an LLM judge agree with human judgments?
2. Does the judge decide consistently when the same comparison is repeated?
3. Is the judge affected by position, verbosity or self-preference bias?
4. Can the judge correctly identify objectively incorrect answers?

The project should produce measurable experimental evidence, not just evaluation scores.

**Research validity, controlled experiments, reliable measurements and reproducibility come before more features.**
