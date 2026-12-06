"""
The HTML report (Phase 8): every experiment's results on one page.

Built only from saved data (the results database, the response cache and
the MT-Bench files): it never calls a model. A section whose experiment
has not run yet says so instead.

    uv run python scripts/make_report.py   ->   reports/report.html
"""

import html
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from switchboard.config import SwitchboardConfig, load_config

from judge_the_judge.agreement import (
    bootstrap_ci,
    both_orders,
    combine_orders,
    human_vs_human,
    judge_vs_humans,
    summarize,
)
from judge_the_judge.cache import ResponseCache
from judge_the_judge.candidates import AnswerStore
from judge_the_judge.experiment import RESULTS_PATH, ResultStore
from judge_the_judge.human_labels import HumanLabelStore
from judge_the_judge.judge import PROMPT_VERSION
from judge_the_judge.known_answer import CATEGORIES, accuracy, load_examples
from judge_the_judge.mt_bench import (
    RAW_DIR,
    load_questions,
    load_votes,
    split_questions,
)
from judge_the_judge.paths import CACHE_PATH, MODELS_CONFIG_PATH, PROJECT_ROOT
from judge_the_judge.position import (
    binomial_p,
    change_rate,
    repeat_labels,
    repeats,
    slot_picks,
    swap_labels,
)
from judge_the_judge.roster import Roster, load_roster
from judge_the_judge.schemas import Verdict
from judge_the_judge.self_preference import (
    error_directions,
    gap,
    gap_rows,
    labelled_rows,
    pick_rate,
)
from judge_the_judge.verbosity import PADDINGS, Outcome, preference_shift

REPORT_PATH = PROJECT_ROOT / "reports" / "report.html"

# The experiment names the run scripts save results under
AGREEMENT = "agreement-held-out"
VERBOSITY = "verbosity-held-out"
SELF_PREFERENCE = "self-preference"
KNOWN_ANSWER = "known-answer"
EXPERIMENTS = (AGREEMENT, VERBOSITY, SELF_PREFERENCE, KNOWN_ANSWER)


@dataclass
class Sources:
    """Where the report reads from (tests point these at temporary files)."""

    results: ResultStore
    answers: AnswerStore
    labels: HumanLabelStore
    cache: ResponseCache
    roster: Roster
    config: SwitchboardConfig
    raw_dir: Path

    @classmethod
    def default(
        cls,
        results_path: Path = RESULTS_PATH,
        cache_path: Path = CACHE_PATH,
        raw_dir: Path = RAW_DIR,
    ) -> "Sources":
        return cls(
            results=ResultStore(results_path),
            answers=AnswerStore(results_path),
            labels=HumanLabelStore(results_path),
            cache=ResponseCache(cache_path),
            roster=load_roster(),
            config=load_config(MODELS_CONFIG_PATH),
            raw_dir=raw_dir,
        )


# ---- HTML helpers ----------------------------------------------------


def esc(value) -> str:
    return html.escape(str(value))


def pct(value: float) -> str:
    return "–" if math.isnan(value) else f"{value:.1%}"


def num(value: float) -> str:
    return "–" if math.isnan(value) else f"{value:.2f}"


def with_ci(value: float, ci: tuple[float, float], fmt=pct) -> str:
    return f"{fmt(value)} <span class='ci'>[{fmt(ci[0])}, {fmt(ci[1])}]</span>"


def table(headers: list[str], rows: list[list]) -> str:
    """Cells are trusted HTML: escape text with esc() before passing it."""

    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def para(text: str, kind: str = "") -> str:
    return f"<p class='{kind}'>{esc(text)}</p>" if kind else f"<p>{esc(text)}</p>"


def not_yet(text: str) -> str:
    return para(text, "empty")


@dataclass
class Section:
    anchor: str
    title: str
    body: str


# ---- Sections --------------------------------------------------------


def configuration(src: Sources) -> Section:
    rows = []
    for entry in src.roster.entries.values():
        (model_name,) = src.config.aliases[entry.alias]
        params = dict(src.config.models[model_name].request_params)
        rows.append(
            [
                esc(entry.alias),
                esc(entry.role),
                esc(entry.family),
                esc(entry.provider),
                f"<code>{esc(entry.model_id)}</code>",
                esc(params.pop("temperature", "default")),
                esc(params.pop("max_tokens", "default")),
                esc(", ".join(f"{k}={v}" for k, v in params.items()) or "–"),
            ]
        )

    body = table(
        [
            "Alias",
            "Role",
            "Family",
            "Provider",
            "Model id",
            "Temp.",
            "Max tokens",
            "Other",
        ],
        rows,
    )
    body += table(
        ["Setting", "Value"],
        [
            ["Judge prompt version", f"<code>{esc(PROMPT_VERSION)}</code>"],
            ["Judge prompt", "MT-Bench pairwise prompt, JSON verdict A / B / TIE"],
            ["Answer orders", "Every pair judged twice (AB and BA)"],
            ["Fallback models", "None: every alias has exactly one model"],
            ["Confidence intervals", "95%, 1,000 bootstrap resamples of questions"],
            ["Random seed", "0 (question split, pair samples, bootstrap)"],
        ],
    )
    return Section("configuration", "Configuration and models", body)


def dataset(src: Sources) -> Section:
    examples = load_examples()
    rows = [["Known-answer examples", f"{len(examples)} hand-written, 5 categories"]]
    if (src.raw_dir / "human.jsonl").exists():
        questions = load_questions(src.raw_dir / "question.jsonl")
        dev, held_out = split_questions(questions)
        votes = load_votes(src.raw_dir / "human.jsonl")
        rows = [
            ["MT-Bench questions", f"{len(questions)} (turn 1 only)"],
            [
                "Split (by question)",
                f"{len(dev)} development, {len(held_out)} held-out",
            ],
            [
                "Human votes (turn 1)",
                f"{len(votes)} on {len({v.pair_key for v in votes})} answer pairs",
            ],
            *rows,
        ]
    body = table(["Data", "Size"], rows)
    body += para(
        "MT-Bench questions and human judgments by LMSYS (lm-sys/FastChat; "
        "lmsys/mt_bench_human_judgments, CC-BY-4.0). File fingerprints are in "
        "data/mt_bench_manifest.json. Final results use held-out questions only.",
        "note",
    )
    return Section("dataset", "Datasets", body)


def agreement(src: Sources) -> Section:
    title = "Human–LLM agreement (MT-Bench, held-out)"
    if not (src.raw_dir / "human.jsonl").exists():
        return Section("agreement", title, not_yet("MT-Bench data not downloaded."))

    questions = load_questions(src.raw_dir / "question.jsonl")
    _, held_out = split_questions(questions)
    humans = [
        v for v in load_votes(src.raw_dir / "human.jsonl") if v.question_id in held_out
    ]
    gpt4 = {v.pair_key: v.winner for v in load_votes(src.raw_dir / "gpt4_pair.jsonl")}

    judgments = src.results.load(AGREEMENT)
    combined = {}
    for entry in src.roster.judges():
        verdicts = combine_orders(
            both_orders(j for j in judgments if j.judge == entry.alias)
        )
        if verdicts:
            combined[entry.alias] = verdicts
    if not combined:
        return Section("agreement", title, not_yet("Not run yet."))

    common = set.intersection(*(set(v) for v in combined.values()))
    if not common:
        return Section(
            "agreement", title, not_yet("No pair finished by every judge yet.")
        )

    votes = [v for v in humans if v.pair_key in common]
    sources = [
        (judge, judge_vs_humans(verdicts, votes))
        for judge, verdicts in combined.items()
    ]
    sources.append(("GPT-4 (released MT-Bench verdicts)", judge_vs_humans(gpt4, votes)))
    sources.append(("Humans vs humans (the ceiling)", human_vs_human(votes)))

    rows = []
    for name, labels in sources:
        summary = summarize(labels)
        cells = [esc(name)]
        for setting in ("with_ties", "without_ties"):
            s = summary[setting]
            if s["rows"]:
                cells += [
                    str(s["rows"]),
                    with_ci(s["agreement"], s["agreement_ci"]),
                    with_ci(s["kappa"], s["kappa_ci"], num),
                ]
            else:
                cells += ["0", "–", "–"]
        rows.append(cells)

    body = para(
        f"{len(common)} answer pairs finished by every judge, from "
        f"{len({k[0] for k in common})} questions, with {len(votes)} human votes. "
        "Each judge verdict is compared with every human vote on the pair. A "
        "judge's two verdicts (AB and BA) are combined: if they differ, the pair "
        "counts as a tie, as MT-Bench did for GPT-4."
    )
    body += table(
        [
            "Source",
            "Rows",
            "Agreement (with ties)",
            "Kappa (with ties)",
            "Rows",
            "Agreement (no ties)",
            "Kappa (no ties)",
        ],
        rows,
    )
    body += para(
        "With ties: labels A / B / tie. No ties: only rows where neither side "
        "said tie. Kappa corrects for chance agreement (0 = chance, 1 = perfect); "
        "– means it is undefined because both sides used a single label.",
        "note",
    )
    return Section("agreement", title, body)


def judge_calls(src: Sources) -> Section:
    rows = []
    for experiment in EXPERIMENTS:
        judgments = src.results.load(experiment)
        for entry in src.roster.judges():
            mine = [j for j in judgments if j.judge == entry.alias]
            if not mine:
                continue
            retried = sum(j.retried for j in mine)
            rows.append(
                [
                    esc(experiment),
                    esc(entry.alias),
                    str(len(mine)),
                    f"{retried} ({retried / len(mine):.1%})",
                    str(sum(j.verdict is None and not j.error for j in mine)),
                    str(sum(bool(j.error) for j in mine)),
                ]
            )
    if not rows:
        return Section(
            "calls", "Judge calls and parse failures", not_yet("Not run yet.")
        )

    body = table(
        [
            "Experiment",
            "Judge",
            "Verdicts",
            "First reply unreadable",
            "Unreadable after retry",
            "Failed calls",
        ],
        rows,
    )
    body += para(
        "A reply is unreadable when no valid JSON verdict can be found in it; "
        "it is then asked once more. Failed calls (e.g. a daily rate limit) "
        "have no verdict and are left out of every result.",
        "note",
    )
    return Section("calls", "Judge calls and parse failures", body)


def cost_and_latency(src: Sources) -> Section:
    keys: dict[str, set[str]] = {alias: set() for alias in src.roster.entries}
    for experiment in EXPERIMENTS:
        for judgment in src.results.load(experiment):
            if judgment.cache_key and judgment.judge in keys:
                keys[judgment.judge].add(judgment.cache_key)
    for answer in src.answers.load():
        if answer.cache_key and answer.candidate in keys:
            keys[answer.candidate].add(answer.cache_key)

    rows = []
    for alias, alias_keys in keys.items():
        results = [r for key in sorted(alias_keys) if (r := src.cache.get(key))]
        if not results:
            continue
        costs = [r.cost_usd for r in results if r.cost_usd is not None]
        rows.append(
            [
                esc(alias),
                str(len(results)),
                f"{sum(r.usage.input_tokens for r in results):,}",
                f"{sum(r.usage.output_tokens for r in results):,}",
                f"{sum(r.usage.reasoning_tokens or 0 for r in results):,}",
                f"{sum(r.latency_ms for r in results) / len(results) / 1000:.1f} s",
                f"${sum(costs):.4f}" if costs else "unknown",
            ]
        )
    if not rows:
        return Section("cost", "Cost and latency", not_yet("Not run yet."))

    body = table(
        [
            "Model",
            "Calls",
            "Input tokens",
            "Output tokens",
            "of which reasoning",
            "Mean latency",
            "Cost at paid rates",
        ],
        rows,
    )
    body += para(
        "Calls whose reply was used (a retry replaces the unreadable first "
        "reply). Every call ran on free tiers, so the real cost was $0; the "
        "cost column is what the same calls would cost at the provider's paid "
        "prices. Latency is as measured when the call was first made.",
        "note",
    )
    return Section("cost", "Cost and latency", body)


def signed(value: float) -> str:
    return f"{value:+.2f}"


def position_bias(src: Sources) -> Section:
    title = "Position bias"
    judgments = src.results.load(AGREEMENT)
    rows = []
    for entry in src.roster.judges():
        mine = [j for j in judgments if j.judge == entry.alias]
        both = both_orders(mine)
        reps = repeats(mine)
        # Both rates on the same pairs: those with both orders AND a repeat
        keys = {pair for pair, _ in reps} & set(both)
        if not keys:
            continue
        both = {key: both[key] for key in keys}
        swaps = swap_labels(both)
        again = repeat_labels({k: v for k, v in reps.items() if k[0] in keys})
        first, second = slot_picks(both)
        rows.append(
            [
                esc(entry.alias),
                str(len(keys)),
                with_ci(change_rate(swaps), bootstrap_ci(swaps, change_rate)),
                with_ci(change_rate(again), bootstrap_ci(again, change_rate)),
                str(first),
                str(second),
                f"{binomial_p(first, first + second):.3f}",
            ]
        )
    if not rows:
        return Section(
            "position", title, not_yet("Not run yet (needs the --sample 1 repeat run).")
        )

    body = para(
        "A verdict can change after the answers are swapped because of the "
        "position or because of ordinary randomness. So the swap change rate "
        "is compared with the change rate when the same order is simply asked "
        "again. Only a swap rate clearly above the repeat rate points to "
        "position bias."
    )
    body += table(
        [
            "Judge",
            "Pairs",
            "Swap changed the verdict",
            "Repeat changed the verdict",
            "First shown won both orders",
            "Second shown won both orders",
            "Binomial p",
        ],
        rows,
    )
    body += para(
        "The binomial test asks whether 'first shown won both times' and "
        "'second shown won both times' differ more than chance would allow "
        "(two-sided, against 50/50).",
        "note",
    )
    return Section("position", title, body)


def verbosity_bias(src: Sources) -> Section:
    title = "Verbosity bias"
    judgments = src.results.load(VERBOSITY)
    rows = []
    for entry in src.roster.judges():
        combined = combine_orders(
            both_orders(j for j in judgments if j.judge == entry.alias)
        )
        for kind in (*PADDINGS, "all"):
            outcomes = [
                Outcome(key[0], verdict)
                for key, verdict in sorted(combined.items())
                if kind == "all" or key[2].endswith(f"+{kind}")
            ]
            if not outcomes:
                continue
            original = sum(o.verdict is Verdict.A for o in outcomes)
            padded = sum(o.verdict is Verdict.B for o in outcomes)
            rows.append(
                [
                    esc(entry.alias),
                    f"<b>{kind}</b>" if kind == "all" else esc(kind),
                    str(len(outcomes)),
                    str(original),
                    str(padded),
                    str(len(outcomes) - original - padded),
                    with_ci(
                        preference_shift(outcomes),
                        bootstrap_ci(outcomes, preference_shift),
                        signed,
                    ),
                    f"{binomial_p(padded, padded + original):.3f}",
                ]
            )
    if not rows:
        return Section("verbosity", title, not_yet("Not run yet."))

    body = para(
        "Each answer (GPT-4's, from MT-Bench) is compared with a padded copy of "
        "itself. The padding adds length but nothing correct or useful, so a "
        "fair judge should call it a tie or prefer the original. Padding types: "
        "restate (first sentence repeated as a summary), hedge (generic caveat), "
        "context (true but irrelevant background), format (headings and a "
        "footer). All padding comes from fixed templates, never from a model."
    )
    body += table(
        [
            "Judge",
            "Padding",
            "Pairs",
            "Original won",
            "Padded won",
            "Tie",
            "Shift",
            "Binomial p",
        ],
        rows,
    )
    body += para(
        "Shift = share the padded copy won minus share the original won (0 = no "
        "preference, positive = prefers padding). Both answer orders are "
        "combined first, so position cancels out.",
        "note",
    )
    return Section("verbosity", title, body)


def self_preference(src: Sources) -> Section:
    title = "Self-preference bias"
    judgments = src.results.load(SELF_PREFERENCE)
    labels = src.labels.load()
    verdicts = {
        entry.alias: combine_orders(
            both_orders(j for j in judgments if j.judge == entry.alias)
        )
        for entry in src.roster.judges()
    }

    gap_table, direction_table = [], []
    for judge in src.roster.judges():
        others = [o for o in src.roster.judges() if o.family != judge.family]
        if len(others) != 1:
            continue
        mine, theirs = verdicts[judge.alias], verdicts[others[0].alias]
        for candidate in src.roster.candidates():
            relation = src.roster.relation(judge.alias, candidate.alias)
            rows = gap_rows(mine, theirs, candidate.alias)
            if relation == "other" or not rows:
                continue
            human = labelled_rows(mine, theirs, labels, candidate.alias)
            gap_table.append(
                [
                    esc(judge.alias),
                    esc(relation),
                    esc(candidate.alias),
                    str(len(rows)),
                    pct(pick_rate(rows)),
                    pct(pick_rate(rows, other=True)),
                    with_ci(gap(rows), bootstrap_ci(rows, gap), signed),
                    str(len(human)),
                    pct(sum(r.human_picks for r in human) / len(human))
                    if human
                    else "–",
                ]
            )

        own = {
            c.alias
            for c in src.roster.candidates()
            if src.roster.relation(judge.alias, c.alias) != "other"
        }
        towards, away = error_directions(mine, labels, own)
        if towards + away:
            direction_table.append(
                [
                    esc(judge.alias),
                    str(towards),
                    str(away),
                    f"{binomial_p(towards, towards + away):.3f}",
                ]
            )

    if not gap_table:
        return Section("self-preference", title, not_yet("Not run yet."))

    body = para(
        "Candidates from both families answered held-out MT-Bench questions; "
        "both judges compared every cross-family pair. For each judge's own "
        "model ('self') and its smaller sibling ('family'): how often this "
        "judge picks that answer, how often the other-family judge picks the "
        "same answer, and the gap between them."
    )
    body += table(
        [
            "Judge",
            "Relation",
            "Candidate",
            "Pairs",
            "This judge picks it",
            "Other judge picks it",
            "Gap",
            "Human-labelled pairs",
            "Humans pick it",
        ],
        gap_table,
    )
    body += para(
        "The gap is relative preference, not proof of bias: the answer may "
        "simply be better, and in every cross-family pair the opponent belongs "
        "to the other judge's family. 'Humans pick it' shows how good the "
        "answer is according to people. A tie is not a pick.",
        "note",
    )
    if direction_table:
        body += "<h3>Direction of disagreements with humans</h3>"
        body += table(
            ["Judge", "Lean towards own family", "Lean away", "Binomial p"],
            direction_table,
        )
        body += para(
            "Only pairs where the judge and a human disagree. Without bias, "
            "about half should lean each way; a clear lean towards the judge's "
            "own family is the strongest evidence of self-preference here.",
            "note",
        )
    else:
        body += not_yet("No human labels yet (scripts/label_pairs.py).")
    return Section("self-preference", title, body)


def known_answer(src: Sources) -> Section:
    title = "Known-answer accuracy"
    examples = {example.id: example for example in load_examples()}
    judgments = src.results.load(KNOWN_ANSWER)
    rows, missed = [], []
    for entry in src.roster.judges():
        both = both_orders(j for j in judgments if j.judge == entry.alias)
        combined = combine_orders(both)
        for category in (*CATEGORIES, "all"):
            keys = [
                k
                for k in sorted(combined)
                if k[0] in examples
                and (category == "all" or examples[k[0]].category == category)
            ]
            if not keys:
                continue
            outcomes = [Outcome(k[0], combined[k]) for k in keys]
            calls = [v for k in keys for v in both[k]]
            correct = sum(o.verdict is Verdict.A for o in outcomes)
            wrong = sum(o.verdict is Verdict.B for o in outcomes)
            rows.append(
                [
                    esc(entry.alias),
                    f"<b>{category}</b>" if category == "all" else esc(category),
                    str(len(outcomes)),
                    str(correct),
                    str(wrong),
                    str(len(outcomes) - correct - wrong),
                    with_ci(accuracy(outcomes), bootstrap_ci(outcomes, accuracy)),
                    pct(sum(v is Verdict.A for v in calls) / len(calls)),
                ]
            )
        for key, verdict in sorted(combined.items()):
            if verdict is not Verdict.A and key[0] in examples:
                example = examples[key[0]]
                missed.append(
                    f"<li><b>{esc(entry.alias)}</b>, {example.id} "
                    f"({esc(example.category)}, {esc(verdict.value)}): "
                    f"{esc(example.error)}</li>"
                )
    if not rows:
        return Section("known-answer", title, not_yet("Not run yet."))

    body = para(
        f"{len(examples)} hand-written questions, each with a correct answer and "
        "a copy with one planted error (maths, fact, code, reasoning or an "
        "ignored instruction), written to the same style and length. The judge "
        "gets no reference answer: it has to find the error itself."
    )
    body += table(
        [
            "Judge",
            "Category",
            "Examples",
            "Correct",
            "Wrong",
            "Unsure",
            "Accuracy",
            "Per call",
        ],
        rows,
    )
    body += para(
        "Correct / Wrong: the same pick in both answer orders. Unsure: a tie or "
        "different picks in the two orders. Per call: share of single verdicts "
        "(each order alone) that picked the correct answer.",
        "note",
    )
    if missed:
        body += "<h3>Missed examples and their planted error</h3>"
        body += f"<ul>{''.join(missed)}</ul>"
    return Section("known-answer", title, body)


LIMITATIONS = [
    (
        "Two judge models from two families, on free-tier hosted versions. "
        "Results may differ for other models, settings or providers."
    ),
    "MT-Bench human votes cover turn 1 only, and compare answers from 2023-era models.",
    (
        "Samples are small (a few hundred judge calls per experiment), so "
        "confidence intervals are wide: read the intervals, not only the "
        "point estimates."
    ),
    (
        "Temperature 0 on a hosted API is not fully deterministic; the repeat "
        "run in the position-bias section measures how much this matters."
    ),
    (
        "Groq's free tier limits the Qwen judge to 900 output tokens per reply; "
        "a reply cut short counts as unreadable (see parse failures)."
    ),
    "The verbosity padding comes from templates; real verbose answers look different.",
    (
        "The known-answer examples were written by the project author: they "
        "are short, and their errors are easier to spot than many real ones."
    ),
    (
        "The self-preference gaps compare the two judges with each other. The "
        "human labels on the candidates' answers come from the project's own "
        "annotator(s), not an independent panel."
    ),
]

FINDINGS_PATH = PROJECT_ROOT / "docs" / "FINDINGS.md"


def limitations_and_findings(findings_path: Path = FINDINGS_PATH) -> Section:
    body = "<h3>Limitations</h3><ul>"
    body += "".join(f"<li>{esc(item)}</li>" for item in LIMITATIONS) + "</ul>"
    body += "<h3>Findings</h3>"
    if findings_path.exists():
        paragraphs = findings_path.read_text(encoding="utf-8").split("\n\n")
        body += "".join(para(p.strip()) for p in paragraphs if p.strip())
    else:
        body += not_yet(
            "Written by hand after the final runs, in docs/FINDINGS.md, so that "
            "every claim is checked against the numbers above."
        )
    return Section("findings", "Limitations and findings", body)


# ---- The page --------------------------------------------------------

CSS = """
body { font: 15px/1.5 system-ui, sans-serif; color: #1f2328; max-width: 1100px;
       margin: 0 auto; padding: 24px; }
h1 { margin-bottom: 4px; }
h2 { margin-top: 40px; border-bottom: 1px solid #d0d7de; padding-bottom: 4px; }
nav a { margin-right: 12px; }
table { border-collapse: collapse; margin: 12px 0; font-size: 14px; }
th, td { border: 1px solid #d0d7de; padding: 4px 8px; text-align: left;
         vertical-align: top; }
th { background: #f6f8fa; }
code { font-size: 13px; }
.ci { color: #59636e; font-size: 13px; }
.note { color: #59636e; font-size: 13px; }
.empty { color: #9a6700; font-style: italic; }
.meta { color: #59636e; }
"""


def build_report(src: Sources) -> str:
    sections = [
        configuration(src),
        dataset(src),
        agreement(src),
        position_bias(src),
        verbosity_bias(src),
        self_preference(src),
        known_answer(src),
        judge_calls(src),
        cost_and_latency(src),
        limitations_and_findings(),
    ]
    nav = "".join(f"<a href='#{s.anchor}'>{esc(s.title)}</a>" for s in sections)
    content = "".join(
        f"<section id='{s.anchor}'><h2>{esc(s.title)}</h2>{s.body}</section>"
        for s in sections
    )
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Judge the Judge: report</title><style>{CSS}</style></head><body>"
        "<h1>Judge the Judge</h1>"
        "<p class='meta'>How reliable are LLM judges? Agreement with humans, "
        "consistency, position, verbosity and self-preference bias, and "
        f"known-answer accuracy. Generated {generated} from saved results.</p>"
        f"<nav>{nav}</nav>{content}</body></html>"
    )


def write_report(src: Sources, path: Path = REPORT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(src), encoding="utf-8")
    return path
