"""
Phase 2, step 1: download MT-Bench and show what is actually in it.

Run by hand: uv run python scripts/inspect_mt_bench.py

Downloads into data/raw/mt_bench/ (gitignored for now):
- question.jsonl              the 80 MT-Bench questions (FastChat repo)
- <split>.jsonl               each split of lmsys/mt_bench_human_judgments
- dataset_card.md             the dataset's card, which states its licence

Then prints field names, a sample record and value counts, so the
loader can be written against the real schema instead of guesses.
Finally writes data/mt_bench_manifest.json (committed): sources,
licence and a fingerprint of each file, so results are tied to one
known data version.
No API key needed; files already downloaded are not fetched again.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date

from judge_the_judge.mt_bench import (
    DATA_FILES,
    MANIFEST_PATH,
    RAW_DIR,
    file_sha256,
)

QUESTIONS_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)
DATASET = "lmsys/mt_bench_human_judgments"
CARD_URL = f"https://huggingface.co/datasets/{DATASET}/raw/main/README.md"
# Hugging Face's dataset viewer API: serves rows as JSON, no extra library
API = "https://datasets-server.huggingface.co"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "judge-the-judge"})

    # 429 = "too many requests": wait longer each time, then try again
    for wait_seconds in (5, 15, 30, 60, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or wait_seconds is None:
                raise
            print(f"  rate limited, waiting {wait_seconds} s...")
            time.sleep(wait_seconds)


def fetch_api(endpoint: str, **params) -> dict:
    return json.loads(fetch(f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"))


def download_split(config: str, split: str) -> list[dict]:
    rows: list[dict] = []
    truncated = 0

    while True:
        page = fetch_api(
            "rows",
            dataset=DATASET,
            config=config,
            split=split,
            offset=len(rows),
            length=100,
        )
        for item in page["rows"]:
            truncated += bool(item.get("truncated_cells"))
            rows.append(item["row"])

        if not page["rows"] or len(rows) >= page["num_rows_total"]:
            break
        time.sleep(0.3)  # be polite to the API

    if truncated:
        print(f"WARNING: {truncated} rows in '{split}' had truncated cells")
    return rows


def write_jsonl(name: str, rows: list[dict]) -> None:
    # newline="\n": the same bytes on Windows and Linux
    with (RAW_DIR / name).open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def short(value, limit: int = 100):
    """A value cut down for printing."""
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def summarize(name: str, rows: list[dict]) -> None:
    print(f"\n===== {name}: {len(rows)} rows =====")

    print("\nFields (type of first value):")
    for field, value in rows[0].items():
        print(f"  {field}: {type(value).__name__}")

    print("\nFirst record:")
    for field, value in rows[0].items():
        print(f"  {field} = {short(value)}")

    print("\nValues per field (full counts if 25 or fewer distinct values):")
    for field in rows[0]:
        values = [json.dumps(row.get(field), sort_keys=True) for row in rows]
        counts = Counter(values)
        if len(counts) <= 25:
            print(f"  {field}: {dict(counts.most_common())}")
        else:
            print(f"  {field}: {len(counts)} distinct values")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Questions
    if not (RAW_DIR / "question.jsonl").exists():
        (RAW_DIR / "question.jsonl").write_bytes(fetch(QUESTIONS_URL))
    questions = [
        json.loads(line)
        for line in (RAW_DIR / "question.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    summarize("question.jsonl", questions)

    # 2. Dataset card (licence)
    card = fetch(CARD_URL).decode("utf-8")
    (RAW_DIR / "dataset_card.md").write_text(card, encoding="utf-8")
    print("\n===== dataset card: lines mentioning a licence =====")
    for line in card.splitlines():
        if "licen" in line.lower():
            print(f"  {line.strip()}")

    # 3. Human judgments: every split the dataset has
    splits = fetch_api("splits", dataset=DATASET)["splits"]
    print(f"\nSplits: {[(s['config'], s['split']) for s in splits]}")

    for entry in splits:
        path = RAW_DIR / f"{entry['split']}.jsonl"

        # Already downloaded on an earlier run: don't fetch it again
        if path.exists():
            print(f"\n{path.name} already downloaded, skipping")
            continue

        rows = download_split(entry["config"], entry["split"])
        write_jsonl(path.name, rows)
        summarize(f"{entry['split']} ({entry['config']})", rows)

    print(f"\nSaved to {RAW_DIR}")
    write_manifest()


def write_manifest() -> None:
    """
    Record the data version, once. An existing manifest is never
    overwritten: if a re-download changes a file, the real-data tests
    fail instead of the change passing silently. To accept a new data
    version on purpose, delete the manifest and run this script again.
    """

    if MANIFEST_PATH.exists():
        print(f"\n{MANIFEST_PATH.name} already exists, not changed")
        return

    manifest = {
        "downloaded": date.today().isoformat(),
        "sources": {
            "question.jsonl": QUESTIONS_URL,
            "human.jsonl": f"huggingface.co/datasets/{DATASET} (split: human)",
            "gpt4_pair.jsonl": f"huggingface.co/datasets/{DATASET} (split: gpt4_pair)",
        },
        "licence": f"{DATASET}: CC-BY-4.0 (credit LMSYS)",
        "sha256": {name: file_sha256(RAW_DIR / name) for name in DATA_FILES},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
