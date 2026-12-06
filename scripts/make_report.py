"""
Phase 8: write the HTML report from saved results (no API calls).

    uv run python scripts/make_report.py

Writes reports/report.html; open it in a browser. Run it again whenever
new results are saved: sections fill in as experiments finish.
"""

from judge_the_judge.report import Sources, write_report


def main() -> None:
    path = write_report(Sources.default())
    print(f"Report written: {path}")


if __name__ == "__main__":
    main()
