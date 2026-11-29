"""Task 5: score one variant of the pipeline at a time, from B0 (the tutorial's recipe) up to
the submitted configuration.  Every row differs from the row above it in exactly one switch of
hw4.CONFIG, and every number comes from a real run of hw4.py on public_test.

    python ablation.py                 # 9 configurations, about a minute
    python ablation.py --only V5
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULTS = {"table_text": "rich", "chunking": "row", "header": "on", "parse": "on",
            "year_window": "on", "expand": "on", "per_company": "on", "abstain": "on"}

# name: (what changed relative to the row above, the switches this row sets)
VARIANTS = [
    ("B0", "the tutorial's recipe: get_text(), recursive splitter, BM25 over the whole corpus",
     {}),
    ("V1", "table_to_text instead of get_text(), so a value keeps its row and its column",
     {"table_text": "rich"}),
    ("V2", "parse_query: keep only the company and the document type the question names",
     {"parse": "on"}),
    ("V3", "widen the year to the two annual reports that can hold it (FY2023 lives in FY2024)",
     {"year_window": "on"}),
    ("V4", "one chunk per table instead of 1,100-character windows across everything",
     {"chunking": "table"}),
    ("V5", "one chunk per table row instead of one per table",
     {"chunking": "row"}),
    ("V6", "a contextual header on every chunk: company, fiscal year, section, caption",
     {"header": "on"}),
    ("V7", "one ranking per company, so a comparison gets a chunk for each side",
     {"per_company": "on"}),
    ("V8", "synonym expansion of the query (borrowings/debt, headcount/employees, ...)",
     {"expand": "on"}),
    ("V9", "abstention on a figure the corpus never mentions (the submitted configuration)",
     {"abstain": "on"}),
]

POINT_RE = re.compile(r"Task (\d\.\d|\d)\s+([\d.]+) / (\d+)")


BASE = {"table_text": "naive", "chunking": "naive", "header": "off", "parse": "off",
        "year_window": "off", "expand": "off", "per_company": "off", "abstain": "off"}


def cumulative() -> list[tuple[str, str, dict]]:
    """Each row is the row above plus the one switch it names."""
    out, current = [], dict(BASE)
    for name, change, changes in VARIANTS:
        current = {**current, **changes}
        out.append((name, change, dict(current)))
    return out


def environment(settings: dict) -> dict:
    env = dict(os.environ)
    for switch, value in {**DEFAULTS, **settings}.items():
        env["HW4_" + switch.upper()] = value
    return env


def run(name: str, settings: dict) -> dict:
    (HERE / "ablation_runs").mkdir(exist_ok=True)
    out_csv = f"ablation_runs/results_{name}.csv"
    proc = subprocess.run([sys.executable, "hw4.py", "--data-folder", "public_test",
                           "--output", out_csv],
                          cwd=HERE, env=environment(settings), capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    points = {task: float(value) for task, value, _ in POINT_RE.findall(text)}
    if not points:
        print(text[-2000:])
        raise SystemExit(f"{name} did not run")

    def metric(label: str) -> str:
        found = re.search(label + r"[^:]*:\s*([\d.]+)%", text)
        return found.group(1) + "%" if found else "-"

    elapsed = re.search(r"Time: ([\d.]+)s", text)
    return {"variant": name,
            "change": next(change for variant, change, _ in VARIANTS if variant == name),
            "tables": metric("Task 1.1 table_to_text"),
            "chunks": metric("Task 1.2 chunk_document"),
            "parse": metric("Task 2.2 parse_query"),
            "recall": metric("Task 2.3 retrieval recall"),
            "kept": metric("Task 3   answerable questions with chunks"),
            "rejected": metric(r"unanswerable questions with \[\]"),
            "accuracy": metric("Task 4   answer accuracy"),
            **{f"T{k}": points.get(k, 0.0) for k in ("1.1", "1.2", "2.1", "2.2", "2.3", "3", "4")},
            "total": round(sum(points.get(k, 0.0) for k in
                               ("1.1", "1.2", "2.1", "2.2", "2.3", "3", "4")), 2),
            "seconds": round(float(elapsed.group(1)), 1) if elapsed else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="run a single variant, e.g. V5")
    parser.add_argument("--out", default="ablation.csv")
    args = parser.parse_args()

    # every row has to change exactly one switch relative to the row above it
    rows_config = cumulative()
    for previous, current in zip(rows_config, rows_config[1:]):
        before, after = previous[2], current[2]
        changed = [switch for switch in DEFAULTS if before[switch] != after[switch]]
        assert len(changed) == 1, f"{current[0]} changes {changed}"

    rows = []
    for name, _, settings in rows_config:
        if args.only and name != args.only:
            continue
        row = run(name, settings)
        rows.append(row)
        print(f"{name}: total {row['total']:5.2f}  accuracy {row['accuracy']:>6}  "
              f"recall {row['recall']:>6}  rejected {row['rejected']:>6}  ({row['seconds']}s)")

    with open(HERE / args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
