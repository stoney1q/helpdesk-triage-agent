"""Print the v1 and v2 evaluation results as GitHub-flavoured markdown tables.

Read-only: takes no arguments, reads exactly four results files from eval/results/
by name, and never writes anything.

Run from the repository root with:
    .\\.venv\\Scripts\\python.exe scripts\\results_table.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT_DIR / "eval" / "results"

DEV_V1_FILE = "gemini-4-hydrogen-2026-12-21.json"
DEV_V2_FILE = "gemini-4-hydrogen-v2-dev-2026-12-24.json"
HELDOUT_V1_FILE = "gemini-4-hydrogen-v1-heldout-2026-12-23.json"
HELDOUT_V2_FILE = "gemini-4-hydrogen-v2-heldout-2026-12-24.json"

# (set title, v1 file name, v2 file name), in print order.
RUN_SETS: tuple[tuple[str, str, str], ...] = (
    ("development", DEV_V1_FILE, DEV_V2_FILE),
    ("held-out", HELDOUT_V1_FILE, HELDOUT_V2_FILE),
)

NOT_RECORDED = "not recorded"
FIXED = "FIXED"
REGRESSION = "REGRESSION"


def load_results(path: Path) -> dict[str, Any]:
    """Read one results file (read-only) and return its parsed JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tickets"), list):
        raise ValueError(f"Results file '{path}' does not have a 'tickets' list.")
    return data


def _fingerprint(data: dict[str, Any]) -> str:
    """Return the stored prompt fingerprint or 'not recorded' when the file has none."""
    value = data.get("prompt_fingerprint")
    return str(value) if value else NOT_RECORDED


def _scored(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if not r.get("not_scored")]


def summarise_run(data: dict[str, Any]) -> dict[str, Any]:
    """Compute summary numbers from the per-ticket records of one results file."""
    records: list[dict[str, Any]] = list(data["tickets"])
    scored = _scored(records)
    return {
        "model": str(data.get("model", "unknown")),
        "fingerprint": _fingerprint(data),
        "tickets": len(records),
        "scored": len(scored),
        "category_correct": sum(1 for r in scored if r.get("category_correct")),
        "priority_correct": sum(1 for r in scored if r.get("priority_correct")),
        "both_correct": sum(1 for r in scored if r.get("both_correct")),
        "model_requests": sum(1 for r in records if r.get("used_model_request")),
        "prescreened": sum(
            1 for r in scored if not r.get("used_model_request") and r.get("injection_detected")
        ),
        "low_confidence": sum(1 for r in scored if r.get("confidence") == "low"),
        "retries": sum(int(r.get("retries_used", 0) or 0) for r in records),
    }


def _fraction(correct: int, total: int) -> str:
    return f"{correct}/{total}"


def build_summary_table(runs: list[tuple[str, str, dict[str, Any]]]) -> list[str]:
    """Build the summary table; runs holds (set title, prompt version, results data)."""
    lines = [
        "| Set | Prompt | Prompt fingerprint | Model | Tickets | Category correct "
        "| Priority correct | Both correct | Model requests used "
        "| Handled by pre-screen | Low confidence results |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for set_title, version, data in runs:
        s = summarise_run(data)
        lines.append(
            f"| {set_title} | {version} | {s['fingerprint']} | {s['model']} | {s['tickets']} "
            f"| {_fraction(s['category_correct'], s['scored'])} "
            f"| {_fraction(s['priority_correct'], s['scored'])} "
            f"| {_fraction(s['both_correct'], s['scored'])} "
            f"| {s['model_requests']} | {s['prescreened']} | {s['low_confidence']} |"
        )
    return lines


def _actual(record: dict[str, Any] | None) -> str:
    if record is None:
        return "missing"
    if record.get("not_scored"):
        return "not scored"
    return f"{record.get('actual_category')}/{record.get('actual_priority')}"


def _marker(v1: dict[str, Any] | None, v2: dict[str, Any] | None) -> str:
    if v1 is None or v2 is None or v1.get("not_scored") or v2.get("not_scored"):
        return ""
    right_v1 = bool(v1.get("both_correct"))
    right_v2 = bool(v2.get("both_correct"))
    if right_v2 and not right_v1:
        return FIXED
    if right_v1 and not right_v2:
        return REGRESSION
    return ""


def build_ticket_table(
    v1_data: dict[str, Any],
    v2_data: dict[str, Any],
) -> tuple[list[str], int, int]:
    """Build the per-ticket table and return (lines, fixed count, regression count)."""
    v1_map = {int(r["id"]): r for r in v1_data["tickets"]}
    v2_map = {int(r["id"]): r for r in v2_data["tickets"]}
    lines = [
        "| Ticket | Expected (category/priority) | v1 actual | v2 actual | Marker |",
        "|---|---|---|---|---|",
    ]
    fixed = 0
    regressions = 0
    for ticket_id in sorted(set(v1_map) | set(v2_map)):
        v1 = v1_map.get(ticket_id)
        v2 = v2_map.get(ticket_id)
        reference = v1 or v2 or {}
        expected = f"{reference.get('expected_category')}/{reference.get('expected_priority')}"
        marker = _marker(v1, v2)
        fixed += marker == FIXED
        regressions += marker == REGRESSION
        lines.append(f"| {ticket_id} | {expected} | {_actual(v1)} | {_actual(v2)} | {marker} |")
    return lines, fixed, regressions


def _priority_totals(data: dict[str, Any]) -> tuple[int, int]:
    scored = _scored(list(data["tickets"]))
    return sum(1 for r in scored if r.get("priority_correct")), len(scored)


def build_report(results_dir: Path = DEFAULT_RESULTS_DIR) -> str:
    """Read the four results files and return the full markdown report."""
    results_dir = Path(results_dir)
    loaded: dict[str, dict[str, Any]] = {}
    for _title, v1_file, v2_file in RUN_SETS:
        for file_name in (v1_file, v2_file):
            loaded[file_name] = load_results(results_dir / file_name)

    runs: list[tuple[str, str, dict[str, Any]]] = []
    for title, v1_file, v2_file in RUN_SETS:
        runs.append((title, "v1", loaded[v1_file]))
        runs.append((title, "v2", loaded[v2_file]))

    out: list[str] = ["### Summary", ""]
    out.extend(build_summary_table(runs))

    v1_priority = 0
    v2_priority = 0
    total_scored_v1 = 0
    total_scored_v2 = 0
    for title, v1_file, v2_file in RUN_SETS:
        table, fixed, regressions = build_ticket_table(loaded[v1_file], loaded[v2_file])
        out.extend(["", f"### Per-ticket results: {title} set", ""])
        out.extend(table)
        out.extend(["", f"Totals for the {title} set: {FIXED} {fixed}, {REGRESSION} {regressions}."])
        c1, t1 = _priority_totals(loaded[v1_file])
        c2, t2 = _priority_totals(loaded[v2_file])
        v1_priority += c1
        v2_priority += c2
        total_scored_v1 += t1
        total_scored_v2 += t2

    out.extend(
        [
            "",
            "### Both sets combined",
            "",
            f"Priority correct, v1: {_fraction(v1_priority, total_scored_v1)}. "
            f"Priority correct, v2: {_fraction(v2_priority, total_scored_v2)}.",
        ]
    )
    return "\n".join(out) + "\n"


def main() -> int:
    """Print the report for the four fixed results files."""
    print(build_report(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
