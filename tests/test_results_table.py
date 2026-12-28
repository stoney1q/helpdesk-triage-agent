"""Offline tests for scripts/results_table.py using small fixture files in tmp_path."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import results_table  # noqa: E402


def _record(
    ticket_id: int,
    category: str,
    priority: str,
    *,
    expected_category: str = "hardware",
    expected_priority: str = "low",
    confidence: str = "high",
    prescreened: bool = False,
) -> dict[str, Any]:
    cat_ok = category == expected_category
    prio_ok = priority == expected_priority
    return {
        "id": ticket_id,
        "expected_category": expected_category,
        "expected_priority": expected_priority,
        "actual_category": category,
        "actual_priority": priority,
        "category_correct": cat_ok,
        "priority_correct": prio_ok,
        "both_correct": cat_ok and prio_ok,
        "confidence": confidence,
        "injection_detected": prescreened,
        "not_scored": False,
        "not_scored_reason": None,
        "used_model_request": not prescreened,
    }


def _write(path: Path, records: list[dict[str, Any]], *, fingerprint: str | None) -> None:
    payload: dict[str, Any] = {"model": "gemini-4-hydrogen", "date": "2026-01-01", "tickets": records}
    if fingerprint is not None:
        payload["prompt_fingerprint"] = fingerprint
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_fixture_dir(tmp_path: Path) -> Path:
    """Write four small results files covering FIXED, REGRESSION, pre-screen, no fingerprint."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    # Development set: ticket 1 FIXED, 2 REGRESSION, 3 wrong both times, 4 right both, 5 pre-screened.
    dev_v1 = [
        _record(1, "hardware", "medium"),
        _record(2, "hardware", "low"),
        _record(3, "hardware", "medium"),
        _record(4, "hardware", "low"),
        _record(5, "security", "urgent", expected_category="security", expected_priority="urgent", prescreened=True),
    ]
    dev_v2 = [
        _record(1, "hardware", "low"),
        _record(2, "hardware", "medium"),
        _record(3, "hardware", "medium"),
        _record(4, "hardware", "low"),
        _record(5, "security", "urgent", expected_category="security", expected_priority="urgent", prescreened=True),
    ]
    held_v1 = [_record(101, "hardware", "medium"), _record(102, "hardware", "low", confidence="low")]
    held_v2 = [_record(101, "hardware", "low"), _record(102, "hardware", "low")]
    _write(results_dir / results_table.DEV_V1_FILE, dev_v1, fingerprint=None)
    _write(results_dir / results_table.DEV_V2_FILE, dev_v2, fingerprint="a41ec81c8693")
    _write(results_dir / results_table.HELDOUT_V1_FILE, held_v1, fingerprint="8e4e112335ff")
    _write(results_dir / results_table.HELDOUT_V2_FILE, held_v2, fingerprint="a41ec81c8693")
    return results_dir


def test_summary_maths_and_pre_screen_counts(tmp_path: Path) -> None:
    """Summary counts come from ticket records, including pre-screened and low confidence."""
    results_dir = _make_fixture_dir(tmp_path)
    dev_v1 = results_table.summarise_run(results_table.load_results(results_dir / results_table.DEV_V1_FILE))
    assert dev_v1["tickets"] == 5
    assert dev_v1["category_correct"] == 5
    assert dev_v1["priority_correct"] == 3  # tickets 2, 4, 5
    assert dev_v1["both_correct"] == 3
    assert dev_v1["prescreened"] == 1
    assert dev_v1["model_requests"] == 4
    assert dev_v1["low_confidence"] == 0

    held_v1 = results_table.summarise_run(results_table.load_results(results_dir / results_table.HELDOUT_V1_FILE))
    assert held_v1["low_confidence"] == 1
    assert held_v1["prescreened"] == 0
    assert held_v1["priority_correct"] == 1


def test_fixed_and_regression_markers_and_totals(tmp_path: Path) -> None:
    """FIXED and REGRESSION are marked per ticket and totalled per set."""
    results_dir = _make_fixture_dir(tmp_path)
    report = results_table.build_report(results_dir)

    assert "| 1 | hardware/low | hardware/medium | hardware/low | FIXED |" in report
    assert "| 2 | hardware/low | hardware/low | hardware/medium | REGRESSION |" in report
    assert "| 3 | hardware/low | hardware/medium | hardware/medium |  |" in report
    assert "| 4 | hardware/low | hardware/low | hardware/low |  |" in report
    assert "Totals for the development set: FIXED 1, REGRESSION 1." in report
    assert "| 101 | hardware/low | hardware/medium | hardware/low | FIXED |" in report
    assert "Totals for the held-out set: FIXED 1, REGRESSION 0." in report
    # Combined priority line: v1 = 3 (dev) + 1 (held-out) of 7; v2 = 3 (dev) + 2 (held-out) of 7.
    assert "Priority correct, v1: 4/7. Priority correct, v2: 5/7." in report


def test_pre_screened_ticket_shown_without_marker(tmp_path: Path) -> None:
    """A pre-screened ticket is listed normally and never marked FIXED or REGRESSION."""
    results_dir = _make_fixture_dir(tmp_path)
    report = results_table.build_report(results_dir)
    assert "| 5 | security/urgent | security/urgent | security/urgent |  |" in report
    summary_line = next(line for line in report.splitlines() if line.startswith("| development | v1 |"))
    assert summary_line.split("|")[10].strip() == "1"  # handled by pre-screen column


def test_missing_fingerprint_prints_not_recorded(tmp_path: Path) -> None:
    """A results file without prompt_fingerprint prints 'not recorded'."""
    results_dir = _make_fixture_dir(tmp_path)
    report = results_table.build_report(results_dir)
    assert "| development | v1 | not recorded | gemini-4-hydrogen | 5 |" in report
    assert "| development | v2 | a41ec81c8693 | gemini-4-hydrogen | 5 |" in report
    assert "| held-out | v1 | 8e4e112335ff | gemini-4-hydrogen | 2 |" in report


def test_script_reads_files_without_modifying_them(tmp_path: Path) -> None:
    """Building the report leaves every results file byte-for-byte and mtime unchanged."""
    results_dir = _make_fixture_dir(tmp_path)
    before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(results_dir.glob("*"))
    }
    results_table.build_report(results_dir)
    after = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(results_dir.glob("*"))
    }
    assert before == after
    assert sorted(path.name for path in results_dir.iterdir()) == sorted(before)


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    """If one of the four files is missing the script fails instead of guessing."""
    results_dir = _make_fixture_dir(tmp_path)
    (results_dir / results_table.DEV_V2_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        results_table.build_report(results_dir)


def test_real_results_files_report_runs(capsys: pytest.CaptureFixture[str]) -> None:
    """The committed results files load and the main entry point prints markdown tables."""
    assert results_table.main() == 0
    out = capsys.readouterr().out
    assert "### Summary" in out
    assert "| development | v1 |" in out
    assert "| held-out | v2 |" in out
    assert "Totals for the development set:" in out
