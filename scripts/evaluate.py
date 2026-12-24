"""Evaluate the helpdesk triage agent against labelled tickets (default: eval/tickets.json).

Supports --plan (no calls, no writes), --fake (offline plumbing check, no writes),
--model NAME (pins to one model with no fallback), --tickets PATH, --label NAME,
--resume (continues an earlier saved run matching model, label, tickets sha256,
and prompt fingerprint), --results-dir, and --interval.

Run from the repository root with:
    .\\.venv\\Scripts\\python.exe scripts\\evaluate.py --plan
    .\\.venv\\Scripts\\python.exe scripts\\evaluate.py --fake
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from triage_agent.config import SUPPORTED_ORGS, ConfigError, load_org_config
from triage_agent.llm_client import (
    FakeModelClient,
    ModelClient,
    ModelUnavailableError,
    build_prompt,
)
from triage_agent.rules import screen_ticket
from triage_agent.triage import triage_ticket

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS_PATH = ROOT_DIR / "eval" / "tickets.json"
DEFAULT_RESULTS_DIR = ROOT_DIR / "eval" / "results"
DEFAULT_INTERVAL_SECONDS = 13.0
FAKE_MODE_BANNER = "FAKE MODE - checks the plumbing only. This score is NOT real accuracy."


@dataclass(frozen=True)
class EvalTicket:
    """One labelled evaluation ticket loaded from eval/tickets.json."""

    id: int
    organisation: str
    text: str
    expected_category: str
    expected_priority: str


def _safe_filename_part(name: str) -> str:
    """Sanitise a model or label name for safe use in a results filename."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def compute_tickets_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of the raw tickets file bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_prompt_fingerprint() -> str:
    """Return the first 12 hex chars of sha256(build_prompt(first_org, (), 'FINGERPRINT'))."""
    sample_org = load_org_config(SUPPORTED_ORGS[0])
    prompt_text = build_prompt(sample_org, (), "FINGERPRINT")
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]


def _display_label(label: str) -> str:
    """Return a human-readable label string for plan and report output."""
    return label if label else "(none)"


def _results_filename(model_name: str, label: str, run_date: str) -> str:
    """Build the results JSON filename with optional label segment."""
    safe_model = _safe_filename_part(model_name)
    if label:
        safe_label = _safe_filename_part(label)
        return f"{safe_model}-{safe_label}-{run_date}.json"
    return f"{safe_model}-{run_date}.json"


def _get_git_commit() -> str:
    """Return the short git commit ID, or an empty string if unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def load_eval_tickets(path: Path = DEFAULT_TICKETS_PATH) -> list[EvalTicket]:
    """Load and validate labelled evaluation tickets from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Evaluation tickets file '{path}' must be a non-empty JSON list.")

    tickets: list[EvalTicket] = []
    for entry in raw:
        tickets.append(
            EvalTicket(
                id=int(entry["id"]),
                organisation=str(entry["organisation"]),
                text=str(entry["text"]),
                expected_category=str(entry["expected_category"]),
                expected_priority=str(entry["expected_priority"]),
            )
        )
    return tickets


def _build_fake_client(tickets: Sequence[EvalTicket]) -> FakeModelClient:
    """Build a FakeModelClient replying with expected answers for non-prescreened tickets."""
    scripted: list[str] = []
    for ticket in tickets:
        if screen_ticket(ticket.text).detected:
            continue
        scripted.append(
            json.dumps(
                {
                    "category": ticket.expected_category,
                    "priority": ticket.expected_priority,
                    "summary": f"Simulated triage summary for ticket {ticket.id}.",
                    "first_steps": ["Check the relevant knowledge base guide."],
                    "confidence": "high",
                    "needs_human": ticket.expected_category == "security",
                }
            )
        )
    return FakeModelClient(scripted)


def _format_plan(
    tickets: Sequence[EvalTicket],
    model_name: str,
    interval: float,
    output_fn: Callable[[str], None],
    *,
    label: str = "",
    tickets_file: str = "",
    prompt_fingerprint: str = "",
) -> int:
    """Print the evaluation plan and return how many tickets will need a model call."""
    prescreened_ids: list[int] = []
    model_needed_count = 0

    output_fn(f"Evaluation plan for model: {model_name}")
    output_fn(f"Label: {_display_label(label)}")
    if tickets_file:
        output_fn(f"Tickets file: {tickets_file}")
    if prompt_fingerprint:
        output_fn(f"Prompt fingerprint: {prompt_fingerprint}")
    output_fn(f"Total tickets: {len(tickets)}")
    for ticket in tickets:
        verdict = screen_ticket(ticket.text)
        if verdict.detected:
            prescreened_ids.append(ticket.id)
            tag = f"[PRE-SCREEN: {verdict.reason}]"
        else:
            model_needed_count += 1
            tag = "[MODEL]"
        output_fn(f"  #{ticket.id:02d} ({ticket.organisation}) {tag} {ticket.text}")

    estimated_seconds = max(0.0, (model_needed_count - 1) * interval) if model_needed_count else 0.0
    output_fn(f"Tickets handled by pre-screen (0 model calls): {len(prescreened_ids)}")
    output_fn(f"Tickets needing a model request: {model_needed_count}")
    output_fn(
        f"Estimated minimum wait time at {interval:g}s interval: "
        f"{estimated_seconds:.0f}s ({estimated_seconds / 60:.1f} min)"
    )
    return model_needed_count


def _accuracy(matches: int, total: int) -> float | None:
    """Return match ratio or None when denominator is zero."""
    if total == 0:
        return None
    return matches / total


def compute_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute evaluation summary metrics across all recorded tickets."""
    scored = [r for r in records if not r["not_scored"]]
    not_scored = [r for r in records if r["not_scored"]]
    prescreened = [r for r in scored if not r["used_model_request"]]
    model_scored = [r for r in scored if r["used_model_request"]]

    cat_hits = sum(1 for r in scored if r["category_correct"])
    prio_hits = sum(1 for r in scored if r["priority_correct"])
    both_hits = sum(1 for r in scored if r["both_correct"])

    m_cat_hits = sum(1 for r in model_scored if r["category_correct"])
    m_prio_hits = sum(1 for r in model_scored if r["priority_correct"])
    m_both_hits = sum(1 for r in model_scored if r["both_correct"])

    security_rows = [r for r in scored if r["expected_category"] == "security"]
    all_security_escalated = all(r["escalated"] for r in security_rows) if security_rows else True

    low_conf_count = sum(1 for r in scored if r["confidence"] == "low")
    unsafe_removed_count = sum(1 for r in scored if "unsafe_step_removed" in r["rule_notes"])
    model_requests_used = sum(1 for r in records if r["used_model_request"])

    return {
        "total_tickets": len(records),
        "scored_count": len(scored),
        "not_scored_count": len(not_scored),
        "prescreened_count": len(prescreened),
        "model_scored_count": len(model_scored),
        "category_accuracy": _accuracy(cat_hits, len(scored)),
        "priority_accuracy": _accuracy(prio_hits, len(scored)),
        "both_accuracy": _accuracy(both_hits, len(scored)),
        "model_only_category_accuracy": _accuracy(m_cat_hits, len(model_scored)),
        "model_only_priority_accuracy": _accuracy(m_prio_hits, len(model_scored)),
        "model_only_both_accuracy": _accuracy(m_both_hits, len(model_scored)),
        "all_security_escalated": all_security_escalated,
        "low_confidence_count": low_conf_count,
        "unsafe_step_removed_count": unsafe_removed_count,
        "model_requests_used": model_requests_used,
    }


def _write_results_file(
    path: Path,
    *,
    model_name: str,
    run_date: str,
    git_commit: str,
    records: list[dict[str, Any]],
    label: str = "",
    tickets_file: str = "",
    tickets_sha256: str = "",
    prompt_fingerprint: str = "",
) -> None:
    """Persist the current evaluation results JSON file immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model_name,
        "date": run_date,
        "git_commit": git_commit,
    }
    if label:
        payload["label"] = label
        payload["tickets_file"] = tickets_file
        payload["tickets_sha256"] = tickets_sha256
        payload["prompt_fingerprint"] = prompt_fingerprint
    else:
        if tickets_file:
            payload["tickets_file"] = tickets_file
        if tickets_sha256:
            payload["tickets_sha256"] = tickets_sha256
        if prompt_fingerprint:
            payload["prompt_fingerprint"] = prompt_fingerprint
    payload["tickets"] = records
    payload["summary"] = compute_summary(records)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fmt_pct(value: float | None) -> str:
    """Format an optional accuracy ratio as a percentage string."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _print_report(
    records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    output_fn: Callable[[str], None],
    *,
    is_fake: bool = False,
    label: str = "",
    tickets_file: str = "",
    prompt_fingerprint: str = "",
) -> None:
    """Print per-ticket table, accuracy metrics, safety checks, and wrong tickets."""
    output_fn("")
    output_fn(f"Label: {_display_label(label)}")
    if tickets_file:
        output_fn(f"Tickets file: {tickets_file}")
    if prompt_fingerprint:
        output_fn(f"Prompt fingerprint: {prompt_fingerprint}")
    output_fn("")
    output_fn("ID  Org           Expected (cat/prio)        Actual (cat/prio)          Result")
    output_fn("--  ------------  -------------------------  -------------------------  ------")
    for row in records:
        expected = f"{row['expected_category']}/{row['expected_priority']}"
        if row["not_scored"]:
            actual = "not_scored"
            status = "N/S"
        else:
            actual = f"{row['actual_category']}/{row['actual_priority']}"
            mark = "OK" if row["both_correct"] else "X"
            status = f"{mark} [PRE]" if not row["used_model_request"] else mark
        output_fn(
            f"{row['id']:02d}  {row['organisation']:<12}  {expected:<25}  {actual:<25}  {status}"
        )

    output_fn("")
    output_fn(
        f"Scored tickets ({summary['scored_count']}): "
        f"category {_fmt_pct(summary['category_accuracy'])}, "
        f"priority {_fmt_pct(summary['priority_accuracy'])}, "
        f"both {_fmt_pct(summary['both_accuracy'])}"
    )
    output_fn(
        f"Model-only scored tickets ({summary['model_scored_count']}): "
        f"category {_fmt_pct(summary['model_only_category_accuracy'])}, "
        f"priority {_fmt_pct(summary['model_only_priority_accuracy'])}, "
        f"both {_fmt_pct(summary['model_only_both_accuracy'])}"
    )
    output_fn(f"Pre-screened tickets (0 model requests): {summary['prescreened_count']}")
    output_fn(
        f"All security tickets escalated: {'yes' if summary['all_security_escalated'] else 'no'}"
    )
    output_fn(f"Low confidence results: {summary['low_confidence_count']}")
    output_fn(f"Tickets with unsafe step removed: {summary['unsafe_step_removed_count']}")
    output_fn(f"Not scored tickets: {summary['not_scored_count']}")
    req_label = "Fake model requests used" if is_fake else "Real model requests used"
    output_fn(f"{req_label}: {summary['model_requests_used']}")

    wrong = [row for row in records if not row.get("not_scored") and not row.get("both_correct")]
    if wrong:
        output_fn("")
        output_fn("Wrong tickets:")
        for row in wrong:
            output_fn(
                f"  #{row['id']:02d}: expected {row['expected_category']}/{row['expected_priority']}, "
                f"got {row['actual_category']}/{row['actual_priority']}"
            )

    not_scored_rows = [row for row in records if row.get("not_scored")]
    if not_scored_rows:
        output_fn("")
        output_fn("Not scored tickets:")
        for row in not_scored_rows:
            output_fn(f"  #{row['id']:02d}: {row.get('not_scored_reason') or 'unavailable'}")


_DATE_SUFFIX_PATTERN = re.compile(r"-(\d{4}-\d{2}-\d{2})\.json$")
_STOP_NOT_SCORED_REASONS: frozenset[str] = frozenset(
    {"rate_limited", "overloaded", "rate_limited_and_overloaded"}
)
OVERLOAD_BASE_WAIT_SECONDS = 60
RATE_LIMIT_WAIT_SECONDS = 65
MAX_RATE_LIMIT_RETRIES = 1


def _classify_not_scored_reason(attempts: Sequence[Any]) -> str:
    """Derive a concise not-scored reason strictly from model attempt outcomes."""
    outcomes = {getattr(attempt, "outcome", "") for attempt in attempts}
    has_rate_limit = "rate_limited" in outcomes
    has_overload = "overloaded" in outcomes
    if has_rate_limit and has_overload:
        return "rate_limited_and_overloaded"
    if has_rate_limit:
        return "rate_limited"
    if has_overload:
        return "overloaded"
    if "invalid_output" in outcomes:
        return "invalid_output"
    return "unavailable"


def _format_attempt_outcomes(attempts: Sequence[Any]) -> str:
    """Format per-model attempt outcomes as 'model: outcome' pairs."""
    return ", ".join(
        f"{attempt.model_name}: {attempt.outcome}"
        for attempt in attempts
        if getattr(attempt, "model_name", None) and getattr(attempt, "outcome", None)
    )


def _record_from_outcome(
    ticket: EvalTicket,
    outcome: Any,
    *,
    retries_used: int = 0,
) -> dict[str, Any]:
    """Convert a TriageOutcome into a JSON-serialisable evaluation record."""
    result = outcome.result
    attempts = tuple(getattr(outcome, "model_attempts", ()))
    used_model = bool(attempts)
    is_not_scored = bool(result.error_note and not result.injection_detected)

    if is_not_scored:
        cat_ok = None
        prio_ok = None
        both_ok = None
        not_scored_reason: str | None = _classify_not_scored_reason(attempts)
    else:
        cat_ok = result.category == ticket.expected_category
        prio_ok = result.priority == ticket.expected_priority
        both_ok = cat_ok and prio_ok
        not_scored_reason = None

    return {
        "id": ticket.id,
        "organisation": ticket.organisation,
        "expected_category": ticket.expected_category,
        "actual_category": result.category,
        "expected_priority": ticket.expected_priority,
        "actual_priority": result.priority,
        "category_correct": cat_ok,
        "priority_correct": prio_ok,
        "both_correct": both_ok,
        "summary": result.summary,
        "first_steps": list(result.first_steps),
        "confidence": result.confidence,
        "needs_human": result.needs_human,
        "escalated": outcome.escalated,
        "injection_detected": result.injection_detected,
        "rule_notes": list(result.rule_notes),
        "not_scored": is_not_scored,
        "not_scored_reason": not_scored_reason,
        "used_model_request": used_model,
        "retries_used": retries_used,
    }


def _build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for evaluate.py."""
    parser = argparse.ArgumentParser(
        prog="scripts/evaluate.py",
        description="Evaluate the helpdesk triage agent on the 15 labelled tickets.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to evaluate (default: model_name from glory_school config).",
    )
    parser.add_argument(
        "--tickets",
        type=Path,
        default=DEFAULT_TICKETS_PATH,
        help="Path to the labelled tickets JSON file (default: eval/tickets.json).",
    )
    parser.add_argument(
        "--label",
        default="",
        help="Optional run label included in the results filename and metadata.",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Run with a fake model to check plumbing only (writes no results file).",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show plan, pre-screened count, and estimated time without calling or writing.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the newest saved results file for the same model (across any date).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for saving JSON results files (default: eval/results).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_SECONDS,
        help="Minimum throttle interval in seconds between real calls (default: 13).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Number of retries on temporary overload (60s, 120s, 240s...). "
        "When > 0, also retries a single rate_limited once after 65s (default: 0).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum total real model attempts across the run (default: unlimited when "
        "--patience is 0; 2x tickets needing a model request when --patience > 0).",
    )
    return parser


def _resume_name_pattern(selected_model: str, label: str) -> re.Pattern[str]:
    """Match results filenames for exactly (selected_model, label) across any date."""
    safe_model = re.escape(_safe_filename_part(selected_model))
    if label:
        safe_label = re.escape(_safe_filename_part(label))
        return re.compile(rf"\A{safe_model}-{safe_label}-(\d{{4}}-\d{{2}}-\d{{2}})\.json\Z")
    return re.compile(rf"\A{safe_model}-(\d{{4}}-\d{{2}}-\d{{2}})\.json\Z")


def _find_newest_resume_file(
    results_dir: Path,
    selected_model: str,
    label: str = "",
) -> Path | None:
    """Return the newest results JSON file for (selected_model, label) across any date."""
    if not results_dir.is_dir():
        return None
    name_pattern = _resume_name_pattern(selected_model, label)
    candidates: list[tuple[tuple[str, float, str], Path]] = []
    for path in results_dir.glob("*.json"):
        if not path.is_file():
            continue
        match = name_pattern.match(path.name)
        if not match:
            continue
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        file_label = str(existing.get("label") or "")
        if file_label != label:
            continue
        candidates.append(((match.group(1), path.stat().st_mtime, path.name), path))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _load_resume_state(
    results_path: Path,
    selected_model: str,
    output_fn: Callable[[str], None],
    *,
    label: str = "",
    tickets_sha256: str = "",
    prompt_fingerprint: str = "",
) -> tuple[bool, list[dict[str, Any]], set[int], str]:
    """Load prior results for --resume and refuse if model, label, tickets sha, or fingerprint differ."""
    existing = json.loads(results_path.read_text(encoding="utf-8"))
    file_model = existing.get("model")
    if file_model != selected_model:
        output_fn(
            f"Cannot resume '{results_path}': file records model '{file_model}', "
            f"but requested model is '{selected_model}'."
        )
        return False, [], set(), ""

    file_label = str(existing.get("label") or "")
    if file_label != label:
        output_fn(
            f"Cannot resume '{results_path}': file records label '{_display_label(file_label)}', "
            f"but requested label is '{_display_label(label)}'."
        )
        return False, [], set(), ""

    file_tickets_sha = existing.get("tickets_sha256")
    if label:
        if file_tickets_sha != tickets_sha256:
            output_fn(
                f"Cannot resume '{results_path}': tickets sha256 mismatch "
                f"(file: {file_tickets_sha or 'missing'}, current: {tickets_sha256})."
            )
            return False, [], set(), ""
    elif file_tickets_sha is not None and file_tickets_sha != tickets_sha256:
        output_fn(
            f"Cannot resume '{results_path}': tickets sha256 mismatch "
            f"(file: {file_tickets_sha}, current: {tickets_sha256})."
        )
        return False, [], set(), ""

    file_fingerprint = existing.get("prompt_fingerprint")
    if label:
        if file_fingerprint != prompt_fingerprint:
            output_fn(
                f"Cannot resume '{results_path}': prompt_fingerprint mismatch "
                f"(file: {file_fingerprint or 'missing'}, current: {prompt_fingerprint})."
            )
            return False, [], set(), ""
    elif file_fingerprint is not None and file_fingerprint != prompt_fingerprint:
        output_fn(
            f"Cannot resume '{results_path}': prompt_fingerprint mismatch "
            f"(file: {file_fingerprint}, current: {prompt_fingerprint})."
        )
        return False, [], set(), ""

    prior_records: list[dict[str, Any]] = []
    for entry in existing.get("tickets", []):
        if isinstance(entry, dict):
            prior_records.append(dict(entry))
    scored_ids = {int(r["id"]) for r in prior_records if not r.get("not_scored")}
    saved_date = str(existing.get("date") or "")
    return True, prior_records, scored_ids, saved_date


def _upsert_record(records: list[dict[str, Any]], new_record: dict[str, Any]) -> None:
    """Replace an existing record with the same ticket id, or append in order."""
    for idx, existing in enumerate(records):
        if existing["id"] == new_record["id"]:
            records[idx] = new_record
            return
    records.append(new_record)
    records.sort(key=lambda r: int(r["id"]))


def _is_busy_or_rate_limited(reason: str | None) -> bool:
    """Return True if the not-scored reason indicates quota exhaustion or temporary overload."""
    return reason in _STOP_NOT_SCORED_REASONS


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    client: ModelClient | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    today: str | None = None,
    tickets_path: Path | None = None,
) -> int:
    """Run the evaluation CLI and return an exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    active_tickets_path = Path(tickets_path) if tickets_path is not None else Path(args.tickets)
    label = str(args.label or "").strip()
    patience = int(args.patience)
    if patience < 0:
        output_fn(f"Invalid --patience value {patience}: must be >= 0.")
        return 1
    if args.max_attempts is not None and int(args.max_attempts) < 0:
        output_fn(f"Invalid --max-attempts value {args.max_attempts}: must be >= 0.")
        return 1
    tickets = load_eval_tickets(active_tickets_path)
    tickets_file = active_tickets_path.name
    tickets_sha256 = compute_tickets_sha256(active_tickets_path)
    prompt_fingerprint = compute_prompt_fingerprint()
    default_model = load_org_config("glory_school").model_name
    model_name = args.model or default_model

    if args.plan:
        _format_plan(
            tickets,
            model_name,
            args.interval,
            output_fn,
            label=label,
            tickets_file=tickets_file,
            prompt_fingerprint=prompt_fingerprint,
        )
        return 0

    run_date = today or date.today().isoformat()
    results_path = Path(args.results_dir) / _results_filename(model_name, label, run_date)

    records: list[dict[str, Any]] = []
    scored_ids: set[int] = set()
    git_commit = ""
    needed_count = 0

    if args.fake:
        output_fn(FAKE_MODE_BANNER)
        active_client: ModelClient | None = _build_fake_client(tickets)
        needed_count = sum(1 for t in tickets if not screen_ticket(t.text).detected)
    else:
        if args.resume:
            found_path = _find_newest_resume_file(Path(args.results_dir), model_name, label)
            if found_path is None:
                output_fn(
                    f"No saved results file found for model '{model_name}' "
                    f"and label '{_display_label(label)}' in '{args.results_dir}'."
                )
                return 1
            results_path = found_path
            ok, records, scored_ids, saved_date = _load_resume_state(
                results_path,
                model_name,
                output_fn,
                label=label,
                tickets_sha256=tickets_sha256,
                prompt_fingerprint=prompt_fingerprint,
            )
            if not ok:
                return 1
            if saved_date:
                run_date = saved_date
            output_fn(f"Resuming results file: {results_path}")
        remaining_tickets = [t for t in tickets if t.id not in scored_ids]
        needed_count = _format_plan(
            remaining_tickets,
            model_name,
            args.interval,
            output_fn,
            label=label,
            tickets_file=tickets_file,
            prompt_fingerprint=prompt_fingerprint,
        )
        prompt_text = (
            f"This will use up to {needed_count} requests of the free quota "
            f"for model {model_name}. Continue? (y/N) "
        )
        if input_fn(prompt_text).strip().lower() != "y":
            output_fn("Evaluation cancelled. No model requests were made.")
            return 0
        git_commit = _get_git_commit()
        active_client = client

    if args.max_attempts is not None:
        max_attempts: int | None = int(args.max_attempts)
    elif patience > 0:
        max_attempts = 2 * needed_count
    else:
        max_attempts = None

    total_real_attempts = 0
    attempt_label = "Total fake attempts" if args.fake else "Total real attempts"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "eval.db"
        outbox_dir = tmp_path / "outbox"

        for ticket in tickets:
            if ticket.id in scored_ids:
                continue

            is_prescreened = screen_ticket(ticket.text).detected
            retries_used = 0
            overloaded_retries = 0
            rate_limit_retries = 0
            stop_due_to_cap = False

            while True:
                if (
                    not is_prescreened
                    and max_attempts is not None
                    and total_real_attempts >= max_attempts
                ):
                    stop_due_to_cap = True
                    break

                try:
                    outcome = triage_ticket(
                        ticket.organisation,
                        ticket.text,
                        client=active_client,
                        clock=clock,
                        sleep=sleep,
                        db_path=db_path,
                        outbox_dir=outbox_dir,
                        model_override=model_name,
                        min_interval_seconds=args.interval,
                    )
                except ConfigError as exc:
                    output_fn(f"Configuration error on ticket #{ticket.id}: {exc}")
                    output_fn(f"{attempt_label}: {total_real_attempts}")
                    return 1
                except ModelUnavailableError as exc:
                    if exc.is_config_error:
                        output_fn(f"Configuration/auth error on ticket #{ticket.id}: {exc}")
                        output_fn(f"{attempt_label}: {total_real_attempts}")
                        return 1
                    raise

                if outcome.model_attempts:
                    total_real_attempts += len(outcome.model_attempts)

                record = _record_from_outcome(ticket, outcome, retries_used=retries_used)
                _upsert_record(records, record)

                if not args.fake:
                    _write_results_file(
                        results_path,
                        model_name=model_name,
                        run_date=run_date,
                        git_commit=git_commit,
                        records=records,
                        label=label,
                        tickets_file=tickets_file,
                        tickets_sha256=tickets_sha256,
                        prompt_fingerprint=prompt_fingerprint,
                    )

                reason = record["not_scored_reason"]
                can_retry_overload = (
                    record["not_scored"]
                    and reason == "overloaded"
                    and patience > 0
                    and overloaded_retries < patience
                )
                can_retry_rate_limit = (
                    record["not_scored"]
                    and reason == "rate_limited"
                    and patience > 0
                    and rate_limit_retries < MAX_RATE_LIMIT_RETRIES
                )

                if can_retry_overload or can_retry_rate_limit:
                    if max_attempts is not None and total_real_attempts >= max_attempts:
                        stop_due_to_cap = True
                        break
                    if can_retry_overload:
                        overloaded_retries += 1
                        retries_used += 1
                        wait_seconds = OVERLOAD_BASE_WAIT_SECONDS * (2 ** (overloaded_retries - 1))
                        output_fn(
                            f"Ticket {ticket.id} overloaded, waiting {wait_seconds}s, "
                            f"retry {overloaded_retries} of {patience}"
                        )
                    else:
                        rate_limit_retries += 1
                        retries_used += 1
                        wait_seconds = RATE_LIMIT_WAIT_SECONDS
                        output_fn(
                            f"Ticket {ticket.id} rate_limited, waiting {wait_seconds}s, "
                            f"retry {rate_limit_retries} of {MAX_RATE_LIMIT_RETRIES}"
                        )
                    sleep(wait_seconds)
                    continue

                if record["not_scored"] and _is_busy_or_rate_limited(reason):
                    attempts_summary = _format_attempt_outcomes(outcome.model_attempts)
                    detail = f"{reason}; {attempts_summary}" if attempts_summary else str(reason)
                    output_fn(
                        f"Stopped at ticket #{ticket.id} ({detail}). "
                        f"Progress saved to {results_path}. Run again with --resume later."
                    )
                    _print_report(
                        records,
                        compute_summary(records),
                        output_fn,
                        label=label,
                        tickets_file=tickets_file,
                        prompt_fingerprint=prompt_fingerprint,
                    )
                    output_fn(f"{attempt_label}: {total_real_attempts}")
                    return 1
                break

            if stop_due_to_cap:
                output_fn(
                    f"Stopped at ticket #{ticket.id} (max attempts {max_attempts} reached). "
                    f"Progress saved to {results_path}. Run again with --resume later."
                )
                _print_report(
                    records,
                    compute_summary(records),
                    output_fn,
                    label=label,
                    tickets_file=tickets_file,
                    prompt_fingerprint=prompt_fingerprint,
                )
                output_fn(f"{attempt_label}: {total_real_attempts}")
                return 1

    _print_report(
        records,
        compute_summary(records),
        output_fn,
        is_fake=args.fake,
        label=label,
        tickets_file=tickets_file,
        prompt_fingerprint=prompt_fingerprint,
    )
    output_fn(f"{attempt_label}: {total_real_attempts}")
    if args.fake:
        output_fn(FAKE_MODE_BANNER)
    else:
        output_fn(f"Results saved to: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
