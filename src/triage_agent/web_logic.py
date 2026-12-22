"""Non-UI logic for the Streamlit helpdesk triage web page.

All functions in this module are plain Python with no Streamlit dependency so
they can be unit-tested directly without starting a server.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from triage_agent.cli import _friendly_config_error_message
from triage_agent.config import SUPPORTED_ORGS, OrgConfig, load_org_config
from triage_agent.knowledge_base import load_org_guides, match_guides
from triage_agent.llm_client import (
    EXPECTED_KEYS,
    FakeModelClient,
    ModelAttempt,
    ModelClient,
    parse_and_validate_response,
)
from triage_agent.rules import screen_ticket
from triage_agent.storage import list_tickets
from triage_agent.triage import (
    MAX_TICKET_LENGTH,
    PROJECT_ROOT,
    TriageOutcome,
    format_cli_escalation_path,
    triage_ticket,
)

MODE_DEMO = "Demo"
MODE_DRY_RUN = "Dry run"
MODE_LIVE = "Live"
MODES: tuple[str, ...] = (MODE_DEMO, MODE_DRY_RUN, MODE_LIVE)

MODE_DESCRIPTIONS: dict[str, str] = {
    MODE_DEMO: (
        "Replays scripted sample responses through the real triage pipeline "
        "using a temporary database and outbox folder. No live model is called."
    ),
    MODE_DRY_RUN: (
        "Runs only the prompt-injection pre-screen and knowledge base matcher. "
        "No model is called and nothing is saved."
    ),
    MODE_LIVE: (
        "Calls the configured Gemini model chain using your free API quota, "
        "saves results to data/tickets.db, and writes escalation drafts to outbox/."
    ),
}

DEMO_MODE_BANNER = "DEMO MODE - replayed sample response, no live model was called."
DRY_RUN_BANNER = "DRY RUN - no model was called, nothing was saved."
DEMO_NO_MATCH_MESSAGE = (
    "Demo mode only knows the built-in sample tickets for this organisation. "
    "Pick a sample from the dropdown, or switch to Dry run or Live mode."
)
EMPTY_INPUT_MESSAGE = "Please enter a support ticket before clicking Triage."
NO_MODEL_USED_LABEL = "none - no model was used"
INJECTION_NOTICE_TEXT = (
    "INJECTION DETECTED - This ticket was flagged for IT and no model was used."
)
LIVE_QUOTA_TEXT = "free tier allows about 20 requests per model per day"
LIVE_QUOTA_NOTICE = (
    "Live mode calls the Google Gemini API and counts against your API quota "
    f"({LIVE_QUOTA_TEXT})."
)
LIVE_ACK_LABEL = "I understand this uses my free API quota"
LIVE_ACK_REQUIRED_MESSAGE = (
    f"Please tick '{LIVE_ACK_LABEL}' before submitting your first live ticket."
)
HISTORY_UNAVAILABLE_MESSAGE = (
    "History is only available in Live mode. There is no history to show in this mode."
)
STRONG_USAGE_WARNING_THRESHOLD = 10
HISTORY_LIMIT = 10
DEFAULT_DEMO_CASES_PATH = PROJECT_ROOT / "demo" / "demo_cases.json"

CATEGORY_LABELS: dict[str, str] = {
    "hardware": "Hardware",
    "network": "Network",
    "account_access": "Account access",
    "software": "Software",
    "security": "Security",
    "other": "Other",
}

__all__ = [
    "CATEGORY_LABELS",
    "DEFAULT_DEMO_CASES_PATH",
    "DEMO_MODE_BANNER",
    "DEMO_NO_MATCH_MESSAGE",
    "DRY_RUN_BANNER",
    "DemoCase",
    "DryRunSummary",
    "EMPTY_INPUT_MESSAGE",
    "FormattedOutcome",
    "HISTORY_LIMIT",
    "HISTORY_UNAVAILABLE_MESSAGE",
    "INJECTION_NOTICE_TEXT",
    "LIVE_ACK_LABEL",
    "LIVE_ACK_REQUIRED_MESSAGE",
    "LIVE_QUOTA_NOTICE",
    "LIVE_QUOTA_TEXT",
    "MAX_TICKET_LENGTH",
    "MODES",
    "MODE_DEMO",
    "MODE_DESCRIPTIONS",
    "MODE_DRY_RUN",
    "MODE_LIVE",
    "NO_MODEL_USED_LABEL",
    "STRONG_USAGE_WARNING_THRESHOLD",
    "SessionUsage",
    "build_history_rows",
    "can_run_live",
    "format_outcome_for_display",
    "friendly_config_error_message",
    "get_demo_cases_for_org",
    "get_mode_description",
    "get_model_chain",
    "get_session_usage",
    "history_available_in_mode",
    "load_demo_cases",
    "load_org_configs",
    "match_demo_case",
    "normalise_for_match",
    "run_demo_triage",
    "run_dry_run",
    "run_live_triage",
    "update_session_counts",
]


@dataclass(frozen=True)
class DemoCase:
    """One scripted demo ticket and model reply loaded from demo/demo_cases.json."""

    id: str
    label: str
    organisation: str
    text: str
    model_reply: dict[str, Any]


@dataclass(frozen=True)
class FormattedOutcome:
    """Plain-string view model for rendering a TriageOutcome safely in Streamlit."""

    category: str
    category_label: str
    priority: str
    confidence: str
    summary: str
    first_steps: tuple[str, ...]
    model_used_label: str
    warnings: tuple[str, ...]
    escalated: bool
    escalation_label: str
    is_security: bool
    injection_detected: bool
    injection_notice: str | None
    status_banner_text: str | None
    status_banner_kind: str  # "error", "warning", or "none"
    escalation_rel_path: str | None
    draft_text: str | None


@dataclass(frozen=True)
class DryRunSummary:
    """Plain-string view model for dry-run pre-screen and KB match output."""

    banner: str
    injection_detected: bool
    injection_reason: str | None
    matched_titles: tuple[str, ...]
    matched_categories: tuple[str, ...]


@dataclass(frozen=True)
class SessionUsage:
    """Formatted per-model session request counts and warning state."""

    counts: dict[str, int]
    has_warning: bool
    warning_models: tuple[str, ...]
    summary_text: str


def load_org_configs() -> list[OrgConfig]:
    """Load OrgConfig objects for all supported organisations in config order."""
    return [load_org_config(org_id) for org_id in SUPPORTED_ORGS]


def get_model_chain(config: OrgConfig) -> tuple[str, ...]:
    """Return the configured model chain with primary model first."""
    return (config.model_name, *config.fallback_models)


def get_mode_description(mode: str) -> str:
    """Return the short explanatory note for a valid UI mode."""
    if mode not in MODE_DESCRIPTIONS:
        allowed = ", ".join(MODES)
        raise ValueError(f"Unknown mode '{mode}'. Expected one of: {allowed}.")
    return MODE_DESCRIPTIONS[mode]


def history_available_in_mode(mode: str) -> bool:
    """Return True only when History should be displayed for the given mode."""
    return mode == MODE_LIVE


def can_run_live(acknowledged: bool) -> bool:
    """Return True only after the user explicitly ticks the free-quota checkbox."""
    return bool(acknowledged)


def friendly_config_error_message(config: OrgConfig) -> str:
    """Reuse the CLI's safe configuration/missing-key guidance message."""
    return _friendly_config_error_message(config)


def normalise_for_match(text: str) -> str:
    """Normalise case and whitespace for matching typed text to demo samples."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def _validate_demo_case(entry: Any, index: int, path: Path) -> DemoCase:
    """Validate a single demo case entry and return a typed DemoCase."""
    if not isinstance(entry, dict):
        raise ValueError(f"Demo case #{index} in '{path}' must be a JSON object.")

    for field in ("id", "label", "organisation", "text", "model_reply"):
        if field not in entry:
            raise ValueError(f"Demo case #{index} in '{path}' is missing field '{field}'.")

    case_id = entry["id"]
    label = entry["label"]
    organisation = entry["organisation"]
    text = entry["text"]
    reply = entry["model_reply"]

    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"Demo case #{index} in '{path}' has invalid 'id'.")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"Demo case '{case_id}' in '{path}' has invalid 'label'.")
    if not isinstance(organisation, str) or organisation not in SUPPORTED_ORGS:
        raise ValueError(
            f"Demo case '{case_id}' in '{path}' has unsupported organisation '{organisation}'."
        )
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Demo case '{case_id}' in '{path}' has empty ticket 'text'.")
    if not isinstance(reply, dict) or set(reply.keys()) != EXPECTED_KEYS:
        raise ValueError(
            f"Demo case '{case_id}' in '{path}' must have model_reply keys "
            f"{sorted(EXPECTED_KEYS)}."
        )

    # Reuse the exact model JSON validator so demo replies always match real schema rules.
    parse_and_validate_response(json.dumps(reply))

    return DemoCase(
        id=case_id.strip(),
        label=label.strip(),
        organisation=organisation,
        text=text.strip(),
        model_reply=dict(reply),
    )


def load_demo_cases(path: Path = DEFAULT_DEMO_CASES_PATH) -> list[DemoCase]:
    """Load and validate scripted demo cases from JSON."""
    cases_path = Path(path)
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Demo cases file '{cases_path}' must contain a non-empty JSON list.")
    return [_validate_demo_case(entry, idx, cases_path) for idx, entry in enumerate(raw, start=1)]


def get_demo_cases_for_org(cases: Sequence[DemoCase], org_id: str) -> list[DemoCase]:
    """Return demo cases belonging to org_id in file order."""
    return [case for case in cases if case.organisation == org_id]


def match_demo_case(
    ticket_text: str,
    cases: Sequence[DemoCase],
    *,
    org_id: str | None = None,
) -> DemoCase | None:
    """Return the first demo case matching ticket_text after whitespace/case normalisation."""
    needle = normalise_for_match(ticket_text)
    if not needle:
        return None

    for case in cases:
        if org_id is not None and case.organisation != org_id:
            continue
        if normalise_for_match(case.text) == needle:
            return case
    return None


def _read_draft_text(escalation_file: Path | None) -> str | None:
    """Read draft text as plain UTF-8 if the file exists, otherwise return None."""
    if escalation_file is None:
        return None
    draft_path = Path(escalation_file)
    if not draft_path.is_file():
        return None
    try:
        return draft_path.read_text(encoding="utf-8")
    except OSError:
        return None


def _build_status_banner(is_security: bool, escalated: bool) -> tuple[str | None, str]:
    """Build an accessible banner with explicit text labels (not colour alone)."""
    if is_security and escalated:
        return "SECURITY & ESCALATED - Flagged for urgent IT review.", "error"
    if is_security:
        return "SECURITY - Urgent IT review required.", "error"
    if escalated:
        return "ESCALATED - Flagged for IT review.", "warning"
    return None, "none"


def format_outcome_for_display(
    outcome: TriageOutcome,
    *,
    project_root: Path = PROJECT_ROOT,
) -> FormattedOutcome:
    """Convert a TriageOutcome into plain strings safe for display without echoing ticket text."""
    result = outcome.result
    is_security = result.category == "security"
    model_used_label = result.model_used if result.model_used else NO_MODEL_USED_LABEL
    banner_text, banner_kind = _build_status_banner(is_security, outcome.escalated)
    injection_notice = INJECTION_NOTICE_TEXT if result.injection_detected else None

    escalation_rel_path: str | None = None
    draft_text: str | None = None
    if outcome.escalation_file is not None:
        escalation_rel_path = format_cli_escalation_path(
            outcome.escalation_file,
            project_root=project_root,
        )
        draft_text = _read_draft_text(outcome.escalation_file)

    return FormattedOutcome(
        category=result.category,
        category_label=CATEGORY_LABELS.get(result.category, result.category),
        priority=result.priority,
        confidence=result.confidence,
        summary=result.summary,
        first_steps=tuple(result.first_steps),
        model_used_label=model_used_label,
        warnings=tuple(outcome.warnings),
        escalated=outcome.escalated,
        escalation_label="Yes" if outcome.escalated else "No",
        is_security=is_security,
        injection_detected=result.injection_detected,
        injection_notice=injection_notice,
        status_banner_text=banner_text,
        status_banner_kind=banner_kind,
        escalation_rel_path=escalation_rel_path,
        draft_text=draft_text,
    )


def build_history_rows(
    db_path: Path,
    org_id: str,
    *,
    limit: int = HISTORY_LIMIT,
) -> list[dict[str, str | int]]:
    """Return up to limit newest tickets for org_id formatted for a read-only table."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return []

    records = list_tickets(target_db, limit=limit, organisation=org_id)
    return [
        {
            "id": record.id,
            "time": record.created_at,
            "category": record.category,
            "priority": record.priority,
            "escalated": "Yes" if record.escalated else "No",
        }
        for record in records
    ]


def update_session_counts(
    counts: dict[str, int],
    model_attempts: Sequence[ModelAttempt],
) -> dict[str, int]:
    """Return a new per-model request counter dict updated from model_attempts."""
    updated = dict(counts)
    for attempt in model_attempts:
        updated[attempt.model_name] = updated.get(attempt.model_name, 0) + 1
    return updated


def get_session_usage(
    counts: dict[str, int],
    *,
    warning_threshold: int = STRONG_USAGE_WARNING_THRESHOLD,
) -> SessionUsage:
    """Summarise per-model session request counts and flag models at or above warning_threshold."""
    clean_counts = dict(counts)
    warning_models = tuple(
        name for name, count in clean_counts.items() if count >= warning_threshold
    )
    has_warning = bool(warning_models)

    if clean_counts:
        per_model = ", ".join(f"{name}: {count}" for name, count in clean_counts.items())
        prefix = "WARNING: " if has_warning else ""
        summary_text = f"{prefix}Session requests - {per_model} ({LIVE_QUOTA_TEXT})."
    else:
        summary_text = f"Session requests - none yet ({LIVE_QUOTA_TEXT})."

    return SessionUsage(
        counts=clean_counts,
        has_warning=has_warning,
        warning_models=warning_models,
        summary_text=summary_text,
    )


def run_demo_triage(
    org_id: str,
    ticket_text: str,
    cases: Sequence[DemoCase],
    *,
    session_dir: Path,
) -> TriageOutcome | None:
    """Replay a matched sample through real triage_ticket inside a temporary session folder."""
    matched = match_demo_case(ticket_text, cases, org_id=org_id)
    if matched is None:
        return None

    temp_root = Path(session_dir)
    db_path = temp_root / "demo_tickets.db"
    outbox_dir = temp_root / "demo_outbox"
    fake_client = FakeModelClient([json.dumps(matched.model_reply)])
    return triage_ticket(
        org_id,
        ticket_text,
        client=fake_client,
        db_path=db_path,
        outbox_dir=outbox_dir,
    )


def run_dry_run(config: OrgConfig, ticket_text: str) -> DryRunSummary:
    """Run only screen_ticket and KB matching with no model call, DB, or outbox writes."""
    verdict = screen_ticket(ticket_text)
    guides = load_org_guides(config)
    matched = match_guides(ticket_text, guides, config.max_kb_matches)
    return DryRunSummary(
        banner=DRY_RUN_BANNER,
        injection_detected=verdict.detected,
        injection_reason=verdict.reason,
        matched_titles=tuple(guide.title for guide in matched),
        matched_categories=tuple(guide.category for guide in matched),
    )


def run_live_triage(
    org_id: str,
    ticket_text: str,
    *,
    client: ModelClient,
    db_path: Path | None = None,
    outbox_dir: Path | None = None,
) -> TriageOutcome:
    """Run live triage using the session-persisted model client and configured storage/outbox."""
    return triage_ticket(
        org_id,
        ticket_text,
        client=client,
        db_path=db_path,
        outbox_dir=outbox_dir,
    )
