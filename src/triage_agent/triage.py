"""Core helpdesk triage pipeline connecting config, KB, model, rules, storage, and outbox."""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from triage_agent.config import OrgConfig, load_org_config, validate_model_name
from triage_agent.escalation import EscalationError, write_escalation_draft
from triage_agent.knowledge_base import Guide, load_org_guides, match_guides
from triage_agent.llm_client import (
    AllModelsBusyError,
    GeminiClient,
    ModelAttempt,
    ModelClient,
    ModelOutputError,
    ModelOverloadedError,
    ModelUnavailableError,
    RateLimitError,
    build_prompt,
    call_model_with_fallback,
)
from triage_agent.rules import (
    ALL_MODELS_BUSY_ERROR_NOTE,
    INVALID_OUTPUT_ERROR_NOTE,
    MODEL_UNAVAILABLE_ERROR_NOTE,
    RATE_LIMIT_ERROR_NOTE,
    TriageResult,
    apply_rules,
    build_injection_result,
    fallback_result,
    screen_ticket,
)
from triage_agent.storage import init_db, mark_escalated, save_ticket

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_TICKET_LENGTH = 2000
TRUNCATION_RULE_NOTE = "ticket_truncated"
TRUNCATION_WARNING = (
    f"Ticket text exceeded {MAX_TICKET_LENGTH} characters and was truncated before processing."
)


def format_escalation_path(draft_path: Path, project_root: Path = PROJECT_ROOT) -> str:
    """Format an escalation draft path relative to project_root with forward slashes.

    If draft_path is outside project_root, return only the file name.
    """
    resolved_draft = Path(draft_path).resolve()
    resolved_root = Path(project_root).resolve()
    if resolved_draft.is_relative_to(resolved_root):
        return resolved_draft.relative_to(resolved_root).as_posix()
    return resolved_draft.name


def _attempt_warnings(attempts: tuple[ModelAttempt, ...]) -> list[str]:
    """Build warning strings for every skipped model attempt."""
    return [
        f"{attempt.model_name} skipped: {attempt.outcome}"
        for attempt in attempts
        if attempt.outcome != "answered"
    ]


def format_cli_escalation_path(draft_path: Path, project_root: Path = PROJECT_ROOT) -> str:
    """Format an escalation draft path for CLI display relative to project root when possible."""
    resolved_draft = Path(draft_path).resolve()
    resolved_root = Path(project_root).resolve()
    if resolved_draft.is_relative_to(resolved_root):
        return resolved_draft.relative_to(resolved_root).as_posix()
    return f"{resolved_draft.parent.name}/{resolved_draft.name}"


@dataclass(frozen=True)
class TriageOutcome:
    """Complete outcome of triaging, logging, and optionally escalating a ticket."""

    ticket_id: int
    organisation: str
    result: TriageResult
    escalated: bool
    escalation_file: Path | None
    warnings: tuple[str, ...]
    model_attempts: tuple[ModelAttempt, ...] = ()


def _sanitise_ticket_text(raw_text: str) -> str:
    """Strip control and zero-width characters while keeping readable newlines."""
    normalised = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned: list[str] = []
    for char in normalised:
        if char == "\n":
            cleaned.append("\n")
            continue
        if char == "\t":
            cleaned.append(" ")
            continue
        category = unicodedata.category(char)
        if category in ("Cc", "Cf"):
            continue
        cleaned.append(char)
    return "".join(cleaned).strip()


def _prepare_ticket_text(ticket_text: str) -> tuple[str, str, bool]:
    """Validate, sanitise, and truncate ticket text.

    Returns (full_cleaned_text, working_text, was_truncated).
    Raises ValueError for non-string or blank input.
    """
    if not isinstance(ticket_text, str):
        raise ValueError("Ticket text must be a string.")
    full_cleaned = _sanitise_ticket_text(ticket_text)
    if not full_cleaned:
        raise ValueError("Ticket text must not be empty or whitespace only.")
    if len(full_cleaned) > MAX_TICKET_LENGTH:
        return full_cleaned, full_cleaned[:MAX_TICKET_LENGTH], True
    return full_cleaned, full_cleaned, False


def _add_truncation_note(result: TriageResult) -> TriageResult:
    """Append the truncation rule note to a TriageResult if not already present."""
    if TRUNCATION_RULE_NOTE in result.rule_notes:
        return result
    return replace(result, rule_notes=(*result.rule_notes, TRUNCATION_RULE_NOTE))


def _resolve_config(
    org_name: str,
    *,
    orgs_dir: Path | None,
    db_path: Path | None,
    outbox_dir: Path | None,
) -> OrgConfig:
    """Load org config and apply optional test overrides for database/outbox paths."""
    config = load_org_config(org_name, orgs_dir=orgs_dir)
    if db_path is not None:
        config = replace(config, database_path=Path(db_path))
    if outbox_dir is not None:
        config = replace(config, outbox_dir=Path(outbox_dir))
    return config


def _run_model_and_rules(
    config: OrgConfig,
    *,
    full_ticket_text: str,
    working_ticket_text: str,
    client: ModelClient | None,
    guides_loader: Callable[[OrgConfig], list[Guide]],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    min_interval_seconds: float | None = None,
) -> tuple[TriageResult, list[str], tuple[ModelAttempt, ...]]:
    """Match guides, invoke the model (lazy-creating GeminiClient), and apply rules."""
    guides = guides_loader(config)
    matched = match_guides(working_ticket_text, guides, config.max_kb_matches)
    prompt = build_prompt(config, matched, working_ticket_text)

    if client is None:
        validate_model_name(config)
        kwargs: dict[str, object] = {"clock": clock, "sleep": sleep}
        if min_interval_seconds is not None:
            kwargs["min_interval_seconds"] = min_interval_seconds
        active_client: ModelClient = GeminiClient(**kwargs)  # type: ignore[arg-type]
    else:
        active_client = client

    try:
        response = call_model_with_fallback(active_client, prompt, config)
    except ModelOutputError as exc:
        return (
            fallback_result(INVALID_OUTPUT_ERROR_NOTE),
            _attempt_warnings(exc.attempts),
            exc.attempts,
        )
    except RateLimitError:
        return fallback_result(RATE_LIMIT_ERROR_NOTE), [], ()
    except AllModelsBusyError as exc:
        return (
            fallback_result(ALL_MODELS_BUSY_ERROR_NOTE),
            _attempt_warnings(exc.attempts),
            exc.attempts,
        )
    except ModelOverloadedError:
        return fallback_result(ALL_MODELS_BUSY_ERROR_NOTE), [], ()
    except ModelUnavailableError as exc:
        if exc.is_config_error:
            raise
        return fallback_result(MODEL_UNAVAILABLE_ERROR_NOTE), [], ()

    result = apply_rules(response.result, full_ticket_text, model_used=response.model_name)
    return result, _attempt_warnings(response.attempts), response.attempts


def triage_ticket(
    org_name: str,
    ticket_text: str,
    client: ModelClient | None = None,
    *,
    orgs_dir: Path | None = None,
    guides_loader: Callable[[OrgConfig], list[Guide]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    db_path: Path | None = None,
    outbox_dir: Path | None = None,
    model_override: str | None = None,
    min_interval_seconds: float | None = None,
) -> TriageOutcome:
    """Triage one support ticket end to end, log it to SQLite, and escalate if needed."""
    full_cleaned, working_text, was_truncated = _prepare_ticket_text(ticket_text)
    warnings: list[str] = []
    if was_truncated:
        warnings.append(TRUNCATION_WARNING)

    config = _resolve_config(
        org_name,
        orgs_dir=orgs_dir,
        db_path=db_path,
        outbox_dir=outbox_dir,
    )
    if model_override is not None:
        config = replace(config, model_name=model_override, fallback_models=())
    init_db(config.database_path)

    model_attempts: tuple[ModelAttempt, ...] = ()
    # Pre-screen the FULL text before any model call to catch late attacks and save quota.
    verdict = screen_ticket(full_cleaned)
    if verdict.detected:
        result = build_injection_result(verdict.reason)
    else:
        loader = load_org_guides if guides_loader is None else guides_loader
        result, model_warnings, model_attempts = _run_model_and_rules(
            config,
            full_ticket_text=full_cleaned,
            working_ticket_text=working_text,
            client=client,
            guides_loader=loader,
            clock=clock,
            sleep=sleep,
            min_interval_seconds=min_interval_seconds,
        )
        warnings.extend(model_warnings)

    if was_truncated:
        result = _add_truncation_note(result)

    ticket_id = save_ticket(config.database_path, config.org_id, working_text, result)
    escalated = False
    escalation_file: Path | None = None

    if result.needs_human:
        try:
            draft_path = write_escalation_draft(config, ticket_id, working_text, result)
            stored_path = format_escalation_path(draft_path)
            mark_escalated(config.database_path, ticket_id, stored_path)
            escalated = True
            escalation_file = draft_path
        except EscalationError:
            warnings.append(
                f"Ticket {ticket_id} was saved, but writing the escalation draft failed."
            )

    return TriageOutcome(
        ticket_id=ticket_id,
        organisation=config.org_id,
        result=result,
        escalated=escalated,
        escalation_file=escalation_file,
        warnings=tuple(warnings),
        model_attempts=model_attempts,
    )
