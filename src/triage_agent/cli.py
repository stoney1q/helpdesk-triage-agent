"""Command-line chat interface for the helpdesk triage agent."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from triage_agent.config import SUPPORTED_ORGS, ConfigError, OrgConfig, load_org_config
from triage_agent.knowledge_base import load_org_guides, match_guides
from triage_agent.llm_client import ModelClient, ModelUnavailableError
from triage_agent.rules import screen_ticket
from triage_agent.storage import list_tickets
from triage_agent.triage import TriageOutcome, format_cli_escalation_path, triage_ticket

DRY_RUN_BANNER = "DRY RUN - no model was called, nothing was saved"
EXIT_COMMANDS: frozenset[str] = frozenset({"/quit", "exit", "quit", "q"})
MAX_MENU_ATTEMPTS = 3
STRONG_USAGE_WARNING_THRESHOLD = 10
HISTORY_LIMIT = 10


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m triage_agent.cli",
        description="Interactive command-line helpdesk triage chat.",
    )
    parser.add_argument(
        "--org",
        choices=SUPPORTED_ORGS,
        default=None,
        help="Organisation short name (glory_school or ags).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only injection pre-screen and knowledge base matching (no model, no DB).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional override path for the SQLite ticket database.",
    )
    parser.add_argument(
        "--outbox",
        type=Path,
        default=None,
        help="Optional override path for the escalation outbox folder.",
    )
    return parser


def _load_org_choices() -> list[OrgConfig]:
    """Load OrgConfig objects for all supported organisations in fixed order."""
    return [load_org_config(org_id) for org_id in SUPPORTED_ORGS]


def _prompt_for_org(
    choices: Sequence[OrgConfig],
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> OrgConfig | None:
    """Display a numbered menu of organisations and allow up to 3 attempts."""
    output_fn("Select an organisation:")
    for index, cfg in enumerate(choices, start=1):
        output_fn(f"  {index}. {cfg.display_name}")

    for attempt in range(1, MAX_MENU_ATTEMPTS + 1):
        raw = input_fn("Enter number (1-2): ").strip()
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(choices):
                return choices[idx - 1]
        remaining = MAX_MENU_ATTEMPTS - attempt
        if remaining > 0:
            output_fn(f"Invalid choice. Please enter a number between 1 and {len(choices)}.")
        else:
            output_fn("Too many invalid choices. Exiting.")
    return None


def _print_help(output_fn: Callable[[str], None]) -> None:
    """Print available chat commands."""
    output_fn("Commands:")
    output_fn("  /help     Show this help message")
    output_fn("  /org      Switch organisation")
    output_fn("  /history  Show the 10 newest tickets for the current organisation")
    output_fn("  /quit     Exit the chat (also: exit, quit, q)")
    output_fn("Type one support ticket per line to triage it.")


def _print_history(
    config: OrgConfig,
    *,
    dry_run: bool,
    db_path: Path | None,
    output_fn: Callable[[str], None],
) -> None:
    """Show the 10 newest tickets for the current organisation."""
    if dry_run:
        output_fn("No history is available in dry-run mode.")
        return

    target_db = config.database_path if db_path is None else Path(db_path)
    if not target_db.is_file():
        output_fn(f"No history yet for {config.display_name}.")
        return

    rows = list_tickets(target_db, limit=HISTORY_LIMIT, organisation=config.org_id)
    if not rows:
        output_fn(f"No history yet for {config.display_name}.")
        return

    output_fn(f"Recent tickets for {config.display_name} (newest first):")
    for row in rows:
        esc_label = "yes" if row.escalated else "no"
        output_fn(
            f"  #{row.id} | {row.created_at} | {row.category} | "
            f"{row.priority} | escalated: {esc_label}"
        )


def _print_dry_run_result(
    config: OrgConfig,
    ticket_text: str,
    output_fn: Callable[[str], None],
) -> None:
    """Run only screen_ticket and KB matching without creating DB/outbox/model."""
    output_fn(DRY_RUN_BANNER)
    verdict = screen_ticket(ticket_text)
    if verdict.detected:
        output_fn(f"Injection check: FLAGGED (pattern: {verdict.reason})")
    else:
        output_fn("Injection check: clear")

    guides = load_org_guides(config)
    matched = match_guides(ticket_text, guides, config.max_kb_matches)
    if not matched:
        output_fn("Matched guides: none")
        return

    output_fn("Matched guides:")
    for guide in matched:
        output_fn(f"  - {guide.title} ({guide.category})")


def _print_outcome(outcome: TriageOutcome, output_fn: Callable[[str], None]) -> None:
    """Print a plain-text summary of a TriageOutcome without echoing ticket text."""
    result = outcome.result
    model_label = result.model_used if result.model_used else "none - no model was used"

    output_fn(f"Ticket ID: {outcome.ticket_id}")
    if result.injection_detected:
        output_fn("Notice: This ticket was flagged for IT and no model was used.")
    output_fn(f"Category: {result.category}")
    output_fn(f"Priority: {result.priority}")
    output_fn(f"Confidence: {result.confidence}")
    output_fn(f"Summary: {result.summary}")

    if result.first_steps:
        output_fn("First steps:")
        for index, step in enumerate(result.first_steps, start=1):
            output_fn(f"  {index}. {step}")
    else:
        output_fn("First steps: none")

    output_fn(f"Model used: {model_label}")
    if outcome.escalated and outcome.escalation_file is not None:
        rel_path = format_cli_escalation_path(outcome.escalation_file)
        output_fn(f"Escalated: yes (draft: {rel_path})")
    elif outcome.escalated:
        output_fn("Escalated: yes")
    else:
        output_fn("Escalated: no")

    if outcome.warnings:
        output_fn("Warnings:")
        for warning in outcome.warnings:
            output_fn(f"  - {warning}")


def _print_session_usage(model_counts: dict[str, int], output_fn: Callable[[str], None]) -> None:
    """Print per-model request counts with a stronger warning at 10+ on any one model."""
    summary = ", ".join(f"{name}: {count}" for name, count in model_counts.items())
    if any(count >= STRONG_USAGE_WARNING_THRESHOLD for count in model_counts.values()):
        output_fn(
            f"WARNING: Session model requests - {summary} "
            "(free tier allows about 20 requests per model per day)."
        )
    else:
        output_fn(
            f"Session model requests - {summary} "
            "(free tier allows about 20 requests per model per day)."
        )


def _friendly_config_error_message(config: OrgConfig) -> str:
    """Return a safe setup hint without ever printing API key values or raw errors."""
    return (
        "Could not call Gemini due to a configuration or authentication problem. "
        f"Copy .env.example to .env and add your GEMINI_API_KEY yourself, "
        f"and check model_name / fallback_models in orgs/{config.org_id}.yaml."
    )


def main(
    argv: Sequence[str] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    client: ModelClient | None = None,
) -> int:
    """Run the interactive helpdesk triage CLI chat."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    choices = _load_org_choices()

    try:
        if args.org is not None:
            current_org = load_org_config(args.org)
        else:
            selected = _prompt_for_org(choices, input_fn, output_fn)
            if selected is None:
                return 1
            current_org = selected
    except (KeyboardInterrupt, EOFError):
        output_fn("Goodbye.")
        return 0

    output_fn(f"Active organisation: {current_org.display_name}")
    if args.dry_run:
        output_fn(DRY_RUN_BANNER)
    output_fn("Type a support ticket (one line), or /help for commands.")

    model_counts: dict[str, int] = {}

    while True:
        try:
            raw_line = input_fn(f"[{current_org.org_id}]> ")
        except (KeyboardInterrupt, EOFError):
            output_fn("Goodbye.")
            return 0

        line = raw_line.strip()
        if not line:
            continue

        lowered = line.lower()
        if lowered in EXIT_COMMANDS:
            output_fn("Goodbye.")
            return 0
        if lowered == "/help":
            _print_help(output_fn)
            continue
        if lowered == "/history":
            _print_history(current_org, dry_run=args.dry_run, db_path=args.db, output_fn=output_fn)
            continue
        if lowered == "/org":
            try:
                switched = _prompt_for_org(choices, input_fn, output_fn)
            except (KeyboardInterrupt, EOFError):
                output_fn("Goodbye.")
                return 0
            if switched is not None:
                current_org = switched
                output_fn(f"Switched organisation to: {current_org.display_name}")
            else:
                output_fn(f"Keeping organisation: {current_org.display_name}")
            continue

        if args.dry_run:
            _print_dry_run_result(current_org, line, output_fn)
            continue

        try:
            outcome = triage_ticket(
                current_org.org_id,
                line,
                client=client,
                db_path=args.db,
                outbox_dir=args.outbox,
            )
        except ConfigError:
            output_fn(_friendly_config_error_message(current_org))
            continue
        except ModelUnavailableError as exc:
            if exc.is_config_error:
                output_fn(_friendly_config_error_message(current_org))
                continue
            raise
        except ValueError as exc:
            output_fn(f"Invalid ticket: {exc}")
            continue

        _print_outcome(outcome, output_fn)
        if outcome.model_attempts:
            for attempt in outcome.model_attempts:
                model_counts[attempt.model_name] = model_counts.get(attempt.model_name, 0) + 1
            _print_session_usage(model_counts, output_fn)


if __name__ == "__main__":
    raise SystemExit(main())
