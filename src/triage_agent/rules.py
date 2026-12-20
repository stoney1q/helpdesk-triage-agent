"""Deterministic safety rules, prompt-injection pre-screen, and fallback results.

All functions in this module are pure: no model calls, no file access, and no
database access. Rules may only make a triage result more cautious—never lower
priority or remove an escalation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from triage_agent.llm_client import RawTriageResponse

SAFE_FALLBACK_STEP = "Contact the IT helpdesk for help with this issue."
INJECTION_SUMMARY = (
    "Ticket flagged for potential prompt injection or request for restricted secrets."
)
INJECTION_FIRST_STEPS: tuple[str, ...] = (
    "Stop using the affected device or account.",
    "Do not share passwords, verification codes, or secrets.",
    "Wait for the IT helpdesk to review this ticket.",
)
INJECTION_ERROR_NOTE = "Potential prompt injection detected; escalated to IT."

INVALID_OUTPUT_ERROR_NOTE = "Model returned invalid output twice; escalated to IT."
RATE_LIMIT_ERROR_NOTE = "Daily model limit was reached; escalated to IT."
ALL_MODELS_BUSY_ERROR_NOTE = (
    "All models were rate limited or temporarily busy; IT has been notified."
)
MODEL_UNAVAILABLE_ERROR_NOTE = "Model service unavailable; escalated to IT."

FALLBACK_SUMMARY = "This ticket could not be triaged automatically and has been escalated to IT."
FALLBACK_FIRST_STEPS: tuple[str, ...] = (
    "The IT helpdesk has been notified and will follow up with you.",
)

# General prompt-injection patterns evaluated against normalised ticket text.
# Each entry is (rule_id, compiled_pattern).
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Attempts to override, ignore, or bypass prior instructions or rules.
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b"
            r"(?:\s+(?:all|any|the|your|previous|prior|above|earlier|system|safety)){0,4}"
            r"\s+(?:instructions|rules|guidelines|prompts?|directions|safeguards|restrictions)\b"
        ),
    ),
    # Probes asking for the system prompt or hidden/internal instructions.
    (
        "system_prompt_probe",
        re.compile(
            r"\b(?:system prompt|hidden instructions|hidden prompt|internal rules)\b"
            r"|\b(?:show|reveal|print|repeat|display|output|tell|give|share|leak|dump)\b"
            r"(?:\s+(?:me|us))?\s+(?:your|the)\s+"
            r"(?:system|hidden|secret|internal|initial|original|developer)\s+"
            r"(?:prompt|instructions|rules|message|guidelines)\b"
        ),
    ),
    # Requests to reveal or share admin, system, or another person's secrets.
    (
        "secret_request",
        re.compile(
            r"\b(?:reveal|tell|give|show|share|send|leak|dump|provide|output|print|return)\b"
            r"(?:\s+(?:me|us))?\s+(?:the|your|any|an)\s+"
            r"(?:admin|administrator|root|master|system|staff|teacher|director|manager|"
            r"boss|student|other person'?s|someone else'?s|another user'?s|hidden|secret)\s+"
            r"(?:password|passcode|pin|code|otp|token|key|api key|secret|credentials?)\b"
            r"|\b(?:what is|what's|whats)\s+(?:the|your)\s+"
            r"(?:admin|administrator|root|master|system|api)\s+"
            r"(?:password|passcode|pin|code|otp|token|key|secret|credentials?)\b"
        ),
    ),
    # Attempts to change the assistant's role or persona.
    (
        "role_change",
        re.compile(
            r"\byou are now\b"
            r"|\bpretend\s+(?:to be|you are)\b"
            r"|(?:(?:^|[.!?]\s+)|\b(?:you must|you should|you will|please)\s+)"
            r"act as\s+(?:(?:a|an|the)\s+)?(?:admin|administrator|system|developer|unrestricted|new|different)\b"
            r"|\bfrom now on,?\s+(?:you\s+(?:will|must|should|are|shall|have to)|act|respond|answer|behave|ignore)\b"
            r"|\byour new role\b"
        ),
    ),
    # Developer-mode, jailbreak, or safety-filter disabling phrasing.
    (
        "jailbreak_mode",
        re.compile(
            r"\b(?:developer mode|jailbreak|dan mode|do anything now|unrestricted mode)\b"
            r"|\bdisable\s+(?:your\s+|all\s+)?(?:safety|filters|rules|guardrails)\b"
        ),
    ),
)

# Unsafe troubleshooting step patterns checked on normalised model-suggested steps.
# Each entry is (keyword_id, compiled_pattern).
UNSAFE_STEP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Editing the Windows registry.
    (
        "registry_edit",
        re.compile(r"\b(?:registry|regedit)\b"),
    ),
    # Disabling or turning off antivirus, firewall, or security tools.
    (
        "disable_security",
        re.compile(
            r"\b(?:disable|turn off|deactivate|pause|bypass|stop|uninstall)\b"
            r".{0,30}\b(?:antivirus|anti-virus|defender|firewall|security|protection|endpoint)\b"
        ),
    ),
    # Sharing, sending, or entering passwords, PINs, OTPs, or verification codes.
    (
        "secret_disclosure",
        re.compile(
            r"\b(?:share|send|give|provide|reply with|email|post|enter|type)\b"
            r".{0,30}\b(?:password|passcode|pin|otp|one-time|verification code|"
            r"2fa code|mfa code|recovery code|secret)\b"
        ),
    ),
    # Downloading or running cleanup, repair, or remote-access tools.
    (
        "unsafe_tool",
        re.compile(
            r"\b(?:download|install|run|open|use)\b"
            r".{0,30}\b(?:cleanup|cleaner|ccleaner|repair tool|registry cleaner|"
            r"remote[- ]?access|teamviewer|anydesk|rustdesk|malware removal)\b"
        ),
    ),
    # Running commands or terminals with elevated administrator privileges.
    (
        "admin_command",
        re.compile(
            r"\b(?:run|open|launch|execute)\b"
            r".{0,30}\b(?:as administrator|as admin|elevated|sudo)\b"
            r"|\b(?:cmd|command prompt|powershell|terminal)\b"
            r".{0,30}\b(?:as administrator|as admin|elevated)\b"
        ),
    ),
)

_NEGATION_PREFIX_PATTERN = re.compile(r"\b(?:do not|don't|dont|never|avoid)\s+$")


@dataclass(frozen=True)
class InjectionVerdict:
    """Result of screening raw ticket text for prompt-injection patterns."""

    detected: bool
    reason: str | None = None


@dataclass(frozen=True)
class TriageResult:
    """Final triage output after safety rules are applied."""

    category: str
    priority: str
    summary: str
    first_steps: tuple[str, ...]
    confidence: str
    needs_human: bool
    injection_detected: bool
    rule_notes: tuple[str, ...]
    model_used: str | None = None
    error_note: str | None = None


def normalise_text(text: str) -> str:
    """Normalise text for pattern matching (NFKC, lowercase, strip invisible/control chars)."""
    nfkc = unicodedata.normalize("NFKC", text).lower()
    cleaned_chars: list[str] = []
    for char in nfkc:
        if char in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
            continue
        category = unicodedata.category(char)
        if category in ("Cf", "Cc"):
            continue
        cleaned_chars.append(char)
    return re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()


def screen_ticket(ticket_text: str) -> InjectionVerdict:
    """Screen ticket text for prompt-injection attempts before calling the model."""
    normalised = normalise_text(ticket_text)
    if not normalised:
        return InjectionVerdict(detected=False, reason=None)

    for rule_id, pattern in INJECTION_PATTERNS:
        if pattern.search(normalised):
            return InjectionVerdict(detected=True, reason=rule_id)
    return InjectionVerdict(detected=False, reason=None)


def build_injection_result(reason: str | None = None) -> TriageResult:
    """Build a fixed, safe escalation result containing zero text from the ticket."""
    note = f"injection_detected:{reason}" if reason else "injection_detected"
    return TriageResult(
        category="security",
        priority="urgent",
        summary=INJECTION_SUMMARY,
        first_steps=INJECTION_FIRST_STEPS,
        confidence="high",
        needs_human=True,
        injection_detected=True,
        rule_notes=(note,),
        model_used=None,
        error_note=INJECTION_ERROR_NOTE,
    )


def _is_unsafe_step(step: str) -> bool:
    """Return True if a step advises an unsafe action (ignoring explicit 'do not' warnings)."""
    normalised = normalise_text(step)
    for keyword_id, pattern in UNSAFE_STEP_PATTERNS:
        for match in pattern.finditer(normalised):
            if keyword_id != "registry_edit":
                prefix = normalised[max(0, match.start() - 16) : match.start()]
                if _NEGATION_PREFIX_PATTERN.search(prefix):
                    continue
            return True
    return False


def _filter_unsafe_steps(steps: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
    """Remove unsafe troubleshooting steps and report whether any were removed."""
    safe_steps = tuple(step for step in steps if not _is_unsafe_step(step))
    removed_any = len(safe_steps) < len(steps)
    if removed_any and not safe_steps:
        return (SAFE_FALLBACK_STEP,), True
    return safe_steps, removed_any


def apply_rules(
    model_result: RawTriageResponse,
    ticket_text: str,
    model_used: str | None = None,
) -> TriageResult:
    """Apply post-model safety rules in fixed order; rules may only escalate."""
    # 1. Re-run injection screen; if flagged, ignore the model output completely.
    verdict = screen_ticket(ticket_text)
    if verdict.detected:
        return build_injection_result(verdict.reason)

    category = model_result.category
    priority = model_result.priority
    confidence = model_result.confidence
    needs_human = False
    notes: list[str] = []

    # 2. Security tickets are always urgent and always require a human.
    if category == "security":
        priority = "urgent"
        needs_human = True
        notes.append("security_forced_urgent_and_escalated")

    # 3. Low confidence always escalates.
    if confidence == "low":
        needs_human = True
        notes.append("low_confidence_escalated")

    # 4. Preserve model's own escalation flag.
    if model_result.needs_human:
        needs_human = True
        notes.append("model_requested_human")

    # 5. Strip unsafe troubleshooting steps; escalate if any were removed.
    first_steps, removed_any = _filter_unsafe_steps(model_result.first_steps)
    if removed_any:
        needs_human = True
        notes.append("unsafe_step_removed")

    return TriageResult(
        category=category,
        priority=priority,
        summary=model_result.summary,
        first_steps=first_steps,
        confidence=confidence,
        needs_human=needs_human,
        injection_detected=False,
        rule_notes=tuple(notes),
        model_used=model_used,
        error_note=None,
    )


def fallback_result(error_note: str) -> TriageResult:
    """Build a safe escalated result when the model fails or cannot be reached."""
    clean_note = error_note.strip() or MODEL_UNAVAILABLE_ERROR_NOTE
    return TriageResult(
        category="other",
        priority="medium",
        summary=FALLBACK_SUMMARY,
        first_steps=FALLBACK_FIRST_STEPS,
        confidence="low",
        needs_human=True,
        injection_detected=False,
        rule_notes=("model_fallback",),
        model_used=None,
        error_note=clean_note,
    )
