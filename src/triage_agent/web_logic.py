"""Non-UI logic for the Streamlit helpdesk triage web page.

All functions in this module are plain Python with no Streamlit dependency so
they can be unit-tested directly without starting a server.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import html
import json
from pathlib import Path
import re
import tomllib
from typing import Any

from triage_agent.cli import _friendly_config_error_message
from triage_agent.config import (
    DEFAULT_ASSETS_DIR,
    SUPPORTED_ORGS,
    OrgBranding,
    OrgConfig,
    load_org_config,
)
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
    "Click a sample card above, or switch to Dry run or Live mode."
)
EMPTY_INPUT_MESSAGE = "Please enter a support ticket before clicking Triage."
NO_MODEL_USED_LABEL = "none - no model was used"
DEMO_MODEL_USED_LABEL = "none (scripted demo replay)"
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
DEFAULT_STREAMLIT_CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"
FOOTER_TEXT = "Fictional organisations, demo project, nothing is ever emailed."
FICTIONAL_DEMO_PILL = "FICTIONAL DEMO"
TYPE_YOUR_OWN_LABEL = "Type your own ticket"
INFO_CHIPS: tuple[str, ...] = (
    "Security tickets always go to a human",
    "Ticket text is treated as data, never as instructions",
    "Nothing is ever emailed",
)

SECURITY_BANNER_TEXT = "SECURITY - escalated to IT"
ESCALATED_BANNER_TEXT = "ESCALATED - flagged for IT review"

# Shared neutral, semantic, and widget palette constants used by BOTH build_brand_css()
# and build_contrast_table() so contrast tests always verify the exact rendered colours.
SURFACE_WHITE = "#FFFFFF"
SIDEBAR_WHITE_RATIO = 0.92
MUTED_TEXT_COLOR = "#475569"
PLACEHOLDER_TEXT_COLOR = "#59636E"
TAB_INACTIVE_TEXT_COLOR = "#334155"
UI_BORDER_COLOR = "#64748B"
HEADER_TAGLINE_COLOR = "#F1F5F9"
DATAFRAME_HEADER_BG = "#E2E8F0"
DATAFRAME_HEADER_TEXT = "#111827"

SECURITY_BANNER_BG = "#FCE8E6"
SECURITY_BANNER_TEXT_COLOR = "#8B1E17"
SECURITY_BANNER_BORDER = "#C5221F"

ESCALATED_BANNER_BG = "#FEF3CD"
ESCALATED_BANNER_TEXT_COLOR = "#5C3D00"
ESCALATED_BANNER_BORDER = "#B7791F"

INFO_ALERT_BG = "#E8F1FB"
INFO_ALERT_TEXT_COLOR = "#143A66"
INFO_ALERT_BORDER = "#1D4ED8"

SUCCESS_ALERT_BG = "#E6F4EA"
SUCCESS_ALERT_TEXT_COLOR = "#13552B"
SUCCESS_ALERT_BORDER = "#1E7E3E"

MODE_BANNER_BG = "#EEF2F7"
MODE_BANNER_TEXT_COLOR = "#1A2433"

BADGE_URGENT_BG = "#FCE8E6"
BADGE_URGENT_TEXT_COLOR = "#8B1E17"
BADGE_MEDIUM_BG = "#FEF3CD"
BADGE_MEDIUM_TEXT_COLOR = "#5C3D00"
BADGE_LOW_BG = "#E6F4EA"
BADGE_LOW_TEXT_COLOR = "#13552B"
BADGE_NEUTRAL_BG = "#E8EEF5"
BADGE_NEUTRAL_TEXT_COLOR = "#1A2433"

STEP_TONE_COLORS: dict[str, tuple[str, str, str]] = {
    "ok": (SUCCESS_ALERT_BG, SUCCESS_ALERT_TEXT_COLOR, SUCCESS_ALERT_BORDER),
    "warn": (ESCALATED_BANNER_BG, ESCALATED_BANNER_TEXT_COLOR, ESCALATED_BANNER_BORDER),
    "alert": (SECURITY_BANNER_BG, SECURITY_BANNER_TEXT_COLOR, SECURITY_BANNER_BORDER),
    "muted": (BADGE_NEUTRAL_BG, TAB_INACTIVE_TEXT_COLOR, UI_BORDER_COLOR),
}

# Fixed per-category badge palette: (background, text, border).
# Shared by build_brand_css() and build_contrast_table().
CATEGORY_BADGE_COLORS: dict[str, tuple[str, str, str]] = {
    "hardware": ("#E8EEF5", "#1E3A5F", "#3B5B84"),
    "network": ("#E6F2FA", "#0C4A6E", "#0284C7"),
    "account_access": ("#EFEAFF", "#4C1D95", "#6D28D9"),
    "software": ("#E6F4EA", "#13552B", "#1E7E3E"),
    "security": ("#FCE8E6", "#8B1E17", "#C5221F"),
    "other": ("#F3F4F6", "#374151", "#6B7280"),
}

PRIORITY_BADGE_MAP: dict[str, tuple[str, str, str]] = {
    "urgent": ("Priority: URGENT", "red", ":material/priority_high:"),
    "medium": ("Priority: MEDIUM", "orange", ":material/flag:"),
    "low": ("Priority: LOW", "green", ":material/low_priority:"),
}

_HEX_COLOR_PATTERN = re.compile(r"\A#[0-9A-Fa-f]{6}\Z")
_FICTIONAL_SUFFIX_PATTERN = re.compile(r"\s*\(fictional\)\s*\Z", re.IGNORECASE)
_UNSAFE_SVG_PATTERN = re.compile(
    r"<\s*(?:script|foreignobject|image|iframe|object|embed)\b"
    r"|\bon[a-z]+\s*="
    r"|javascript:",
    re.IGNORECASE,
)

CATEGORY_LABELS: dict[str, str] = {
    "hardware": "Hardware",
    "network": "Network",
    "account_access": "Account access",
    "software": "Software",
    "security": "Security",
    "other": "Other",
}

__all__ = [
    "BADGE_LOW_BG",
    "BADGE_LOW_TEXT_COLOR",
    "BADGE_MEDIUM_BG",
    "BADGE_MEDIUM_TEXT_COLOR",
    "BADGE_NEUTRAL_BG",
    "BADGE_NEUTRAL_TEXT_COLOR",
    "BADGE_URGENT_BG",
    "BADGE_URGENT_TEXT_COLOR",
    "CATEGORY_BADGE_COLORS",
    "CATEGORY_LABELS",
    "ContrastCheck",
    "DATAFRAME_HEADER_BG",
    "DATAFRAME_HEADER_TEXT",
    "DEFAULT_DEMO_CASES_PATH",
    "DEFAULT_STREAMLIT_CONFIG_PATH",
    "DEMO_MODE_BANNER",
    "DEMO_MODEL_USED_LABEL",
    "DEMO_NO_MATCH_MESSAGE",
    "DRY_RUN_BANNER",
    "DemoCase",
    "DryRunSummary",
    "EMPTY_INPUT_MESSAGE",
    "ESCALATED_BANNER_BG",
    "ESCALATED_BANNER_BORDER",
    "ESCALATED_BANNER_TEXT",
    "ESCALATED_BANNER_TEXT_COLOR",
    "FICTIONAL_DEMO_PILL",
    "FOOTER_TEXT",
    "FormattedOutcome",
    "HEADER_TAGLINE_COLOR",
    "HISTORY_LIMIT",
    "HISTORY_UNAVAILABLE_MESSAGE",
    "INFO_ALERT_BG",
    "INFO_ALERT_BORDER",
    "INFO_ALERT_TEXT_COLOR",
    "INFO_CHIPS",
    "INJECTION_NOTICE_TEXT",
    "LIVE_ACK_LABEL",
    "LIVE_ACK_REQUIRED_MESSAGE",
    "LIVE_QUOTA_NOTICE",
    "LIVE_QUOTA_TEXT",
    "MAX_TICKET_LENGTH",
    "MODES",
    "MODE_BANNER_BG",
    "MODE_BANNER_TEXT_COLOR",
    "MODE_DEMO",
    "MODE_DESCRIPTIONS",
    "MODE_DRY_RUN",
    "MODE_LIVE",
    "MUTED_TEXT_COLOR",
    "NO_MODEL_USED_LABEL",
    "PLACEHOLDER_TEXT_COLOR",
    "PRIORITY_BADGE_MAP",
    "PipelineStep",
    "SECURITY_BANNER_BG",
    "SECURITY_BANNER_BORDER",
    "SECURITY_BANNER_TEXT",
    "SECURITY_BANNER_TEXT_COLOR",
    "SIDEBAR_WHITE_RATIO",
    "STEP_TONE_COLORS",
    "STRONG_USAGE_WARNING_THRESHOLD",
    "SUCCESS_ALERT_BG",
    "SUCCESS_ALERT_BORDER",
    "SUCCESS_ALERT_TEXT_COLOR",
    "SURFACE_WHITE",
    "SessionUsage",
    "TAB_INACTIVE_TEXT_COLOR",
    "TYPE_YOUR_OWN_LABEL",
    "UI_BORDER_COLOR",
    "build_brand_css",
    "build_brand_html",
    "build_contrast_table",
    "build_history_rows",
    "build_step_trail",
    "can_run_live",
    "contrast_ratio",
    "derive_sidebar_tint",
    "find_failing_contrast_pairs",
    "format_outcome_for_display",
    "friendly_config_error_message",
    "get_demo_cases_for_org",
    "get_mode_description",
    "get_model_chain",
    "get_session_usage",
    "history_available_in_mode",
    "load_demo_cases",
    "load_logo_svg",
    "load_org_configs",
    "load_streamlit_config",
    "match_demo_case",
    "normalise_for_match",
    "relative_luminance",
    "run_demo_triage",
    "run_dry_run",
    "run_live_triage",
    "strip_fictional_suffix",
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
    category: str = ""
    category_label: str = ""

    def __post_init__(self) -> None:
        if not self.category:
            cat = str(self.model_reply.get("category", "other"))
            object.__setattr__(self, "category", cat)
        if not self.category_label:
            object.__setattr__(
                self,
                "category_label",
                CATEGORY_LABELS.get(self.category, self.category),
            )


@dataclass(frozen=True)
class PipelineStep:
    """One plain-text step chip showing what happened in the triage pipeline."""

    name: str
    status: str
    tone: str  # "ok", "warn", "alert", or "muted"

    @property
    def label(self) -> str:
        return f"{self.name}: {self.status}"


@dataclass(frozen=True)
class ContrastCheck:
    """One foreground/background WCAG contrast check entry."""

    name: str
    foreground: str
    background: str
    min_ratio: float = 4.5


@dataclass(frozen=True)
class FormattedOutcome:
    """Plain-string view model for rendering a TriageOutcome safely in Streamlit."""

    category: str
    category_label: str
    priority: str
    priority_label: str
    priority_color: str
    priority_icon: str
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
    step_trail: tuple[PipelineStep, ...] = ()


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


def load_streamlit_config(path: Path = DEFAULT_STREAMLIT_CONFIG_PATH) -> dict[str, Any]:
    """Load .streamlit/config.toml as a plain dict."""
    config_path = Path(path)
    return tomllib.loads(config_path.read_text(encoding="utf-8"))


def strip_fictional_suffix(display_name: str) -> str:
    """Remove a trailing '(Fictional)' marker so it can appear in a separate pill."""
    cleaned = _FICTIONAL_SUFFIX_PATTERN.sub("", display_name).strip()
    return cleaned or display_name.strip()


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

    category = str(reply["category"])
    return DemoCase(
        id=case_id.strip(),
        label=label.strip(),
        organisation=organisation,
        text=text.strip(),
        model_reply=dict(reply),
        category=category,
        category_label=CATEGORY_LABELS.get(category, category),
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


def _require_hex_color(value: str, name: str) -> str:
    """Validate that a colour passed to CSS/contrast helpers is strict #RRGGBB hex."""
    if not isinstance(value, str) or not _HEX_COLOR_PATTERN.match(value):
        raise ValueError(f"Invalid hex colour for {name}: {value!r}")
    return value.upper()


def _channel_to_linear(channel_byte: int) -> float:
    """Convert an 8-bit sRGB channel (0..255) to linear light value."""
    srgb = channel_byte / 255.0
    if srgb <= 0.03928:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    """Return WCAG relative luminance (0.0 to 1.0) for a #RRGGBB colour."""
    clean = _require_hex_color(hex_color, "luminance")
    red = _channel_to_linear(int(clean[1:3], 16))
    green = _channel_to_linear(int(clean[3:5], 16))
    blue = _channel_to_linear(int(clean[5:7], 16))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(foreground: str, background: str) -> float:
    """Return WCAG contrast ratio between two #RRGGBB colours."""
    lum1 = relative_luminance(foreground)
    lum2 = relative_luminance(background)
    lighter = max(lum1, lum2)
    darker = min(lum1, lum2)
    return (lighter + 0.05) / (darker + 0.05)


def derive_sidebar_tint(
    primary_color: str,
    *,
    white_ratio: float = SIDEBAR_WHITE_RATIO,
) -> str:
    """Mix a validated #RRGGBB brand primary with white to produce a subtle sidebar tint."""
    clean = _require_hex_color(primary_color, "primary_color")
    if isinstance(white_ratio, bool) or not (0.0 <= white_ratio <= 1.0):
        raise ValueError(f"white_ratio must be between 0.0 and 1.0, got {white_ratio!r}")
    weight = 1.0 - white_ratio
    red = round(int(clean[1:3], 16) * weight + 255 * white_ratio)
    green = round(int(clean[3:5], 16) * weight + 255 * white_ratio)
    blue = round(int(clean[5:7], 16) * weight + 255 * white_ratio)
    return f"#{red:02X}{green:02X}{blue:02X}"


def build_contrast_table(
    config: OrgConfig,
    *,
    theme_config: dict[str, Any] | None = None,
) -> tuple[ContrastCheck, ...]:
    """Return every foreground/background pair actually used on the page for config."""
    branding = config.branding
    primary = _require_hex_color(branding.primary_color, "primary_color")
    background = _require_hex_color(branding.background_color, "background_color")
    text = _require_hex_color(branding.text_color, "text_color")
    sidebar_bg = derive_sidebar_tint(primary)
    org = config.org_id

    checks: list[ContrastCheck] = [
        # Page body, headings, labels, captions, placeholder, footer
        ContrastCheck(f"{org}: body text on page background", text, background, 4.5),
        ContrastCheck(f"{org}: body text on white card", text, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: primary text/link on page background", primary, background, 4.5),
        ContrastCheck(f"{org}: primary text/link on white card", primary, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: header title on brand primary", SURFACE_WHITE, primary, 4.5),
        ContrastCheck(f"{org}: header tagline on brand primary", HEADER_TAGLINE_COLOR, primary, 4.5),
        ContrastCheck(f"{org}: header pill text on white", primary, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: caption/muted text on page background", MUTED_TEXT_COLOR, background, 4.5),
        ContrastCheck(f"{org}: caption/muted text on white card", MUTED_TEXT_COLOR, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: widget label on page background", text, background, 4.5),
        ContrastCheck(f"{org}: text area input text on white", text, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: text area placeholder on white", PLACEHOLDER_TEXT_COLOR, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: footer text on page background", text, background, 4.5),
        # Tabs
        ContrastCheck(f"{org}: active tab text on page background", primary, background, 4.5),
        ContrastCheck(f"{org}: inactive tab text on page background", TAB_INACTIVE_TEXT_COLOR, background, 4.5),
        ContrastCheck(f"{org}: active tab underline on page background", primary, background, 3.0),
        # Sidebar
        ContrastCheck(f"{org}: sidebar body text on sidebar tint", text, sidebar_bg, 4.5),
        ContrastCheck(f"{org}: sidebar heading/selected on sidebar tint", primary, sidebar_bg, 4.5),
        ContrastCheck(f"{org}: sidebar caption text on sidebar tint", MUTED_TEXT_COLOR, sidebar_bg, 4.5),
        ContrastCheck(f"{org}: sidebar selectbox text on white", text, SURFACE_WHITE, 4.5),
        # Buttons, inputs, focus rings, borders
        ContrastCheck(f"{org}: primary button text on brand primary", SURFACE_WHITE, primary, 4.5),
        ContrastCheck(f"{org}: secondary/sample button text on white", primary, SURFACE_WHITE, 4.5),
        ContrastCheck(f"{org}: UI input border on page background", UI_BORDER_COLOR, background, 3.0),
        ContrastCheck(f"{org}: UI input border on white", UI_BORDER_COLOR, SURFACE_WHITE, 3.0),
        ContrastCheck(f"{org}: UI input border on sidebar tint", UI_BORDER_COLOR, sidebar_bg, 3.0),
        ContrastCheck(f"{org}: focus ring on page background", primary, background, 3.0),
        ContrastCheck(f"{org}: focus ring on sidebar tint", primary, sidebar_bg, 3.0),
        # Banners & alerts
        ContrastCheck(f"{org}: security banner text on bg", SECURITY_BANNER_TEXT_COLOR, SECURITY_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: security banner border on page bg", SECURITY_BANNER_BORDER, background, 3.0),
        ContrastCheck(f"{org}: escalated banner text on bg", ESCALATED_BANNER_TEXT_COLOR, ESCALATED_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: escalated banner border on page bg", ESCALATED_BANNER_BORDER, background, 3.0),
        ContrastCheck(f"{org}: mode banner text on bg", MODE_BANNER_TEXT_COLOR, MODE_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: info alert text on bg", INFO_ALERT_TEXT_COLOR, INFO_ALERT_BG, 4.5),
        ContrastCheck(f"{org}: info alert border on page bg", INFO_ALERT_BORDER, background, 3.0),
        ContrastCheck(f"{org}: warning alert text on bg", ESCALATED_BANNER_TEXT_COLOR, ESCALATED_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: error alert text on bg", SECURITY_BANNER_TEXT_COLOR, SECURITY_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: success alert text on bg", SUCCESS_ALERT_TEXT_COLOR, SUCCESS_ALERT_BG, 4.5),
        # Badges & step chips
        ContrastCheck(f"{org}: urgent badge text on bg", BADGE_URGENT_TEXT_COLOR, BADGE_URGENT_BG, 4.5),
        ContrastCheck(f"{org}: medium badge text on bg", BADGE_MEDIUM_TEXT_COLOR, BADGE_MEDIUM_BG, 4.5),
        ContrastCheck(f"{org}: low badge text on bg", BADGE_LOW_TEXT_COLOR, BADGE_LOW_BG, 4.5),
        ContrastCheck(f"{org}: neutral badge/chip text on bg", BADGE_NEUTRAL_TEXT_COLOR, BADGE_NEUTRAL_BG, 4.5),
        ContrastCheck(f"{org}: step ok text on bg", SUCCESS_ALERT_TEXT_COLOR, SUCCESS_ALERT_BG, 4.5),
        ContrastCheck(f"{org}: step warn text on bg", ESCALATED_BANNER_TEXT_COLOR, ESCALATED_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: step alert text on bg", SECURITY_BANNER_TEXT_COLOR, SECURITY_BANNER_BG, 4.5),
        ContrastCheck(f"{org}: step muted text on bg", TAB_INACTIVE_TEXT_COLOR, BADGE_NEUTRAL_BG, 4.5),
        # Dataframe header & expander
        ContrastCheck(f"{org}: dataframe header text on header bg", DATAFRAME_HEADER_TEXT, DATAFRAME_HEADER_BG, 4.5),
        ContrastCheck(f"{org}: expander header text on white", text, SURFACE_WHITE, 4.5),
    ]

    # Sample card category badges (all 6 categories from CATEGORY_BADGE_COLORS).
    for category, (cat_bg, cat_text, cat_border) in CATEGORY_BADGE_COLORS.items():
        checks.append(
            ContrastCheck(f"{org}: category badge '{category}' text on bg", cat_text, cat_bg, 4.5)
        )
        checks.append(
            ContrastCheck(
                f"{org}: category badge '{category}' border on white",
                cat_border,
                SURFACE_WHITE,
                3.0,
            )
        )

    if theme_config is not None:
        theme = theme_config.get("theme", {})
        t_primary = _require_hex_color(theme["primaryColor"], "theme.primaryColor")
        t_bg = _require_hex_color(theme["backgroundColor"], "theme.backgroundColor")
        t_sec = _require_hex_color(
            theme["secondaryBackgroundColor"],
            "theme.secondaryBackgroundColor",
        )
        t_text = _require_hex_color(theme["textColor"], "theme.textColor")
        checks.extend(
            [
                ContrastCheck("config.toml: textColor on backgroundColor", t_text, t_bg, 4.5),
                ContrastCheck(
                    "config.toml: textColor on secondaryBackgroundColor",
                    t_text,
                    t_sec,
                    4.5,
                ),
                ContrastCheck("config.toml: primaryColor on backgroundColor", t_primary, t_bg, 4.5),
                ContrastCheck("config.toml: white text on primaryColor", SURFACE_WHITE, t_primary, 4.5),
            ]
        )
        if "borderColor" in theme:
            t_border = _require_hex_color(theme["borderColor"], "theme.borderColor")
            checks.append(ContrastCheck("config.toml: borderColor on backgroundColor", t_border, t_bg, 3.0))
        if "linkColor" in theme:
            t_link = _require_hex_color(theme["linkColor"], "theme.linkColor")
            checks.append(ContrastCheck("config.toml: linkColor on backgroundColor", t_link, t_bg, 4.5))
        if "dataframeHeaderBackgroundColor" in theme and "dataframeHeaderTextColor" in theme:
            df_bg = _require_hex_color(
                theme["dataframeHeaderBackgroundColor"],
                "theme.dataframeHeaderBackgroundColor",
            )
            df_text = _require_hex_color(
                theme["dataframeHeaderTextColor"],
                "theme.dataframeHeaderTextColor",
            )
            checks.append(
                ContrastCheck(
                    "config.toml: dataframeHeaderTextColor on dataframeHeaderBackgroundColor",
                    df_text,
                    df_bg,
                    4.5,
                )
            )

    return tuple(checks)


def find_failing_contrast_pairs(
    checks: Sequence[ContrastCheck],
) -> list[tuple[ContrastCheck, float]]:
    """Return all contrast checks that fall below their required minimum ratio."""
    failing: list[tuple[ContrastCheck, float]] = []
    for check in checks:
        ratio = contrast_ratio(check.foreground, check.background)
        if ratio < check.min_ratio:
            failing.append((check, ratio))
    return failing


def build_brand_css(branding: OrgBranding) -> str:
    """Build scoped CSS strictly from validated OrgBranding hex colours and fixed constants.

    Selectors use stable data-testid attributes and .st-key-* container classes where
    possible. Each selector group is commented because Streamlit's DOM can change between
    releases.
    """
    primary = _require_hex_color(branding.primary_color, "primary_color")
    accent = _require_hex_color(branding.accent_color, "accent_color")
    background = _require_hex_color(branding.background_color, "background_color")
    text = _require_hex_color(branding.text_color, "text_color")
    sidebar_bg = derive_sidebar_tint(primary)

    category_badge_css = "".join(
        f'[class*="st-key-cat_badge_{cat}_"] .stMarkdownBadge {{'
        f" background-color: {cat_bg} !important; color: {cat_text} !important;"
        f" border: 1px solid {cat_border}; font-weight: 600; }}\n"
        for cat, (cat_bg, cat_text, cat_border) in CATEGORY_BADGE_COLORS.items()
    )

    return (
        ":root {"
        f" --brand-primary: {primary};"
        f" --brand-accent: {accent};"
        f" --brand-bg: {background};"
        f" --brand-text: {text};"
        f" --brand-sidebar-bg: {sidebar_bg};"
        f" --brand-muted: {MUTED_TEXT_COLOR};"
        f" --brand-placeholder: {PLACEHOLDER_TEXT_COLOR};"
        f" --brand-tab-inactive: {TAB_INACTIVE_TEXT_COLOR};"
        f" --brand-border: {UI_BORDER_COLOR};"
        " }\n"
        # Base page surface and text colour (Streamlit root app container).
        ".stApp {"
        " background-color: var(--brand-bg); color: var(--brand-text); }\n"
        # Brand header banner with 72px SVG logo, fictional demo pill, single-line fluid title, accent stripe.
        ".brand-header {"
        " display: flex; align-items: center; gap: 1rem;"
        " background-color: var(--brand-primary); color: #FFFFFF;"
        " border-bottom: 4px solid var(--brand-accent);"
        " border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 1rem;"
        " box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08); }\n"
        ".brand-header-logo { width: 72px; height: 72px; flex-shrink: 0; }\n"
        ".brand-header-logo svg { width: 100%; height: 100%; display: block; }\n"
        ".brand-header-text { min-width: 0; max-width: 100%; flex: 1; }\n"
        ".brand-header-pill {"
        " display: inline-block; background-color: #FFFFFF; color: var(--brand-primary);"
        " border: 1px solid var(--brand-accent); border-radius: 999px;"
        " font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;"
        " line-height: 1.2; padding: 0.15rem 0.55rem; margin-bottom: 0.25rem; }\n"
        ".brand-header-title {"
        " font-size: clamp(1.0rem, 2.2vw, 1.48rem); font-weight: 700; line-height: 1.2;"
        " margin: 0; color: #FFFFFF; white-space: nowrap; overflow-wrap: break-word; max-width: 100%; }\n"
        ".brand-header-tagline {"
        f" font-size: 0.94rem; font-weight: 400; margin: 0.25rem 0 0 0; color: {HEADER_TAGLINE_COLOR}; }}\n"
        # Heading anchor chain-link icons (checked against Streamlit 1.68.0 StreamlitMarkdown JS).
        "/* Heading anchor icons: checked against Streamlit 1.68.0. */\n"
        '[data-testid="stHeaderActionElements"] a[aria-label="Link to heading"],'
        ' [data-testid="stHeaderActionElements"] a[href^="#"] {'
        " display: none; }\n"
        # Links: brand primary with underline so links never rely on colour alone.
        ".stApp a, .stApp a:visited {"
        " color: var(--brand-primary); text-decoration: underline; }\n"
        # Focus rings: high-contrast brand primary outline for keyboard navigation.
        ".stApp :focus-visible {"
        " outline: 3px solid var(--brand-primary); outline-offset: 2px; }\n"
        # Sidebar surface, border, headings, and body text (data-testid="stSidebar").
        '[data-testid="stSidebar"] {'
        " background-color: var(--brand-sidebar-bg); color: var(--brand-text);"
        " border-right: 1px solid var(--brand-border); }\n"
        '[data-testid="stSidebar"] h1,'
        ' [data-testid="stSidebar"] h2,'
        ' [data-testid="stSidebar"] h3 {'
        " color: var(--brand-primary); }\n"
        '[data-testid="stSidebar"] p,'
        ' [data-testid="stSidebar"] label,'
        ' [data-testid="stSidebar"] span {'
        " color: var(--brand-text); }\n"
        # Widget labels across main area and sidebar (data-testid="stWidgetLabel").
        '[data-testid="stWidgetLabel"],'
        ' [data-testid="stWidgetLabel"] p,'
        ' [data-testid="stWidgetLabel"] label {'
        " color: var(--brand-text); font-weight: 600; opacity: 1; }\n"
        # Captions (data-testid="stCaptionContainer"): prevent faded dark-theme gray text.
        '[data-testid="stCaptionContainer"],'
        ' [data-testid="stCaptionContainer"] p {'
        " color: var(--brand-muted); opacity: 1; }\n"
        # Tabs (data-testid="stTabs" / "stTab"): active text/underline in brand primary, inactive readable.
        '[data-testid="stTabs"] [data-testid="stTab"] {'
        " color: var(--brand-tab-inactive); font-weight: 600; opacity: 1; }\n"
        '[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {'
        " color: var(--brand-primary); border-bottom: 3px solid var(--brand-primary); }\n"
        '[data-testid="stTabs"] [data-testid="stTabPanel"] {'
        " color: var(--brand-text); }\n"
        # Radio buttons and checkboxes (checked against Streamlit 1.68.0 React Aria Radio & Checkbox JS).
        # Radio DOM: label[data-testid="stRadioOption"] > span(hidden input) + div(row) > div:first-child(ring) > div(dot).
        '[data-testid="stRadio"] label,'
        ' [data-testid="stRadio"] p,'
        ' [data-testid="stRadioOption"],'
        ' [data-testid="stCheckbox"] label,'
        ' [data-testid="stCheckbox"] p {'
        " color: var(--brand-text); opacity: 1; }\n"
        '[data-testid="stRadio"] [data-testid="stRadioOption"] > div > div:first-child {'
        " border-color: var(--brand-border); }\n"
        '[data-testid="stRadio"] [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {'
        " background-color: var(--brand-primary); border-color: var(--brand-primary); }\n"
        '[data-testid="stRadio"] [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {'
        " background-color: #FFFFFF; }\n"
        '[data-testid="stRadio"] [data-testid="stRadioOption"][data-selected="true"] p {'
        " color: var(--brand-primary); font-weight: 600; }\n"
        # Checkbox DOM: div[data-testid="stCheckbox"] > label[data-selected] > span(hidden input) + div:first-of-type(box) > svg.
        '[data-testid="stCheckbox"] label > div:first-of-type {'
        " border-color: var(--brand-border); }\n"
        '[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {'
        " background-color: var(--brand-primary); border-color: var(--brand-primary); }\n"
        '[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type svg {'
        " stroke: #FFFFFF; fill: none; }\n"
        # Selectbox control and virtual dropdown menu (data-testid="stSelectbox", "stSelectboxVirtualDropdown").
        '[data-testid="stSelectbox"] input,'
        ' [data-testid="stSelectbox"] [role="combobox"],'
        ' [data-testid="stSelectbox"] [data-baseweb="select"] > div {'
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border: 1px solid var(--brand-border); border-radius: 6px; }\n"
        '[data-testid="stSelectbox"] svg {'
        " color: var(--brand-text); fill: var(--brand-text); }\n"
        '[data-testid="stSelectboxVirtualDropdown"],'
        ' [data-testid="stSelectboxVirtualDropdown"] [role="option"],'
        ' [role="listbox"], [role="listbox"] [role="option"] {'
        " background-color: #FFFFFF; color: var(--brand-text); }\n"
        # Text area and placeholder text (data-testid="stTextArea").
        '[data-testid="stTextArea"] textarea {'
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border: 1px solid var(--brand-border); }\n"
        '[data-testid="stTextArea"] textarea::placeholder {'
        " color: var(--brand-placeholder); opacity: 1; }\n"
        # Primary form submit button and secondary/sample card buttons (data-testid="stButton").
        ".stFormSubmitButton button {"
        " background-color: var(--brand-primary); color: #FFFFFF;"
        " border: 2px solid var(--brand-primary); border-radius: 8px; font-weight: 600; }\n"
        ".stFormSubmitButton button:hover {"
        " background-color: var(--brand-primary); border-color: var(--brand-accent); color: #FFFFFF; }\n"
        '[data-testid="stButton"] button {'
        " background-color: #FFFFFF; color: var(--brand-primary);"
        " border: 1px solid var(--brand-border); border-radius: 8px; font-weight: 600; }\n"
        '[data-testid="stButton"] button:hover {'
        " background-color: var(--brand-sidebar-bg); border-color: var(--brand-primary);"
        " color: var(--brand-primary); }\n"
        # Expander header and body (data-testid="stExpander").
        '[data-testid="stExpander"] {'
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border: 1px solid var(--brand-border); border-radius: 8px; }\n"
        '[data-testid="stExpander"] summary,'
        ' [data-testid="stExpander"] summary p,'
        ' [data-testid="stExpander"] summary span,'
        ' [data-testid="stExpander"] summary svg {'
        " color: var(--brand-text); fill: var(--brand-text); }\n"
        # Alerts (data-testid="stAlertContainer" wrapping "stAlertContent*").
        '[data-testid="stAlertContainer"], [data-testid="stAlert"] {'
        " border-radius: 8px; opacity: 1; }\n"
        '[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]),'
        ' [data-testid="stAlertContentInfo"] {'
        f" background-color: {INFO_ALERT_BG}; color: {INFO_ALERT_TEXT_COLOR};"
        f" border-left: 5px solid {INFO_ALERT_BORDER}; border-radius: 8px; }}\n"
        '[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),'
        ' [data-testid="stAlertContentWarning"] {'
        f" background-color: {ESCALATED_BANNER_BG}; color: {ESCALATED_BANNER_TEXT_COLOR};"
        f" border-left: 5px solid {ESCALATED_BANNER_BORDER}; border-radius: 8px; }}\n"
        '[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]),'
        ' [data-testid="stAlertContentError"] {'
        f" background-color: {SECURITY_BANNER_BG}; color: {SECURITY_BANNER_TEXT_COLOR};"
        f" border-left: 5px solid {SECURITY_BANNER_BORDER}; border-radius: 8px; }}\n"
        '[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]),'
        ' [data-testid="stAlertContentSuccess"] {'
        f" background-color: {SUCCESS_ALERT_BG}; color: {SUCCESS_ALERT_TEXT_COLOR};"
        f" border-left: 5px solid {SUCCESS_ALERT_BORDER}; border-radius: 8px; }}\n"
        '[data-testid="stAlertContainer"] [data-testid^="stAlertContent"] {'
        " border-left: none; }\n"
        '[data-testid="stAlertContainer"] p,'
        ' [data-testid="stAlertContainer"] span {'
        " color: inherit; opacity: 1; }\n"
        # Native st.badge (.stMarkdownBadge in Streamlit 1.68 sets inline colour/bg, so !important overrides it).
        ".stMarkdownBadge {"
        f" background-color: {BADGE_NEUTRAL_BG} !important; color: {BADGE_NEUTRAL_TEXT_COLOR} !important;"
        " opacity: 1; border-radius: 6px; padding: 0.15rem 0.45rem; }\n"
        ".stMarkdownBadge * { color: inherit !important; }\n"
        ".st-key-info_chips .stMarkdownBadge,"
        ' .st-key-result_meta_chips .stMarkdownBadge,'
        ' [class*="st-key-step_chip_"] .stMarkdownBadge {'
        " white-space: normal; line-height: 1.3; }\n"
        ".st-key-priority_badge_urgent .stMarkdownBadge {"
        f" background-color: {BADGE_URGENT_BG} !important; color: {BADGE_URGENT_TEXT_COLOR} !important;"
        f" border: 1px solid {SECURITY_BANNER_BORDER}; font-weight: 700; }}\n"
        ".st-key-priority_badge_medium .stMarkdownBadge {"
        f" background-color: {BADGE_MEDIUM_BG} !important; color: {BADGE_MEDIUM_TEXT_COLOR} !important;"
        f" border: 1px solid {ESCALATED_BANNER_BORDER}; font-weight: 700; }}\n"
        ".st-key-priority_badge_low .stMarkdownBadge {"
        f" background-color: {BADGE_LOW_BG} !important; color: {BADGE_LOW_TEXT_COLOR} !important;"
        f" border: 1px solid {SUCCESS_ALERT_BORDER}; font-weight: 700; }}\n"
        # Dataframe container and header styling (canvas headers also read .streamlit/config.toml).
        '[data-testid="stDataFrame"] {'
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border: 1px solid var(--brand-border); border-radius: 8px; }\n"
        '[data-testid="stDataFrame"] th {'
        f" background-color: {DATAFRAME_HEADER_BG}; color: {DATAFRAME_HEADER_TEXT}; }}\n"
        # Keyed containers for result card, status banners, quota card, step chips, and footer.
        ".st-key-triage_result_card {"
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border-left: 5px solid var(--brand-accent); border-radius: 10px;"
        " padding: 0.75rem 1rem; }\n"
        ".st-key-banner_security {"
        f" background-color: {SECURITY_BANNER_BG}; color: {SECURITY_BANNER_TEXT_COLOR};"
        f" border-left: 6px solid {SECURITY_BANNER_BORDER};"
        " border-radius: 8px; padding: 0.6rem 0.9rem; font-weight: 700; margin-bottom: 0.5rem; }\n"
        ".st-key-banner_escalated {"
        f" background-color: {ESCALATED_BANNER_BG}; color: {ESCALATED_BANNER_TEXT_COLOR};"
        f" border-left: 6px solid {ESCALATED_BANNER_BORDER};"
        " border-radius: 8px; padding: 0.6rem 0.9rem; font-weight: 700; margin-bottom: 0.5rem; }\n"
        ".st-key-banner_injection {"
        f" background-color: {SECURITY_BANNER_BG}; color: {SECURITY_BANNER_TEXT_COLOR};"
        f" border-left: 6px solid {SECURITY_BANNER_BORDER};"
        " border-radius: 8px; padding: 0.6rem 0.9rem; font-weight: 700; margin-bottom: 0.5rem; }\n"
        ".st-key-banner_mode, .st-key-banner_mode_dry_run {"
        f" background-color: {MODE_BANNER_BG}; color: {MODE_BANNER_TEXT_COLOR};"
        " border-left: 5px solid var(--brand-primary);"
        " border-radius: 8px; padding: 0.45rem 0.8rem; margin-bottom: 0.65rem; }\n"
        ".st-key-quota_card {"
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border-left: 4px solid var(--brand-accent);"
        " border-radius: 8px; padding: 0.55rem 0.75rem; }\n"
        '.st-key-app_footer, .st-key-app_footer [data-testid="stCaptionContainer"],'
        ' .st-key-app_footer [data-testid="stCaptionContainer"] p {'
        " margin-top: 1.5rem; padding-top: 0.75rem;"
        " border-top: 2px solid var(--brand-accent);"
        " color: var(--brand-text); opacity: 1; }\n"
        '.st-key-app_footer [data-testid="stCaptionContainer"],'
        ' .st-key-app_footer [data-testid="stCaptionContainer"] p {'
        " margin-top: 0; padding-top: 0; border-top: none; }\n"
        # Step trail chip tones (each chip also displays an explicit status word).
        '[class*="st-key-step_chip_ok"] .stMarkdownBadge {'
        f" background-color: {SUCCESS_ALERT_BG} !important; color: {SUCCESS_ALERT_TEXT_COLOR} !important;"
        f" border: 1px solid {SUCCESS_ALERT_BORDER}; }}\n"
        '[class*="st-key-step_chip_warn"] .stMarkdownBadge {'
        f" background-color: {ESCALATED_BANNER_BG} !important; color: {ESCALATED_BANNER_TEXT_COLOR} !important;"
        f" border: 1px solid {ESCALATED_BANNER_BORDER}; }}\n"
        '[class*="st-key-step_chip_alert"] .stMarkdownBadge {'
        f" background-color: {SECURITY_BANNER_BG} !important; color: {SECURITY_BANNER_TEXT_COLOR} !important;"
        f" border: 1px solid {SECURITY_BANNER_BORDER}; }}\n"
        '[class*="st-key-step_chip_muted"] .stMarkdownBadge {'
        f" background-color: {BADGE_NEUTRAL_BG} !important; color: {TAB_INACTIVE_TEXT_COLOR} !important;"
        f" border: 1px solid {UI_BORDER_COLOR}; }}\n"
        # Demo sample cards container styling with organisation accent top border.
        '[class*="st-key-demo_card_"] {'
        " background-color: #FFFFFF; color: var(--brand-text);"
        " border-color: var(--brand-border); border-top: 4px solid var(--brand-accent);"
        " border-radius: 10px; }\n"
        # Fixed per-category badge palette for sample cards.
        + category_badge_css
        # Phone responsive rules (tested down to 360px so long org titles wrap cleanly without clipping).
        + "@media (max-width: 640px) {"
        " .brand-header { flex-direction: column; align-items: flex-start; padding: 0.85rem; gap: 0.6rem; }"
        " .brand-header-logo { width: 44px; height: 44px; }"
        " .brand-header-text { width: 100%; }"
        " .brand-header-title {"
        " font-size: clamp(0.95rem, 4.6vw, 1.18rem); white-space: normal;"
        " overflow-wrap: break-word; word-break: normal; hyphens: none; }"
        " .brand-header-tagline { font-size: 0.88rem; }"
        " .st-key-triage_result_card { padding: 0.6rem 0.7rem; }"
        " }"
    )


def load_logo_svg(
    branding: OrgBranding,
    *,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> str:
    """Load and sanity-check a validated local SVG logo strictly inside assets_dir."""
    logo_rel = Path(branding.logo_path)
    if logo_rel.is_absolute():
        raise ValueError("Logo path must be relative inside the assets folder.")

    resolved_assets = Path(assets_dir).resolve()
    resolved_logo = (resolved_assets.parent / logo_rel).resolve()
    if not resolved_logo.is_relative_to(resolved_assets):
        raise ValueError("Logo path escapes the assets folder.")
    if resolved_logo.suffix.lower() != ".svg":
        raise ValueError("Logo file must have a .svg extension.")
    if not resolved_logo.is_file():
        raise ValueError(f"Logo file not found: {resolved_logo}")

    svg_text = resolved_logo.read_text(encoding="utf-8").strip()
    lowered = svg_text.lower()
    if not lowered.startswith("<svg") or not lowered.endswith("</svg>"):
        raise ValueError("Logo file does not contain a valid standalone SVG element.")
    if _UNSAFE_SVG_PATTERN.search(svg_text):
        raise ValueError("Logo SVG contains disallowed active or external elements.")
    return svg_text


def build_brand_html(
    config: OrgConfig,
    *,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> str:
    """Build the single trusted HTML block (CSS + header with inlined SVG) for an org."""
    css = build_brand_css(config.branding)
    svg = load_logo_svg(config.branding, assets_dir=assets_dir)
    safe_title = html.escape(strip_fictional_suffix(config.display_name), quote=True)
    safe_pill = html.escape(FICTIONAL_DEMO_PILL, quote=True)
    safe_tagline = html.escape(config.branding.tagline, quote=True)
    return (
        f"<style>{css}</style>"
        '<header class="brand-header">'
        f'<div class="brand-header-logo" aria-hidden="true">{svg}</div>'
        '<div class="brand-header-text">'
        f'<span class="brand-header-pill">{safe_pill}</span>'
        f'<h1 class="brand-header-title">{safe_title}</h1>'
        f'<p class="brand-header-tagline">{safe_tagline}</p>'
        "</div>"
        "</header>"
    )


def _build_status_banner(is_security: bool, escalated: bool) -> tuple[str | None, str]:
    """Build an accessible banner with explicit text labels (not colour alone)."""
    if is_security:
        return SECURITY_BANNER_TEXT, "error"
    if escalated:
        return ESCALATED_BANNER_TEXT, "warning"
    return None, "none"


def build_step_trail(
    outcome: TriageOutcome,
    *,
    is_demo: bool = False,
) -> tuple[PipelineStep, ...]:
    """Build plain-text pipeline step chips from the real triage outcome."""
    result = outcome.result
    is_security = result.category == "security"

    if result.injection_detected:
        screened_step = PipelineStep(name="Screened", status="flagged", tone="alert")
    else:
        screened_step = PipelineStep(name="Screened", status="clear", tone="ok")

    if result.injection_detected:
        classified_step = PipelineStep(name="Classified", status="skipped", tone="muted")
    elif is_demo:
        classified_step = PipelineStep(name="Classified", status="replayed (demo)", tone="muted")
    elif result.model_used:
        classified_step = PipelineStep(name="Classified", status="done", tone="ok")
    elif "model_fallback" in result.rule_notes:
        classified_step = PipelineStep(name="Classified", status="fallback", tone="warn")
    else:
        classified_step = PipelineStep(name="Classified", status="skipped", tone="muted")

    if result.rule_notes:
        rules_tone = "alert" if (result.injection_detected or is_security) else "warn"
        rules_step = PipelineStep(
            name="Rules applied",
            status=f"{len(result.rule_notes)} triggered",
            tone=rules_tone,
        )
    else:
        rules_step = PipelineStep(name="Rules applied", status="none triggered", tone="ok")

    if outcome.escalated:
        final_step = PipelineStep(
            name="Escalated",
            status="yes (IT review)",
            tone="alert" if is_security else "warn",
        )
    else:
        final_step = PipelineStep(name="Resolved", status="no escalation", tone="ok")

    return (screened_step, classified_step, rules_step, final_step)


def format_outcome_for_display(
    outcome: TriageOutcome,
    *,
    is_demo: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> FormattedOutcome:
    """Convert a TriageOutcome into plain strings safe for display without echoing ticket text."""
    result = outcome.result
    is_security = result.category == "security"
    if result.injection_detected:
        model_used_label = NO_MODEL_USED_LABEL
    elif is_demo:
        model_used_label = DEMO_MODEL_USED_LABEL
    else:
        model_used_label = result.model_used if result.model_used else NO_MODEL_USED_LABEL
    banner_text, banner_kind = _build_status_banner(is_security, outcome.escalated)
    injection_notice = INJECTION_NOTICE_TEXT if result.injection_detected else None
    priority_label, priority_color, priority_icon = PRIORITY_BADGE_MAP.get(
        result.priority,
        (f"Priority: {result.priority.upper()}", "gray", ":material/flag:"),
    )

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
        priority_label=priority_label,
        priority_color=priority_color,
        priority_icon=priority_icon,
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
        step_trail=build_step_trail(outcome, is_demo=is_demo),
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
