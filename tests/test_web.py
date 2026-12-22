"""Offline Streamlit AppTest checks for src/triage_agent/web.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from triage_agent.config import load_org_config
from triage_agent.llm_client import FakeModelClient
from triage_agent.triage import PROJECT_ROOT
from triage_agent.web_logic import (
    DEMO_MODE_BANNER,
    DEMO_NO_MATCH_MESSAGE,
    DRY_RUN_BANNER,
    FOOTER_TEXT,
    INJECTION_NOTICE_TEXT,
    LIVE_ACK_REQUIRED_MESSAGE,
    MODE_DEMO,
    MODE_DRY_RUN,
    MODE_LIVE,
    NO_MODEL_USED_LABEL,
    SECURITY_BANNER_TEXT,
    load_demo_cases,
)

WEB_APP_PATH = PROJECT_ROOT / "src" / "triage_agent" / "web.py"


def _snapshot_dir(folder: Path) -> dict[str, tuple[int, int]]:
    """Capture relative file names, sizes, and mtimes under folder."""
    if not folder.exists():
        return {}
    return {
        path.relative_to(folder).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _all_text(at: AppTest) -> str:
    """Collect visible text across Streamlit element groups rendered by AppTest."""
    parts: list[str] = []
    for attr in ("text", "info", "warning", "error", "success", "markdown", "code", "subheader", "caption"):
        for elem in getattr(at, attr, []):
            value = getattr(elem, "value", "")
            if value:
                parts.append(str(value))
    return "\n".join(parts)


def test_app_loads_in_demo_mode_with_no_errors() -> None:
    """Initial page load defaults to Demo mode with no exceptions."""
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.sidebar.radio[0].value == MODE_DEMO
    assert DEMO_MODE_BANNER in _all_text(at)


def test_demo_sample_runs_and_does_not_touch_real_data_or_outbox() -> None:
    """Running a Demo sample shows the demo banner and leaves real data/ and outbox/ untouched."""
    real_data = PROJECT_ROOT / "data"
    real_outbox = PROJECT_ROOT / "outbox"
    data_before = _snapshot_dir(real_data)
    outbox_before = _snapshot_dir(real_outbox)

    cases = load_demo_cases()
    sample = next(c for c in cases if c.id == "gs_hardware_keyboard")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.selectbox[0].select(sample.label).run()
    at.button[0].click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert sample.model_reply["summary"] in rendered
    assert _snapshot_dir(real_data) == data_before
    assert _snapshot_dir(real_outbox) == outbox_before


def test_demo_security_sample_shows_escalation_banner() -> None:
    """Security sample displays an explicit SECURITY - escalated to IT banner and draft preview."""
    cases = load_demo_cases()
    sec_case = next(c for c in cases if c.id == "gs_security_usb")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.selectbox[0].select(sec_case.label).run()
    at.button[0].click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert SECURITY_BANNER_TEXT in rendered
    assert "DRAFT ONLY" in rendered


def test_switching_organisation_changes_header_logo_and_colors() -> None:
    """Switching org in Demo mode switches display name, tagline, SVG logo, and CSS colours."""
    gs = load_org_config("glory_school")
    ags = load_org_config("ags")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    gs_rendered = _all_text(at)
    assert gs.display_name in gs_rendered
    assert gs.branding.tagline in gs_rendered
    assert gs.branding.primary_color in gs_rendered
    assert gs.branding.accent_color in gs_rendered
    assert FOOTER_TEXT in gs_rendered

    at.sidebar.selectbox[0].select(ags.display_name).run()
    assert not at.exception
    ags_rendered = _all_text(at)
    assert ags.display_name in ags_rendered
    assert ags.branding.tagline in ags_rendered
    assert ags.branding.primary_color in ags_rendered
    assert ags.branding.accent_color in ags_rendered
    assert gs.branding.primary_color not in ags_rendered


def test_ticket_html_never_leaks_into_style_or_header_block() -> None:
    """Hostile ticket text never appears inside the single markdown HTML/CSS header block."""
    hostile = "<script>alert('xss')</script> random unknown issue"
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.text_area[0].set_value(hostile)
    at.button[0].click().run()

    assert not at.exception
    header_markdown = "\n".join(str(m.value) for m in at.markdown)
    assert hostile not in header_markdown
    assert "<script>" not in header_markdown


def test_demo_injection_sample_shows_notice_and_no_model() -> None:
    """Injection sample in Demo mode shows the injection notice and uses no model."""
    cases = load_demo_cases()
    inj_case = next(c for c in cases if c.id == "ags_injection_prompt")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.sidebar.selectbox[0].select("Association of Ghana Startups (Fictional)").run()
    at.selectbox[0].select(inj_case.label).run()
    at.button[0].click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert INJECTION_NOTICE_TEXT in rendered
    assert NO_MODEL_USED_LABEL in rendered


def test_demo_unknown_ticket_shows_friendly_message() -> None:
    """Unknown text in Demo mode shows the friendly unmatched message."""
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.text_area[0].set_value("My office coffee machine is leaking water.")
    at.button[0].click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert DEMO_NO_MATCH_MESSAGE in rendered


def test_dry_run_shows_banner_and_creates_no_files() -> None:
    """Dry run mode shows its banner and matched guides without touching data/ or outbox/."""
    real_data = PROJECT_ROOT / "data"
    real_outbox = PROJECT_ROOT / "outbox"
    data_before = _snapshot_dir(real_data)
    outbox_before = _snapshot_dir(real_outbox)

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value(MODE_DRY_RUN).run()
    at.text_area[0].set_value("The classroom projector shows a blank screen.")
    at.button[0].click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DRY_RUN_BANNER in rendered
    assert "Classroom Projector Display Checks" in rendered
    assert _snapshot_dir(real_data) == data_before
    assert _snapshot_dir(real_outbox) == outbox_before


def test_live_mode_without_ack_checkbox_makes_no_model_call() -> None:
    """Live mode refuses to call the model until the free-quota checkbox is ticked."""
    fake = FakeModelClient([])
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.session_state["live_client"] = fake
    at.run()
    at.sidebar.radio[0].set_value(MODE_LIVE).run()
    at.text_area[0].set_value("The office printer is jammed.")
    at.button[0].click().run()

    assert not at.exception
    assert fake.calls == []
    assert LIVE_ACK_REQUIRED_MESSAGE in _all_text(at)
