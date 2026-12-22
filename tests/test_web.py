"""Offline Streamlit AppTest checks for src/triage_agent/web.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from triage_agent.config import load_org_config
from triage_agent.llm_client import FakeModelClient
from triage_agent.triage import PROJECT_ROOT, triage_ticket as real_triage_ticket
from triage_agent.web_logic import (
    DEMO_MODE_BANNER,
    DEMO_MODEL_USED_LABEL,
    DEMO_NO_MATCH_MESSAGE,
    DRY_RUN_BANNER,
    FICTIONAL_DEMO_PILL,
    FOOTER_TEXT,
    INFO_CHIPS,
    INJECTION_NOTICE_TEXT,
    LIVE_ACK_REQUIRED_MESSAGE,
    MODE_DEMO,
    MODE_DRY_RUN,
    MODE_LIVE,
    NO_MODEL_USED_LABEL,
    SECURITY_BANNER_TEXT,
    TYPE_YOUR_OWN_LABEL,
    get_demo_cases_for_org,
    load_demo_cases,
    strip_fictional_suffix,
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
    for attr in (
        "text",
        "info",
        "warning",
        "error",
        "success",
        "markdown",
        "code",
        "subheader",
        "caption",
    ):
        for elem in getattr(at, attr, []):
            value = getattr(elem, "value", "")
            if value:
                parts.append(str(value))
    return "\n".join(parts)


def _find_button(at: AppTest, label: str):
    """Return the first button whose visible label matches."""
    return next(btn for btn in at.button if btn.label == label)


def test_app_loads_in_demo_mode_with_info_chips_and_sample_cards() -> None:
    """Initial Demo load shows mode banner, empty-state info chips, and 4 org sample cards."""
    cases = get_demo_cases_for_org(load_demo_cases(), "glory_school")
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()

    assert not at.exception
    assert at.sidebar.radio[0].value == MODE_DEMO
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert FICTIONAL_DEMO_PILL in rendered
    for chip in INFO_CHIPS:
        assert chip in rendered
    button_labels = [btn.label for btn in at.button]
    for case in cases:
        assert case.label in button_labels
    assert TYPE_YOUR_OWN_LABEL in button_labels
    # Dropdown was replaced by sample cards (only the sidebar Organisation selectbox remains).
    assert [s.label for s in at.selectbox] == ["Organisation"]
    assert at.sidebar.selectbox[0].options == [
        "Glory School Complex",
        "Association of Ghana Startups",
    ]
    assert at.sidebar.selectbox[0].value == "glory_school"


def test_demo_sample_card_runs_once_and_does_not_touch_real_data_or_outbox() -> None:
    """Clicking a Demo sample card runs it exactly once and leaves data/ and outbox/ untouched."""
    real_data = PROJECT_ROOT / "data"
    real_outbox = PROJECT_ROOT / "outbox"
    data_before = _snapshot_dir(real_data)
    outbox_before = _snapshot_dir(real_outbox)

    cases = load_demo_cases()
    sample = next(c for c in cases if c.id == "gs_hardware_keyboard")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    with patch("triage_agent.web_logic.triage_ticket", wraps=real_triage_ticket) as spy:
        _find_button(at, sample.label).click().run()
        assert spy.call_count == 1
        # A subsequent rerun must not re-submit the sample card.
        at.run()
        assert spy.call_count == 1

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert sample.model_reply["summary"] in rendered
    assert f"Model used: {DEMO_MODEL_USED_LABEL}" in rendered
    assert "gemini-3.8-flash" not in rendered
    assert "Screened: clear" in rendered
    assert "Classified: replayed (demo)" in rendered
    assert "Rules applied: none triggered" in rendered
    assert "Resolved: no escalation" in rendered
    # Duplicate plain-text Priority line removed (only the badge remains).
    assert "\nPriority: low\n" not in f"\n{rendered}\n"
    assert _snapshot_dir(real_data) == data_before
    assert _snapshot_dir(real_outbox) == outbox_before


def test_demo_type_your_own_clears_sample_result() -> None:
    """Clicking 'Type your own ticket' clears the input and previous Demo result."""
    cases = load_demo_cases()
    sample = next(c for c in cases if c.id == "gs_hardware_keyboard")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    _find_button(at, sample.label).click().run()
    assert sample.model_reply["summary"] in _all_text(at)

    _find_button(at, TYPE_YOUR_OWN_LABEL).click().run()
    assert not at.exception
    assert at.text_area[0].value == ""
    assert sample.model_reply["summary"] not in _all_text(at)


def test_demo_security_sample_shows_escalation_banner_and_step_trail() -> None:
    """Security sample displays SECURITY banner, step trail, and draft preview."""
    cases = load_demo_cases()
    sec_case = next(c for c in cases if c.id == "gs_security_usb")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    _find_button(at, sec_case.label).click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert SECURITY_BANNER_TEXT in rendered
    assert "DRAFT ONLY" in rendered
    assert "Escalated: yes (IT review)" in rendered


def test_switching_organisation_changes_header_logo_and_colors() -> None:
    """Switching org in Demo mode switches clean title, pill, tagline, SVG logo, and CSS colours."""
    gs = load_org_config("glory_school")
    ags = load_org_config("ags")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    gs_rendered = _all_text(at)
    assert strip_fictional_suffix(gs.display_name) in gs_rendered
    assert FICTIONAL_DEMO_PILL in gs_rendered
    assert gs.branding.tagline in gs_rendered
    assert gs.branding.primary_color in gs_rendered
    assert gs.branding.accent_color in gs_rendered
    assert FOOTER_TEXT in gs_rendered

    at.sidebar.selectbox[0].select(ags.org_id).run()
    assert not at.exception
    ags_rendered = _all_text(at)
    assert strip_fictional_suffix(ags.display_name) in ags_rendered
    assert FICTIONAL_DEMO_PILL in ags_rendered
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
    _find_button(at, "Triage").click().run()

    assert not at.exception
    header_markdown = "\n".join(str(m.value) for m in at.markdown)
    assert hostile not in header_markdown
    assert "<script>" not in header_markdown


def test_demo_injection_sample_shows_notice_skipped_model_and_no_model() -> None:
    """Injection sample in Demo mode shows notice, model step skipped, and no model used."""
    cases = load_demo_cases()
    inj_case = next(c for c in cases if c.id == "ags_injection_prompt")

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.sidebar.selectbox[0].select("ags").run()
    _find_button(at, inj_case.label).click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert INJECTION_NOTICE_TEXT in rendered
    assert NO_MODEL_USED_LABEL in rendered
    assert "Screened: flagged" in rendered
    assert "Classified: skipped" in rendered


def test_demo_unknown_ticket_shows_friendly_message() -> None:
    """Unknown text in Demo mode shows the friendly unmatched message."""
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.text_area[0].set_value("My office coffee machine is leaking water.")
    _find_button(at, "Triage").click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DEMO_MODE_BANNER in rendered
    assert DEMO_NO_MATCH_MESSAGE in rendered


def test_dry_run_has_no_sample_cards_shows_banner_and_creates_no_files() -> None:
    """Dry run mode has no sample cards, shows banner and guides, and touches no files."""
    real_data = PROJECT_ROOT / "data"
    real_outbox = PROJECT_ROOT / "outbox"
    data_before = _snapshot_dir(real_data)
    outbox_before = _snapshot_dir(real_outbox)
    gs_labels = {case.label for case in get_demo_cases_for_org(load_demo_cases(), "glory_school")}

    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value(MODE_DRY_RUN).run()
    assert not any(btn.label in gs_labels for btn in at.button)

    at.text_area[0].set_value("The classroom projector shows a blank screen.")
    _find_button(at, "Triage").click().run()

    assert not at.exception
    rendered = _all_text(at)
    assert DRY_RUN_BANNER in rendered
    assert "Classroom Projector Display Checks" in rendered
    assert _snapshot_dir(real_data) == data_before
    assert _snapshot_dir(real_outbox) == outbox_before


def test_live_mode_has_no_sample_cards_and_requires_ack_checkbox() -> None:
    """Live mode has no sample cards and refuses to call the model without acknowledgement."""
    gs_labels = {case.label for case in get_demo_cases_for_org(load_demo_cases(), "glory_school")}
    fake = FakeModelClient([])
    at = AppTest.from_file(str(WEB_APP_PATH), default_timeout=15)
    at.session_state["live_client"] = fake
    at.run()
    at.sidebar.radio[0].set_value(MODE_LIVE).run()
    assert not any(btn.label in gs_labels for btn in at.button)

    at.text_area[0].set_value("The office printer is jammed.")
    _find_button(at, "Triage").click().run()

    assert not at.exception
    assert fake.calls == []
    assert LIVE_ACK_REQUIRED_MESSAGE in _all_text(at)
