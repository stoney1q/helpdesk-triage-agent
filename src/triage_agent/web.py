"""Streamlit web interface for the helpdesk triage agent.

Start from the repository root with:
    .\\.venv\\Scripts\\python.exe -m streamlit run src/triage_agent/web.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from triage_agent.config import ConfigError, OrgConfig
from triage_agent.llm_client import GeminiClient, ModelClient, ModelUnavailableError
from triage_agent.web_logic import (
    DEMO_MODE_BANNER,
    DEMO_NO_MATCH_MESSAGE,
    EMPTY_INPUT_MESSAGE,
    FOOTER_TEXT,
    HISTORY_LIMIT,
    HISTORY_UNAVAILABLE_MESSAGE,
    INFO_CHIPS,
    LIVE_ACK_LABEL,
    LIVE_ACK_REQUIRED_MESSAGE,
    LIVE_QUOTA_NOTICE,
    LIVE_QUOTA_TEXT,
    MAX_TICKET_LENGTH,
    MODES,
    MODE_DEMO,
    MODE_DRY_RUN,
    MODE_LIVE,
    STRONG_USAGE_WARNING_THRESHOLD,
    TYPE_YOUR_OWN_LABEL,
    DemoCase,
    DryRunSummary,
    FormattedOutcome,
    build_brand_html,
    build_history_rows,
    can_run_live,
    format_outcome_for_display,
    friendly_config_error_message,
    get_demo_cases_for_org,
    get_mode_description,
    get_model_chain,
    get_session_usage,
    history_available_in_mode,
    load_demo_cases,
    load_org_configs,
    run_demo_triage,
    run_dry_run,
    run_live_triage,
    strip_fictional_suffix,
    update_session_counts,
)


def _ensure_session_defaults() -> None:
    """Initialise Streamlit session state keys safely."""
    st.session_state.setdefault("demo_session_dir", None)
    st.session_state.setdefault("live_client", None)
    st.session_state.setdefault("live_quota_confirmed", False)
    st.session_state.setdefault("model_counts", {})
    st.session_state.setdefault("ticket_input", "")
    st.session_state.setdefault("active_org_id", None)
    st.session_state.setdefault("last_demo_result", None)
    st.session_state.setdefault("last_demo_unmatched", False)
    st.session_state.setdefault("last_dry_run_result", None)
    st.session_state.setdefault("last_live_result", None)
    st.session_state.setdefault("last_error_message", None)
    st.session_state.setdefault("last_notice_message", None)


def _get_demo_session_dir() -> Path:
    """Return a per-session temporary directory outside real data/ and outbox/."""
    existing = st.session_state.get("demo_session_dir")
    if existing is None or not Path(existing).is_dir():
        created = tempfile.mkdtemp(prefix="triage_demo_")
        st.session_state["demo_session_dir"] = created
        return Path(created)
    return Path(existing)


def _get_or_create_live_client() -> ModelClient:
    """Lazily create and keep the real GeminiClient for the session so throttle persists."""
    existing = st.session_state.get("live_client")
    if existing is not None:
        return existing  # type: ignore[return-value]
    created = GeminiClient()
    st.session_state["live_client"] = created
    return created


def _render_mode_banner(text: str, *, key_suffix: str = "") -> None:
    """Render a styled mode banner using plain text inside a CSS-keyed container."""
    container_key = f"banner_mode_{key_suffix}" if key_suffix else "banner_mode"
    with st.container(key=container_key):
        st.text(text)


def _render_info_chips() -> None:
    """Render the three constant empty-state safety chips above the triage form."""
    with st.container(horizontal=True, wrap=True, gap="small", key="info_chips"):
        for chip in INFO_CHIPS:
            st.badge(chip, color="gray", icon=":material/shield:")


def _render_sidebar(org_configs: list[OrgConfig]) -> tuple[OrgConfig, str]:
    """Render sidebar controls and return the selected OrgConfig and mode."""
    st.sidebar.header("Settings")

    org_by_id = {cfg.org_id: cfg for cfg in org_configs}
    selected_org_id = st.sidebar.selectbox(
        "Organisation",
        options=[cfg.org_id for cfg in org_configs],
        format_func=lambda org_id: strip_fictional_suffix(org_by_id[org_id].display_name),
    )
    selected_org = org_by_id[selected_org_id]

    if st.session_state["active_org_id"] != selected_org.org_id:
        previous_org = st.session_state["active_org_id"]
        st.session_state["active_org_id"] = selected_org.org_id
        if previous_org is not None:
            st.session_state["ticket_input"] = ""
            st.session_state["last_demo_result"] = None
            st.session_state["last_demo_unmatched"] = False
            st.session_state["last_dry_run_result"] = None
            st.session_state["last_error_message"] = None
            st.session_state["last_notice_message"] = None

    selected_mode = st.sidebar.radio(
        "Mode",
        options=list(MODES),
        index=0,
    )
    st.sidebar.caption(get_mode_description(selected_mode))

    if selected_mode == MODE_LIVE:
        st.sidebar.subheader("Model chain")
        for idx, model_name in enumerate(get_model_chain(selected_org), start=1):
            st.sidebar.text(f"{idx}. {model_name}")

        st.sidebar.subheader("Session requests")
        usage = get_session_usage(
            st.session_state["model_counts"],
            warning_threshold=STRONG_USAGE_WARNING_THRESHOLD,
        )
        with st.sidebar.container(key="quota_card"):
            if usage.has_warning:
                st.warning(
                    f"WARNING: At least one model has reached {STRONG_USAGE_WARNING_THRESHOLD} "
                    f"or more requests in this session ({LIVE_QUOTA_TEXT})."
                )
            st.text(usage.summary_text)

    return selected_org, selected_mode


def _render_outcome_card(formatted: FormattedOutcome) -> None:
    """Render a FormattedOutcome using plain text/code only (never HTML or markdown)."""
    if formatted.status_banner_text is not None:
        banner_key = (
            "banner_security" if formatted.status_banner_kind == "error" else "banner_escalated"
        )
        with st.container(key=banner_key):
            st.text(formatted.status_banner_text)

    if formatted.injection_notice is not None:
        with st.container(key="banner_injection"):
            st.text(formatted.injection_notice)

    if formatted.step_trail:
        with st.container(horizontal=True, wrap=True, gap="small", key="step_trail"):
            for idx, step in enumerate(formatted.step_trail):
                with st.container(key=f"step_chip_{step.tone}_{idx}", width="content"):
                    st.badge(step.label, color="gray")

    with st.container(key="triage_result_card", border=True):
        with st.container(key=f"priority_badge_{formatted.priority}", width="stretch"):
            st.badge(
                formatted.priority_label,
                color=formatted.priority_color,
                icon=formatted.priority_icon,
            )

        with st.container(horizontal=True, wrap=True, gap="small", key="result_meta_chips"):
            with st.container(key=f"cat_badge_{formatted.category}_result", width="content"):
                st.badge(f"Category: {formatted.category_label}", color="gray")
            st.badge(f"Confidence: {formatted.confidence}", color="gray")
            st.badge(f"Model used: {formatted.model_used_label}", color="gray")
            st.badge(f"Escalated: {formatted.escalation_label}", color="gray")

        st.subheader("Summary")
        st.text(formatted.summary)
        st.subheader("First steps")
        if formatted.first_steps:
            for index, step in enumerate(formatted.first_steps, start=1):
                st.text(f"{index}. {step}")
        else:
            st.text("none")

        if formatted.warnings:
            st.subheader("Warnings")
            for warning in formatted.warnings:
                st.text(f"- {warning}")

        if formatted.escalated and formatted.escalation_rel_path is not None:
            with st.expander(
                "Escalation draft preview",
                expanded=False,
                icon=":material/drafts:",
            ):
                st.text(f"Draft file: {formatted.escalation_rel_path}")
                if formatted.draft_text is not None:
                    st.code(formatted.draft_text, language=None)
                else:
                    st.text("Draft file could not be read.")


def _render_dry_run_card(summary: DryRunSummary) -> None:
    """Render dry-run results with plain text only."""
    _render_mode_banner(summary.banner, key_suffix="dry_run")
    with st.container(key="triage_result_card", border=True):
        if summary.injection_detected:
            pattern = summary.injection_reason or "unknown"
            with st.container(key="banner_injection"):
                st.text("INJECTION CHECK: FLAGGED (no model would be called).")
            st.text(f"Matched pattern: {pattern}")
        else:
            st.text("Injection check: clear")

        st.subheader("Matched knowledge base guides")
        if not summary.matched_titles:
            st.text("none")
            return
        for title, category in zip(summary.matched_titles, summary.matched_categories):
            st.text(f"- {title} ({category})")


def _on_demo_card_click(
    selected_org: OrgConfig,
    case: DemoCase,
    demo_cases: list[DemoCase],
) -> None:
    """Populate and run one clicked Demo sample exactly once via button callback."""
    st.session_state["ticket_input"] = case.text
    _handle_submission(
        selected_org,
        MODE_DEMO,
        case.text,
        demo_cases,
        live_acknowledged=False,
    )


def _on_type_your_own_click() -> None:
    """Clear the ticket input and previous Demo result so the user can type freely."""
    st.session_state["ticket_input"] = ""
    st.session_state["last_demo_result"] = None
    st.session_state["last_demo_unmatched"] = False
    st.session_state["last_error_message"] = None
    st.session_state["last_notice_message"] = None


def _render_demo_sample_cards(
    selected_org: OrgConfig,
    demo_cases: list[DemoCase],
) -> None:
    """Render Demo sample cards in a two-column grid plus a 'type your own' action."""
    org_cases = get_demo_cases_for_org(demo_cases, selected_org.org_id)
    st.caption("Pick a sample ticket to run immediately, or type your own below.")
    for row_start in range(0, len(org_cases), 2):
        cols = st.columns(2, gap="small")
        for col, case in zip(cols, org_cases[row_start : row_start + 2]):
            with col:
                with st.container(border=True, key=f"demo_card_{case.id}"):
                    with st.container(key=f"cat_badge_{case.category}_{case.id}", width="content"):
                        st.badge(case.category_label, color="gray")
                    st.button(
                        case.label,
                        key=f"demo_run_{case.id}",
                        width="stretch",
                        on_click=_on_demo_card_click,
                        args=(selected_org, case, demo_cases),
                    )
    st.button(
        TYPE_YOUR_OWN_LABEL,
        key=f"demo_type_own_{selected_org.org_id}",
        icon=":material/edit:",
        on_click=_on_type_your_own_click,
    )


def _handle_submission(
    selected_org: OrgConfig,
    selected_mode: str,
    raw_text: str,
    demo_cases: list[DemoCase],
    live_acknowledged: bool,
) -> None:
    """Process one form submission according to the active mode."""
    st.session_state["last_error_message"] = None
    st.session_state["last_notice_message"] = None

    cleaned = raw_text.strip()
    if not cleaned:
        st.session_state["last_notice_message"] = EMPTY_INPUT_MESSAGE
        return

    if selected_mode == MODE_DEMO:
        st.session_state["last_demo_unmatched"] = False
        session_dir = _get_demo_session_dir()
        outcome = run_demo_triage(
            selected_org.org_id,
            cleaned,
            demo_cases,
            session_dir=session_dir,
        )
        if outcome is None:
            st.session_state["last_demo_result"] = None
            st.session_state["last_demo_unmatched"] = True
        else:
            st.session_state["last_demo_result"] = format_outcome_for_display(
                outcome,
                is_demo=True,
            )
        return

    if selected_mode == MODE_DRY_RUN:
        st.session_state["last_dry_run_result"] = run_dry_run(selected_org, cleaned)
        return

    if not can_run_live(live_acknowledged):
        st.session_state["last_notice_message"] = LIVE_ACK_REQUIRED_MESSAGE
        return

    try:
        client = _get_or_create_live_client()
        outcome = run_live_triage(selected_org.org_id, cleaned, client=client)
    except ConfigError:
        st.session_state["last_error_message"] = friendly_config_error_message(selected_org)
        return
    except ModelUnavailableError as exc:
        if exc.is_config_error:
            st.session_state["last_error_message"] = friendly_config_error_message(selected_org)
            return
        raise
    except ValueError as exc:
        st.session_state["last_error_message"] = f"Invalid ticket: {exc}"
        return

    st.session_state["live_quota_confirmed"] = True
    st.session_state["last_live_result"] = format_outcome_for_display(outcome)
    if outcome.model_attempts:
        st.session_state["model_counts"] = update_session_counts(
            st.session_state["model_counts"],
            outcome.model_attempts,
        )


def _has_active_result(selected_mode: str) -> bool:
    """Return True if the active mode currently has a result or unmatched message shown."""
    if selected_mode == MODE_DEMO:
        return bool(
            st.session_state["last_demo_unmatched"]
            or st.session_state["last_demo_result"] is not None
        )
    if selected_mode == MODE_DRY_RUN:
        return st.session_state["last_dry_run_result"] is not None
    return st.session_state["last_live_result"] is not None


def _render_triage_tab(
    selected_org: OrgConfig,
    selected_mode: str,
    demo_cases: list[DemoCase],
) -> None:
    """Render the Triage tab form and mode-specific results."""
    live_acknowledged = bool(st.session_state["live_quota_confirmed"])

    if selected_mode == MODE_DEMO:
        _render_mode_banner(DEMO_MODE_BANNER)
        _render_demo_sample_cards(selected_org, demo_cases)
    elif selected_mode == MODE_DRY_RUN:
        st.caption(get_mode_description(MODE_DRY_RUN))
    elif not live_acknowledged:
        st.warning(LIVE_QUOTA_NOTICE)
        live_acknowledged = st.checkbox(LIVE_ACK_LABEL, key="live_quota_checkbox")

    if not _has_active_result(selected_mode):
        _render_info_chips()

    with st.form("triage_form"):
        ticket_text = st.text_area(
            "Support ticket",
            max_chars=MAX_TICKET_LENGTH,
            height=130,
            key="ticket_input",
            placeholder="Describe the IT issue here...",
        )
        submitted = st.form_submit_button("Triage", width="stretch")

    if submitted:
        _handle_submission(
            selected_org,
            selected_mode,
            ticket_text,
            demo_cases,
            live_acknowledged,
        )

    if st.session_state["last_notice_message"]:
        st.info(st.session_state["last_notice_message"])
    if st.session_state["last_error_message"]:
        st.error(st.session_state["last_error_message"])

    if selected_mode == MODE_DEMO:
        if st.session_state["last_demo_unmatched"]:
            st.text(DEMO_NO_MATCH_MESSAGE)
        elif st.session_state["last_demo_result"] is not None:
            _render_outcome_card(st.session_state["last_demo_result"])
    elif selected_mode == MODE_DRY_RUN:
        if st.session_state["last_dry_run_result"] is not None:
            _render_dry_run_card(st.session_state["last_dry_run_result"])
    elif st.session_state["last_live_result"] is not None:
        _render_outcome_card(st.session_state["last_live_result"])


def _render_history_tab(selected_org: OrgConfig, selected_mode: str) -> None:
    """Render the History tab (Live mode only)."""
    if not history_available_in_mode(selected_mode):
        st.info(HISTORY_UNAVAILABLE_MESSAGE)
        return

    rows = build_history_rows(
        selected_org.database_path,
        selected_org.org_id,
        limit=HISTORY_LIMIT,
    )
    if not rows:
        st.text(f"No history yet for {selected_org.display_name}.")
        return

    st.text(f"Newest {HISTORY_LIMIT} tickets for {selected_org.display_name}:")
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        alt=f"Recent triaged tickets for {selected_org.display_name}",
    )


def _render_about_tab() -> None:
    """Render the About tab with project summary, safety rules, and quota notes."""
    st.subheader("About this project")
    st.text(
        "The Helpdesk Triage Agent classifies fictional IT support tickets for "
        "Glory School Complex and the Association of Ghana Startups (AGS), "
        "matches relevant local knowledge base guides, applies deterministic safety "
        "rules, logs tickets to SQLite, and writes local escalation drafts."
    )

    st.subheader("Safety rules")
    st.text("- Security tickets always escalate and are forced to urgent priority.")
    st.text("- Low-confidence results always escalate for human IT review.")
    st.text("- Ticket text is treated strictly as untrusted data (pre-screened and delimited).")
    st.text("- Nothing is ever emailed; escalation drafts are plain text files in outbox/.")
    st.text("- API keys are read only from GEMINI_API_KEY and are never shown or logged.")

    st.subheader("Free tier limits")
    st.text(
        f"When using Live mode, Google Gemini's {LIVE_QUOTA_TEXT}. "
        f"The sidebar counts requests per model for this session and displays "
        f"a warning once any model reaches {STRONG_USAGE_WARNING_THRESHOLD}."
    )


def _render_footer() -> None:
    """Render the small static demo disclaimer footer."""
    with st.container(key="app_footer"):
        st.caption(FOOTER_TEXT)


def main() -> None:
    """Entry point for rendering the Streamlit helpdesk triage page."""
    st.set_page_config(page_title="Helpdesk Triage Agent", layout="centered")
    _ensure_session_defaults()

    org_configs = load_org_configs()
    demo_cases = load_demo_cases()
    selected_org, selected_mode = _render_sidebar(org_configs)

    # Single place in the app using unsafe_allow_html: strictly validated org CSS + SVG + header.
    st.markdown(build_brand_html(selected_org), unsafe_allow_html=True)

    tab_triage, tab_history, tab_about = st.tabs(["Triage", "History", "About"])
    with tab_triage:
        _render_triage_tab(selected_org, selected_mode, demo_cases)
    with tab_history:
        _render_history_tab(selected_org, selected_mode)
    with tab_about:
        _render_about_tab()

    _render_footer()


if __name__ == "__main__":
    main()
