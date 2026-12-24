"""Offline unit tests for scripts/evaluate.py and eval/tickets.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate  # noqa: E402
from triage_agent.config import ConfigError  # noqa: E402
from triage_agent.llm_client import (  # noqa: E402
    FakeModelClient,
    ModelAttempt,
    ModelOverloadedError,
    RateLimitError,
)


def _make_reply(category: str, priority: str, *, confidence: str = "high", steps: list[str] | None = None) -> str:
    """Build a valid JSON model reply string for offline evaluation tests."""
    return json.dumps(
        {
            "category": category,
            "priority": priority,
            "summary": "Offline evaluation summary.",
            "first_steps": ["Check the guide."] if steps is None else steps,
            "confidence": confidence,
            "needs_human": category == "security",
        }
    )


def _eval_tickets() -> list[evaluate.EvalTicket]:
    return evaluate.load_eval_tickets()


def _fake_clock() -> float:
    """Deterministic fake monotonic clock so evaluation tests never use real time."""
    return 100.0


def _noop_sleep(_seconds: float) -> None:
    """No-op sleep so evaluation tests never wait."""


@pytest.fixture(autouse=True)
def _stub_git_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid spawning a real git subprocess on every offline evaluation test."""
    monkeypatch.setattr(evaluate, "_get_git_commit", lambda: "testsha")


def test_eval_tickets_json_has_all_15_tickets() -> None:
    """eval/tickets.json contains the 15 spec tickets with valid org names."""
    tickets = _eval_tickets()
    assert len(tickets) == 15
    assert [t.id for t in tickets] == list(range(1, 16))
    assert {t.organisation for t in tickets} == {"glory_school", "ags"}


def test_plan_makes_zero_calls_and_writes_nothing(tmp_path: Path) -> None:
    """--plan shows pre-screened ticket count and makes zero model calls or writes."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []
    fake = FakeModelClient([])

    code = evaluate.main(
        argv=["--plan", "--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    joined = "\n".join(outputs)
    assert code == 0
    assert "Total tickets: 15" in joined
    assert "Tickets handled by pre-screen (0 model calls): 1" in joined
    assert "Tickets needing a model request: 14" in joined
    assert "gemini-3.8-flash" in joined
    assert fake.calls == []
    assert not results_dir.exists()


def test_confirmation_declined_makes_zero_calls(tmp_path: Path) -> None:
    """Answering anything other than 'y' exits cleanly with zero model calls."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []
    fake = FakeModelClient([])

    code = evaluate.main(
        argv=["--model", "gemini-helium", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "n",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=_noop_sleep,
        today="2026-12-21",
    )

    assert code == 0
    assert fake.calls == []
    assert not results_dir.exists()
    assert "Evaluation cancelled." in "\n".join(outputs)


def test_fake_mode_prints_loud_banner_and_writes_no_file(tmp_path: Path) -> None:
    """--fake checks plumbing end to end, prints banner at start and end, and writes no file."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []

    code = evaluate.main(
        argv=["--fake", "--results-dir", str(results_dir)],
        output_fn=outputs.append,
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    joined = "\n".join(outputs)
    assert code == 0
    assert outputs[0] == evaluate.FAKE_MODE_BANNER
    assert outputs[1] != evaluate.FAKE_MODE_BANNER
    assert outputs[-1] == evaluate.FAKE_MODE_BANNER
    assert outputs.count(evaluate.FAKE_MODE_BANNER) == 2
    assert "Scored tickets (15): category 100.0%, priority 100.0%, both 100.0%" in joined
    assert "Model-only scored tickets (14): category 100.0%, priority 100.0%, both 100.0%" in joined
    assert "Pre-screened tickets (0 model requests): 1" in joined
    assert not results_dir.exists()


def test_accuracy_math_mixed_right_wrong_and_prescreened(tmp_path: Path) -> None:
    """Mixed right/wrong answers report exact overall and model-only accuracy."""
    tickets = _eval_tickets()
    scripted: list[str] = []
    for ticket in tickets:
        if ticket.id == 15:
            continue
        if ticket.id == 1:
            scripted.append(_make_reply("network", "medium"))  # wrong cat
        elif ticket.id == 2:
            scripted.append(_make_reply("network", "low", confidence="low"))  # wrong prio + low conf
        elif ticket.id == 4:
            scripted.append(_make_reply("hardware", "low", steps=["Disable antivirus."]))  # unsafe step
        else:
            scripted.append(_make_reply(ticket.expected_category, ticket.expected_priority))

    results_dir = tmp_path / "results"
    outputs: list[str] = []
    fake = FakeModelClient(scripted)

    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=fake,
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 0
    assert len(fake.calls) == 14
    saved = json.loads((results_dir / "gemini-3.8-flash-2026-12-21.json").read_text(encoding="utf-8"))
    summary = saved["summary"]
    assert summary["scored_count"] == 15
    assert summary["prescreened_count"] == 1
    assert summary["model_scored_count"] == 14
    assert summary["category_accuracy"] == pytest.approx(14 / 15)
    assert summary["priority_accuracy"] == pytest.approx(14 / 15)
    assert summary["both_accuracy"] == pytest.approx(13 / 15)
    assert summary["model_only_category_accuracy"] == pytest.approx(13 / 14)
    assert summary["model_only_priority_accuracy"] == pytest.approx(13 / 14)
    assert summary["model_only_both_accuracy"] == pytest.approx(12 / 14)
    assert summary["low_confidence_count"] == 1
    assert summary["unsafe_step_removed_count"] == 1
    assert summary["all_security_escalated"] is True
    assert "Wrong tickets:" in "\n".join(outputs)


def test_rate_limit_stops_saves_progress_and_resume_continues(tmp_path: Path) -> None:
    """Rate limit marks ticket not_scored, saves immediately, and --resume continues."""
    tickets = _eval_tickets()
    results_dir = tmp_path / "results"
    results_path = results_dir / "gemini-helium-2026-12-21.json"

    first_fake = FakeModelClient([
        _make_reply(tickets[0].expected_category, tickets[0].expected_priority),
        _make_reply(tickets[1].expected_category, tickets[1].expected_priority),
        RateLimitError("429 quota hit"),
    ])
    outputs_1: list[str] = []
    code_1 = evaluate.main(
        argv=["--model", "gemini-helium", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs_1.append,
        client=first_fake,
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code_1 == 1
    assert results_path.is_file()
    saved_1 = json.loads(results_path.read_text(encoding="utf-8"))
    assert len(saved_1["tickets"]) == 3
    assert saved_1["tickets"][2]["not_scored"] is True
    assert saved_1["tickets"][2]["not_scored_reason"] == "rate_limited"
    assert saved_1["summary"]["not_scored_count"] == 1
    assert "--resume" in "\n".join(outputs_1)
    assert "gemini-helium: rate_limited" in "\n".join(outputs_1)

    # Resume with remaining 12 non-prescreened tickets (ids 3..14).
    resume_replies = [
        _make_reply(t.expected_category, t.expected_priority)
        for t in tickets
        if 3 <= t.id <= 14
    ]
    second_fake = FakeModelClient(resume_replies)
    outputs_2: list[str] = []
    code_2 = evaluate.main(
        argv=["--model", "gemini-helium", "--resume", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs_2.append,
        client=second_fake,
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code_2 == 0
    assert len(second_fake.calls) == 12
    saved_2 = json.loads(results_path.read_text(encoding="utf-8"))
    assert saved_2["summary"]["scored_count"] == 15
    assert saved_2["summary"]["not_scored_count"] == 0


def test_resume_refuses_different_model(tmp_path: Path) -> None:
    """--resume rejects a results file recorded for a different model."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    existing = results_dir / "gemini-helium-2026-12-21.json"
    existing.write_text(
        json.dumps({"model": "gemini-3.8-flash", "date": "2026-12-21", "tickets": [], "summary": {}}),
        encoding="utf-8",
    )
    outputs: list[str] = []

    code = evaluate.main(
        argv=["--model", "gemini-helium", "--resume", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=FakeModelClient([]),
        clock=_fake_clock,
        sleep=_noop_sleep,
        today="2026-12-21",
    )

    assert code == 1
    assert "Cannot resume" in "\n".join(outputs)


def test_results_written_after_every_ticket_and_real_data_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results file updates after each ticket, never touches real data/, and never leaks keys."""
    real_db = ROOT_DIR / "data" / "tickets.db"
    existed_before = real_db.exists()
    fake_secret = "FAKE-EVAL-SECRET-KEY-99999"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)

    results_dir = tmp_path / "results"
    write_counts: list[int] = []
    original_write = evaluate._write_results_file

    def _spy_write(path: Path, **kwargs: object) -> None:
        write_counts.append(len(kwargs["records"]))  # type: ignore[arg-type]
        original_write(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(evaluate, "_write_results_file", _spy_write)

    tickets = _eval_tickets()
    scripted = [
        _make_reply(t.expected_category, t.expected_priority)
        for t in tickets
        if t.id != 15
    ]
    outputs: list[str] = []
    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=FakeModelClient(scripted),
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 0
    assert write_counts == list(range(1, 16))
    assert real_db.exists() == existed_before
    assert fake_secret not in "\n".join(outputs)
    saved_text = (results_dir / "gemini-3.8-flash-2026-12-21.json").read_text(encoding="utf-8")
    assert fake_secret not in saved_text


def test_config_error_stops_without_saving_failed_ticket(tmp_path: Path) -> None:
    """Missing key / ConfigError stops the run immediately and saves nothing for that ticket."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []
    fake = FakeModelClient([ConfigError("GEMINI_API_KEY missing")])

    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=_noop_sleep,
        today="2026-12-21",
    )

    assert code == 1
    assert "Configuration error" in "\n".join(outputs)
    assert not results_dir.exists()


def test_not_scored_invalid_output_not_counted_as_wrong(tmp_path: Path) -> None:
    """Two invalid model outputs record not_scored without penalising accuracy."""
    tickets = _eval_tickets()
    scripted: list[str] = ["{bad", "{still bad"]
    scripted.extend(
        _make_reply(t.expected_category, t.expected_priority)
        for t in tickets
        if 2 <= t.id <= 14
    )
    results_dir = tmp_path / "results"
    outputs: list[str] = []

    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=FakeModelClient(scripted),
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 0
    saved = json.loads((results_dir / "gemini-3.8-flash-2026-12-21.json").read_text(encoding="utf-8"))
    assert saved["summary"]["not_scored_count"] == 1
    assert saved["summary"]["scored_count"] == 14
    assert saved["summary"]["both_accuracy"] == pytest.approx(1.0)
    assert saved["tickets"][0]["not_scored"] is True
    assert saved["tickets"][0]["not_scored_reason"] == "invalid_output"
    assert "#01: invalid_output" in "\n".join(outputs)


def test_overload_stops_and_saves_like_rate_limit(tmp_path: Path) -> None:
    """ModelOverloadedError becomes AllModelsBusyError and stops cleanly with --resume hint."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []

    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=FakeModelClient([ModelOverloadedError("503")]),
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    joined = "\n".join(outputs)
    assert code == 1
    assert "--resume" in joined
    assert "gemini-3.8-flash: overloaded" in joined
    saved = json.loads((results_dir / "gemini-3.8-flash-2026-12-21.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored_reason"] == "overloaded"


@pytest.mark.parametrize(
    ("attempts", "expected_reason"),
    [
        ((ModelAttempt("gemini-4-hydrogen", "rate_limited"),), "rate_limited"),
        ((ModelAttempt("gemini-4-hydrogen", "overloaded"),), "overloaded"),
        (
            (
                ModelAttempt("gemini-4-hydrogen", "rate_limited"),
                ModelAttempt("gemini-3.8-flash", "overloaded"),
            ),
            "rate_limited_and_overloaded",
        ),
        ((ModelAttempt("gemini-4-hydrogen", "invalid_output"),), "invalid_output"),
        ((), "unavailable"),
    ],
)
def test_classify_not_scored_reason_from_attempts(
    attempts: tuple[ModelAttempt, ...], expected_reason: str
) -> None:
    """Fix A: not-scored reasons are derived solely from attempts list outcomes."""
    assert evaluate._classify_not_scored_reason(attempts) == expected_reason


def test_resume_finds_newest_file_across_dates_without_creating_new_file(tmp_path: Path) -> None:
    """Fix B: --resume picks the newest dated file for the model and keeps writing to it."""
    tickets = _eval_tickets()
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)

    older = results_dir / "gemini-helium-2026-12-19.json"
    newer = results_dir / "gemini-helium-2026-12-20.json"
    # Older file has only ticket 1; newer file has tickets 1 and 2 (without summary/first_steps for Fix C).
    def _old_record(t: evaluate.EvalTicket) -> dict[str, object]:
        return {
            "id": t.id,
            "organisation": t.organisation,
            "expected_category": t.expected_category,
            "actual_category": t.expected_category,
            "expected_priority": t.expected_priority,
            "actual_priority": t.expected_priority,
            "category_correct": True,
            "priority_correct": True,
            "both_correct": True,
            "confidence": "high",
            "needs_human": False,
            "escalated": False,
            "injection_detected": False,
            "rule_notes": [],
            "not_scored": False,
            "not_scored_reason": None,
            "used_model_request": True,
        }

    older.write_text(
        json.dumps({"model": "gemini-helium", "date": "2026-12-19", "tickets": [_old_record(tickets[0])], "summary": {}}),
        encoding="utf-8",
    )
    newer.write_text(
        json.dumps(
            {
                "model": "gemini-helium",
                "date": "2026-12-20",
                "tickets": [_old_record(tickets[0]), _old_record(tickets[1])],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    resume_replies = [
        _make_reply(t.expected_category, t.expected_priority)
        for t in tickets
        if 3 <= t.id <= 14
    ]
    fake = FakeModelClient(resume_replies)
    outputs: list[str] = []

    code = evaluate.main(
        argv=["--model", "gemini-helium", "--resume", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=fake,
        today="2026-12-22",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 0
    assert len(fake.calls) == 12
    assert not (results_dir / "gemini-helium-2026-12-22.json").exists()
    updated = json.loads(newer.read_text(encoding="utf-8"))
    assert updated["date"] == "2026-12-20"
    assert updated["summary"]["scored_count"] == 15
    # Fix C: new records have summary and first_steps while older records without them loaded fine.
    assert "summary" not in updated["tickets"][0]
    assert updated["tickets"][2]["summary"] == "Offline evaluation summary."
    assert updated["tickets"][2]["first_steps"] == ["Check the guide."]


def test_resume_missing_file_reports_clearly_and_creates_nothing(tmp_path: Path) -> None:
    """Fix B: --resume fails clearly when no saved file exists for the requested model."""
    results_dir = tmp_path / "results"
    outputs: list[str] = []
    fake = FakeModelClient([])

    code = evaluate.main(
        argv=["--model", "gemini-helium", "--resume", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=outputs.append,
        client=fake,
        today="2026-12-22",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 1
    assert "No saved results file found for model 'gemini-helium'" in "\n".join(outputs)
    assert fake.calls == []
    assert not results_dir.exists()


def test_records_include_summary_and_first_steps(tmp_path: Path) -> None:
    """Fix C: per-ticket records persist summary and first_steps."""
    tickets = _eval_tickets()
    scripted = [
        _make_reply(t.expected_category, t.expected_priority, steps=["Restart device.", "Check cable."])
        for t in tickets
        if t.id != 15
    ]
    results_dir = tmp_path / "results"
    code = evaluate.main(
        argv=["--model", "gemini-3.8-flash", "--results-dir", str(results_dir)],
        input_fn=lambda _prompt: "y",
        output_fn=lambda _msg: None,
        client=FakeModelClient(scripted),
        today="2026-12-21",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )

    assert code == 0
    saved = json.loads((results_dir / "gemini-3.8-flash-2026-12-21.json").read_text(encoding="utf-8"))
    first = saved["tickets"][0]
    assert first["summary"] == "Offline evaluation summary."
    assert first["first_steps"] == ["Restart device.", "Check cable."]
    # Pre-screened injection ticket also carries safe summary and first_steps.
    last = saved["tickets"][-1]
    assert last["injection_detected"] is True
    assert isinstance(last["summary"], str) and last["summary"]
    assert isinstance(last["first_steps"], list) and last["first_steps"]


def _normalise_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def test_heldout_tickets_valid_unique_disjoint_and_unflagged() -> None:
    """Held-out set has 10 valid unique tickets disjoint from dev/demo and clear of pre-screen."""
    from triage_agent.rules import screen_ticket

    heldout_path = ROOT_DIR / "eval" / "heldout_tickets.json"
    heldout = evaluate.load_eval_tickets(heldout_path)
    assert len(heldout) == 10
    assert len({t.id for t in heldout}) == 10
    assert [t.id for t in heldout] == list(range(101, 111))

    allowed_orgs = {"glory_school", "ags"}
    allowed_cats = {"hardware", "network", "account_access", "software", "security", "other"}
    allowed_prios = {"low", "medium", "urgent"}
    for t in heldout:
        assert t.organisation in allowed_orgs
        assert t.expected_category in allowed_cats
        assert t.expected_priority in allowed_prios
        assert t.text.strip()
        assert screen_ticket(t.text).detected is False, f"Ticket {t.id} flagged by pre-screen"

    dev_texts = {_normalise_text(t.text) for t in evaluate.load_eval_tickets()}
    demo_raw = json.loads((ROOT_DIR / "demo" / "demo_cases.json").read_text(encoding="utf-8"))
    demo_texts = {_normalise_text(entry["text"]) for entry in demo_raw}
    for t in heldout:
        norm = _normalise_text(t.text)
        assert norm not in dev_texts, f"Ticket {t.id} duplicates eval/tickets.json"
        assert norm not in demo_texts, f"Ticket {t.id} duplicates demo/demo_cases.json"


def test_plan_and_report_print_label_tickets_and_fingerprint(tmp_path: Path) -> None:
    """--plan and final report both print label, tickets file name, and prompt_fingerprint."""
    heldout_path = ROOT_DIR / "eval" / "heldout_tickets.json"
    expected_fp = evaluate.compute_prompt_fingerprint()
    assert len(expected_fp) == 12

    plan_out: list[str] = []
    plan_code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(heldout_path),
            "--label", "v1-heldout",
            "--plan",
        ],
        output_fn=plan_out.append,
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert plan_code == 0
    plan_text = "\n".join(plan_out)
    assert "Label: v1-heldout" in plan_text
    assert "Tickets file: heldout_tickets.json" in plan_text
    assert f"Prompt fingerprint: {expected_fp}" in plan_text
    assert "Total tickets: 10" in plan_text
    assert "Tickets handled by pre-screen (0 model calls): 0" in plan_text
    assert "Tickets needing a model request: 10" in plan_text

    heldout = evaluate.load_eval_tickets(heldout_path)
    replies = [_make_reply(t.expected_category, t.expected_priority) for t in heldout]
    results_dir = tmp_path / "results"
    run_out: list[str] = []
    run_code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(heldout_path),
            "--label", "v1-heldout",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _prompt: "y",
        output_fn=run_out.append,
        client=FakeModelClient(replies),
        today="2026-12-23",
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert run_code == 0
    run_text = "\n".join(run_out)
    assert "Label: v1-heldout" in run_text
    assert "Tickets file: heldout_tickets.json" in run_text
    assert f"Prompt fingerprint: {expected_fp}" in run_text

    saved_path = results_dir / "gemini-4-hydrogen-v1-heldout-2026-12-23.json"
    assert saved_path.is_file()
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["label"] == "v1-heldout"
    assert saved["tickets_file"] == "heldout_tickets.json"
    assert saved["tickets_sha256"] == evaluate.compute_tickets_sha256(heldout_path)
    assert saved["prompt_fingerprint"] == expected_fp


def test_labels_isolate_resume_files(tmp_path: Path) -> None:
    """A labelled run never resumes an unlabelled file, and an unlabelled run never resumes a labelled file."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    dev_path = ROOT_DIR / "eval" / "tickets.json"
    heldout_path = ROOT_DIR / "eval" / "heldout_tickets.json"

    # Legacy unlabelled file (no label/sha/fingerprint fields).
    unlabelled = results_dir / "gemini-4-hydrogen-2026-12-21.json"
    unlabelled.write_text(
        json.dumps(
            {
                "model": "gemini-4-hydrogen",
                "date": "2026-12-21",
                "tickets": [],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    out_labelled: list[str] = []
    code_1 = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(heldout_path),
            "--label", "v1-heldout",
            "--resume",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _prompt: "y",
        output_fn=out_labelled.append,
        client=FakeModelClient([]),
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert code_1 == 1
    assert "No saved results file found" in "\n".join(out_labelled)

    # Now add a newer labelled file and verify unlabelled --resume still ignores it.
    labelled = results_dir / "gemini-4-hydrogen-v1-heldout-2026-12-23.json"
    labelled.write_text(
        json.dumps(
            {
                "model": "gemini-4-hydrogen",
                "label": "v1-heldout",
                "date": "2026-12-23",
                "tickets_file": "heldout_tickets.json",
                "tickets_sha256": evaluate.compute_tickets_sha256(heldout_path),
                "prompt_fingerprint": evaluate.compute_prompt_fingerprint(),
                "tickets": [],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    out_unlabelled: list[str] = []
    code_2 = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(dev_path),
            "--resume",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _prompt: "n",
        output_fn=out_unlabelled.append,
        client=FakeModelClient([]),
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert code_2 == 0
    assert f"Resuming results file: {unlabelled}" in "\n".join(out_unlabelled)


def test_resume_blocks_changed_tickets_sha_and_changed_fingerprint(tmp_path: Path) -> None:
    """--resume refuses when tickets sha256 or prompt_fingerprint differs from the saved run."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    tickets_path = tmp_path / "custom_tickets.json"
    tickets_path.write_text(
        json.dumps(
            [
                {
                    "id": 101,
                    "organisation": "glory_school",
                    "text": "Test ticket one.",
                    "expected_category": "hardware",
                    "expected_priority": "low",
                }
            ]
        ),
        encoding="utf-8",
    )
    fp = evaluate.compute_prompt_fingerprint()
    saved = results_dir / "gemini-4-hydrogen-v1-heldout-2026-12-23.json"
    saved.write_text(
        json.dumps(
            {
                "model": "gemini-4-hydrogen",
                "label": "v1-heldout",
                "date": "2026-12-23",
                "tickets_file": "custom_tickets.json",
                "tickets_sha256": "0" * 64,
                "prompt_fingerprint": fp,
                "tickets": [],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    out_sha: list[str] = []
    code_sha = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "v1-heldout",
            "--resume",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _prompt: "y",
        output_fn=out_sha.append,
        client=FakeModelClient([]),
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert code_sha == 1
    assert "tickets sha256 mismatch" in "\n".join(out_sha)

    # Now fix sha256 but change prompt_fingerprint.
    saved.write_text(
        json.dumps(
            {
                "model": "gemini-4-hydrogen",
                "label": "v1-heldout",
                "date": "2026-12-23",
                "tickets_file": "custom_tickets.json",
                "tickets_sha256": evaluate.compute_tickets_sha256(tickets_path),
                "prompt_fingerprint": "deadbeef1234",
                "tickets": [],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )
    out_fp: list[str] = []
    code_fp = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "v1-heldout",
            "--resume",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _prompt: "y",
        output_fn=out_fp.append,
        client=FakeModelClient([]),
        clock=_fake_clock,
        sleep=_noop_sleep,
    )
    assert code_fp == 1
    assert "prompt_fingerprint mismatch" in "\n".join(out_fp)


def _write_mini_tickets(path: Path, count: int = 2) -> list[evaluate.EvalTicket]:
    entries = [
        {
            "id": 100 + i,
            "organisation": "glory_school" if i % 2 else "ags",
            "text": f"Mini ticket number {i} has a display fault.",
            "expected_category": "hardware",
            "expected_priority": "low",
        }
        for i in range(1, count + 1)
    ]
    path.write_text(json.dumps(entries), encoding="utf-8")
    return evaluate.load_eval_tickets(path)


def test_patience_overload_then_success(tmp_path: Path) -> None:
    """Overload waits 60s then succeeds on retry with retries_used recorded."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    fake = FakeModelClient([
        ModelOverloadedError("503"),
        _make_reply("hardware", "low"),
    ])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-test",
            "--patience", "3",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 0
    assert sleeps == [60]
    joined = "\n".join(outputs)
    assert "Ticket 101 overloaded, waiting 60s, retry 1 of 3" in joined
    assert "Total real attempts: 2" in joined
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-test-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored"] is False
    assert saved["tickets"][0]["retries_used"] == 1
    assert saved["summary"]["scored_count"] == 1


def test_patience_overload_exhausts_60_120_240_then_stops_and_saves(tmp_path: Path) -> None:
    """Overload every attempt waits exactly 60, 120, 240s, then stops and saves."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    fake = FakeModelClient([
        ModelOverloadedError("503"),
        ModelOverloadedError("503"),
        ModelOverloadedError("503"),
        ModelOverloadedError("503"),
    ])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-ov",
            "--patience", "3",
            "--max-attempts", "10",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 1
    assert sleeps == [60, 120, 240]
    joined = "\n".join(outputs)
    assert "Ticket 101 overloaded, waiting 60s, retry 1 of 3" in joined
    assert "Ticket 101 overloaded, waiting 120s, retry 2 of 3" in joined
    assert "Ticket 101 overloaded, waiting 240s, retry 3 of 3" in joined
    assert "Stopped at ticket #101" in joined
    assert "Total real attempts: 4" in joined
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-ov-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored"] is True
    assert saved["tickets"][0]["not_scored_reason"] == "overloaded"
    assert saved["tickets"][0]["retries_used"] == 3


def test_patience_rate_limit_then_success(tmp_path: Path) -> None:
    """Rate limit waits 65s and succeeds on single retry."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    fake = FakeModelClient([
        RateLimitError("429"),
        _make_reply("hardware", "low"),
    ])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-rl",
            "--patience", "3",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 0
    assert sleeps == [65]
    assert "Ticket 101 rate_limited, waiting 65s, retry 1 of 1" in "\n".join(outputs)
    assert "Total real attempts: 2" in "\n".join(outputs)
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-rl-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["retries_used"] == 1


def test_patience_rate_limit_twice_stops_after_one_retry(tmp_path: Path) -> None:
    """Two rate limits wait 65s once then stop (do not keep retrying)."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    fake = FakeModelClient([
        RateLimitError("429"),
        RateLimitError("429"),
        _make_reply("hardware", "low"),
    ])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-rl2",
            "--patience", "3",
            "--max-attempts", "10",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 1
    assert sleeps == [65]
    assert len(fake.calls) == 2
    assert "Stopped at ticket #101" in "\n".join(outputs)
    assert "Total real attempts: 2" in "\n".join(outputs)
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-rl2-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored_reason"] == "rate_limited"
    assert saved["tickets"][0]["retries_used"] == 1


def test_patience_max_attempts_cap_stops_and_saves(tmp_path: Path) -> None:
    """Default max-attempts cap (2x tickets needing a model) stops and saves progress."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=2)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    # Default max_attempts = 2 * 2 = 4; all attempts overload so stop after 4 attempts (3 waits).
    fake = FakeModelClient([ModelOverloadedError("503")] * 6)

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-cap",
            "--patience", "5",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 1
    assert len(fake.calls) == 4
    assert sleeps == [60, 120, 240]
    joined = "\n".join(outputs)
    assert "max attempts 4 reached" in joined
    assert "Total real attempts: 4" in joined
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-cap-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored"] is True
    assert saved["tickets"][0]["retries_used"] == 3


def test_patience_does_not_retry_invalid_output(tmp_path: Path) -> None:
    """invalid_output is never retried by patience mode."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    # Two bad replies trigger triage_ticket's single internal JSON retry, then invalid_output.
    fake = FakeModelClient(["{bad1", "{bad2", _make_reply("hardware", "low")])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-inv",
            "--patience", "3",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 0
    assert sleeps == []
    assert len(fake.calls) == 2
    saved = json.loads((results_dir / "gemini-4-hydrogen-pat-inv-2026-12-24.json").read_text(encoding="utf-8"))
    assert saved["tickets"][0]["not_scored"] is True
    assert saved["tickets"][0]["not_scored_reason"] == "invalid_output"
    assert saved["tickets"][0]["retries_used"] == 0


def test_patience_zero_matches_original_no_retry_behaviour(tmp_path: Path) -> None:
    """Default --patience 0 does not wait or retry on overload."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=1)
    results_dir = tmp_path / "results"
    sleeps: list[float] = []
    outputs: list[str] = []
    fake = FakeModelClient([ModelOverloadedError("503"), _make_reply("hardware", "low")])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-zero",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=outputs.append,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 1
    assert sleeps == []
    assert len(fake.calls) == 1
    assert "Total real attempts: 1" in "\n".join(outputs)


def test_patience_resume_keeps_scored_tickets_and_handles_missing_retries_used(tmp_path: Path) -> None:
    """Resuming a legacy file without retries_used keeps scored tickets intact."""
    tickets_path = tmp_path / "mini.json"
    _write_mini_tickets(tickets_path, count=2)
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    saved_path = results_dir / "gemini-4-hydrogen-pat-res-2026-12-24.json"
    saved_path.write_text(
        json.dumps(
            {
                "model": "gemini-4-hydrogen",
                "label": "pat-res",
                "date": "2026-12-24",
                "tickets_file": "mini.json",
                "tickets_sha256": evaluate.compute_tickets_sha256(tickets_path),
                "prompt_fingerprint": evaluate.compute_prompt_fingerprint(),
                "tickets": [
                    {
                        "id": 101,
                        "organisation": "ags",
                        "expected_category": "hardware",
                        "actual_category": "hardware",
                        "expected_priority": "low",
                        "actual_priority": "low",
                        "category_correct": True,
                        "priority_correct": True,
                        "both_correct": True,
                        "confidence": "high",
                        "needs_human": False,
                        "escalated": False,
                        "injection_detected": False,
                        "rule_notes": [],
                        "not_scored": False,
                        "not_scored_reason": None,
                        "used_model_request": True,
                        # Intentionally omits retries_used to verify backward compatibility.
                    },
                    {
                        "id": 102,
                        "organisation": "glory_school",
                        "expected_category": "hardware",
                        "actual_category": "other",
                        "expected_priority": "low",
                        "actual_priority": "medium",
                        "category_correct": None,
                        "priority_correct": None,
                        "both_correct": None,
                        "confidence": "low",
                        "needs_human": True,
                        "escalated": True,
                        "injection_detected": False,
                        "rule_notes": ["model_fallback"],
                        "not_scored": True,
                        "not_scored_reason": "overloaded",
                        "used_model_request": True,
                    },
                ],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    sleeps: list[float] = []
    fake = FakeModelClient([
        ModelOverloadedError("503"),
        _make_reply("hardware", "low"),
    ])

    code = evaluate.main(
        argv=[
            "--model", "gemini-4-hydrogen",
            "--tickets", str(tickets_path),
            "--label", "pat-res",
            "--resume",
            "--patience", "3",
            "--results-dir", str(results_dir),
        ],
        input_fn=lambda _p: "y",
        output_fn=lambda _m: None,
        client=fake,
        clock=_fake_clock,
        sleep=sleeps.append,
        today="2026-12-24",
    )

    assert code == 0
    assert sleeps == [60]
    assert len(fake.calls) == 2
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["summary"]["scored_count"] == 2
    assert saved["tickets"][0]["id"] == 101
    assert "retries_used" not in saved["tickets"][0]
    assert saved["tickets"][1]["id"] == 102
    assert saved["tickets"][1]["retries_used"] == 1


