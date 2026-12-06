"""Automated UI tests for app.py using Streamlit AppTest."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.test_unit import SYNTHETIC_HANDBOOK

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handbook_text: str | None = SYNTHETIC_HANDBOOK) -> AppTest:
    hb = tmp_path / "ui_handbook.md"
    if handbook_text is not None:
        hb.write_text(handbook_text, encoding="utf-8")
    monkeypatch.setenv("HANDBOOK_PATH", str(hb))
    return AppTest.from_file(str(APP_PATH), default_timeout=30)


def test_ui_welcome_and_offline_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    at = _make_app(tmp_path, monkeypatch)
    at.run()

    assert not at.exception
    # Welcome/hero screen must render even when model is unavailable
    assert any("unavailable" in m.value.lower() for m in at.warning)
    assert any("Ask anything about company HR policies" in c.placeholder for c in at.chat_input)
    assert any("Your HR Questions. Clear Answers." in m.value for m in at.markdown)

    # Suggested questions must reflect actual handbook topics (casual leave present, WFH absent in synthetic)
    labels = [b.label for b in at.button]
    assert any("What is the casual leave policy?" in lbl for lbl in labels)
    assert not any("What is the work-from-home policy?" in lbl for lbl in labels)

    # Asking a question while model is unavailable still falls back safely to grounded extraction
    at.chat_input[0].set_value("How many casual leaves do I get?").run()
    msgs = at.session_state["messages"]
    assert len(msgs) == 2
    assert "9" in msgs[1]["content"]
    assert msgs[1]["section"] == "1.1 Casual leave"
    assert msgs[1]["offline_note"] is True


def test_ui_missing_handbook_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    at = _make_app(tmp_path, monkeypatch, handbook_text=None)
    at.run()

    assert not at.exception
    assert any("not found" in e.value.lower() for e in at.error)
    assert at.chat_input[0].disabled is True


def test_ui_chat_session_source_refusal_empty_and_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "assistant.qa.chat",
        lambda *a, **k: '{"supported": true, "section": "1.1", "answer": "Employees get 9 days of casual leave."}',
    )

    at = _make_app(tmp_path, monkeypatch)
    at.run()

    # 1. Empty/whitespace input shows warning and adds no messages
    at.chat_input[0].set_value("   ").run()
    assert len(at.session_state["messages"]) == 0
    assert any("enter a question" in w.value.lower() for w in at.warning)

    # 2. Normal covered question appends user + assistant with real source section badge
    at.chat_input[0].set_value("How many casual leaves do I get?").run()
    msgs = at.session_state["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert "9" in msgs[1]["content"]
    assert msgs[1]["section"] == "1.1 Casual leave"
    assert any("Source: Section 1.1 Casual leave" in m.value for m in at.markdown)

    # 3. Unsupported question triggers exact 'Please ask HR' fallback without fabricating sources
    at.chat_input[0].set_value("Does the company pay for my gym?").run()
    msgs = at.session_state["messages"]
    assert len(msgs) == 4
    assert msgs[3]["content"] == "Please ask HR"
    assert msgs[3]["section"] is None
    # Verify only the first message rendered a Source badge (no fabricated badge on second message)
    source_badges = [m.value for m in at.markdown if "Source: Section" in m.value]
    assert len(source_badges) == 1

    # 4. Repeated covered question succeeds cleanly in the same session
    at.chat_input[0].set_value("How many casual leaves do I get?").run()
    assert len(at.session_state["messages"]) == 6

    # 5. Clear Conversation resets history
    clear_btn = [b for b in at.button if "Clear Conversation" in b.label][0]
    clear_btn.click().run()
    assert len(at.session_state["messages"]) == 0
    assert any("Your HR Questions. Clear Answers." in m.value for m in at.markdown)


def test_ui_suggested_card_and_new_chat_button(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "assistant.qa.chat",
        lambda *a, **k: '{"supported": true, "section": "1.1", "answer": "Employees get 9 days of casual leave."}',
    )
    at = _make_app(tmp_path, monkeypatch)
    at.run()

    suggested = [b for b in at.button if "What is the casual leave policy?" in b.label][0]
    suggested.click().run()
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][1]["section"] == "1.1 Casual leave"

    new_btn = [b for b in at.button if "New Chat" in b.label][0]
    new_btn.click().run()
    assert len(at.session_state["messages"]) == 0
