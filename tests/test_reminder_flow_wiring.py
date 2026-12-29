"""The "When?" window wiring (#252): a tool asks, the next sentence answers."""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

Adw.init()

import types  # noqa: E402

from voxa import window as window_module  # noqa: E402
from voxa.agent.reminders import REMINDER_ASK_WHEN  # noqa: E402
from voxa.ui.state import AssistantModel, AssistantState  # noqa: E402

MainWindow = window_module.MainWindow


class ConversationRecorder:
    def __init__(self) -> None:
        self.held = 0
        self.released = 0

    def hold_prompt(self) -> None:
        self.held += 1

    def release_prompt(self) -> None:
        self.released += 1


def make_ns() -> types.SimpleNamespace:
    model = AssistantModel()
    model.set_state(AssistantState.READY)
    ns = types.SimpleNamespace()
    ns._reminder_flow = None
    ns.assistant_model = model
    ns.conversation = ConversationRecorder()
    ns.ran = []
    ns.asked = []

    ns._run_tool = lambda call, prompt: ns.ran.append((call, prompt))
    ns.ask_ai = lambda prompt: ns.asked.append(prompt)
    ns._on_tool_finished = lambda result: ns.ran.append(result)
    return ns


def test_a_time_answers_the_question_and_sets_the_reminder() -> None:
    ns = make_ns()
    assert MainWindow._feed_tool_detail(ns, f"{REMINDER_ASK_WHEN}\x00call mum")
    assert ns._reminder_flow is not None and ns._reminder_flow.text == "call mum"
    assert ns.conversation.held == 1

    assert MainWindow._feed_reminder_flow(ns, "at five")
    assert ns._reminder_flow is None
    call, prompt = ns.ran[0]
    assert call.tool == "set_reminder" and call.args == {"when": "at five", "text": "call mum"}
    assert prompt == "at five"


def test_giving_up_ends_it_without_setting_anything() -> None:
    ns = make_ns()
    MainWindow._feed_tool_detail(ns, f"{REMINDER_ASK_WHEN}\x00wake up")
    assert MainWindow._feed_reminder_flow(ns, "never mind")
    assert ns._reminder_flow is None
    assert ns.ran[0].ok and "no reminder" in ns.ran[0].speech


def test_another_request_is_answered_and_the_question_is_forgotten() -> None:
    ns = make_ns()
    MainWindow._feed_tool_detail(ns, f"{REMINDER_ASK_WHEN}\x00call mum")
    assert MainWindow._feed_reminder_flow(ns, "open firefox")
    assert ns._reminder_flow is None
    assert ns.asked == ["open firefox"]
    assert ns.ran == []


def test_other_tools_keep_their_own_questions() -> None:
    ns = make_ns()
    assert MainWindow._feed_tool_detail(ns, "save-name")
    assert ns._reminder_flow is None
    assert ns.conversation.held == 0