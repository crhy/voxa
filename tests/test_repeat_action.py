from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, Gdk, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

Adw.init()

from voxa.agent import repeat  # noqa: E402
from voxa.agent.intents import ToolCall  # noqa: E402
from voxa.agent.result import ToolResult  # noqa: E402
from voxa.ui import styles  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

REPEATABLE_PHRASES = [
    "again",
    "do that again",
    "do it again",
    "do that once more",
    "once more",
    "one more time",
    "same again",
    "and again",
    "repeat that action",
    "do the same again",
    "more",
]

NOT_REPEATABLE = [
    "say that again",
    "repeat that",
    "play it again sam",
    "again and again",
]


def test_repeat_phrases():
    for phrase in REPEATABLE_PHRASES:
        assert repeat.is_repeat_action(phrase)
        assert repeat.is_repeat_action(f"Voxa, {phrase}")
        assert repeat.is_repeat_action(f"{phrase} please")
        assert repeat.is_repeat_action(f"Voxa, {phrase} please")


def test_not_repeat_phrases():
    for phrase in NOT_REPEATABLE:
        assert not repeat.is_repeat_action(phrase)
        assert not repeat.is_repeat_action(f"Voxa, {phrase}")
        assert not repeat.is_repeat_action(f"{phrase} please")
        assert not repeat.is_repeat_action(f"Voxa, {phrase} please")


RELATIVE_STEPS = [
    ToolCall("system_volume", {"action": "louder"}),
    ToolCall("system_volume", {"action": "quieter"}),
    ToolCall("media_control", {"action": "next"}),
    ToolCall("compiz_control", {"action": "zoom_in"}),
    ToolCall("scroll", {"direction": "down", "amount": "page"}),
]

ONCE_ONLY = [
    ToolCall("cancel_reminders", {}),
    ToolCall("bitcoin_buy", {"amount": "10"}),
    ToolCall("grocery_order", {}),
    ToolCall("form_submit", {}),
    ToolCall("send_gmail", {}),
    ToolCall("type_text", {"text": "hello"}),
    ToolCall("press_key", {"key": "enter"}),
    ToolCall("uninstall_app", {"name": "vlc"}),
    ToolCall("system_volume", {"action": "set", "percent": "50"}),
    ToolCall("system_volume", {}),
    ToolCall("a_tool_added_next_year", {}),
]


def test_only_listed_steps_can_be_repeated():
    for call in RELATIVE_STEPS:
        assert repeat.repeatable(call), call
    for call in ONCE_ONLY:
        assert not repeat.repeatable(call), call


def test_every_listed_step_is_a_real_tool():
    """A renamed tool must not silently drop out of "again"."""
    from voxa.agent.tools import default_registry

    assert set(repeat.REPEATABLE) <= set(default_registry().names())


LOUDER = RELATIVE_STEPS[0]


def test_an_action_counts_only_after_it_succeeded():
    last = repeat.LastAction()
    ticket = last.begin()
    last.succeeded(ticket, LOUDER, now=1.0)
    assert last.take(now=2.0) is LOUDER
    assert last.take(now=2.0) is None
    last.begin()
    assert last.take(now=3.0) is None


def test_a_late_result_from_an_older_action_is_ignored():
    last = repeat.LastAction()
    old = last.begin()
    new = last.begin()
    last.succeeded(old, LOUDER, now=1.0)
    last.succeeded(new, RELATIVE_STEPS[1], now=1.0)
    last.succeeded(old, LOUDER, now=2.0)
    assert last.take(now=2.0) is RELATIVE_STEPS[1]


def test_a_result_after_a_pause_is_ignored():
    last = repeat.LastAction()
    ticket = last.begin()
    last.clear()
    last.succeeded(ticket, LOUDER, now=1.0)
    assert last.take(now=1.0) is None


def test_again_expires():
    last = repeat.LastAction()
    last.succeeded(last.begin(), LOUDER, now=0.0)
    assert last.take(now=repeat.EXPIRES_SECONDS - 1) is LOUDER
    last.succeeded(last.begin(), LOUDER, now=0.0)
    assert last.take(now=repeat.EXPIRES_SECONDS) is None


# --- the real window, with mocked tools ---------------------------------------------------

@pytest.fixture(scope="module")
def application():
    app = make_test_application("com.crhy.Voxa.RepeatTests")
    assert app.register()
    yield app
    # A real window installs Voxa's stylesheet for the whole display; later layout tests measure without it.
    if styles._provider is not None:
        Gtk.StyleContext.remove_provider_for_display(Gdk.Display.get_default(), styles._provider)
        styles._provider = None


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("_load_whisper", "_load_wake_whisper", "_detect_hardware_async", "_refresh_ollama_models",
                 "_refresh_devices", "_start_ai_server_async", "_restart_ai_server_async", "_stop_ai_server_async"):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    win = MainWindow(application)
    win.ran = []
    win.fails = set()

    def result(call):
        win.ran.append((call.tool, call.args.get("action")))
        if call.tool in win.fails:
            return ToolResult.failure("No.")
        return ToolResult.success("Done.")

    monkeypatch.setattr(win, "_tool_result", result)
    monkeypatch.setattr(win, "_maybe_suggest", lambda: None)
    yield win
    win._closing = True
    win.destroy()


def say(win, prompt, expect_runs):
    win.ask_ai(prompt)
    context = GLib.MainContext.default()
    deadline = time.monotonic() + 5
    settled = 0
    while time.monotonic() < deadline and settled < 5:
        while context.iteration(False):
            pass
        settled = settled + 1 if len(win.ran) >= expect_runs else 0
        time.sleep(0.02)
    assert len(win.ran) == expect_runs, win.ran


UP = ("system_volume", "louder")


def test_again_repeats_the_volume_and_say_that_again_does_not(window):
    say(window, "volume up", 1)
    say(window, "again", 2)
    say(window, "again", 3)
    say(window, "say that again", 4)
    assert window.ran == [UP, UP, UP, ("repeat_last", None)]
    say(window, "again", 4)


@pytest.mark.parametrize("between", ["cancel my reminders", "set volume to 50", "list my reminders"])
def test_again_never_reaches_back_past_another_command(window, between):
    say(window, "volume up", 1)
    say(window, between, 2)
    say(window, "again", 2)


def test_again_does_nothing_after_a_failure(window):
    say(window, "volume up", 1)
    window.fails.add("system_volume")
    say(window, "volume down", 2)
    say(window, "again", 2)


def test_pausing_or_going_offline_forgets_the_action(window):
    say(window, "volume up", 1)
    window._pause_now()
    say(window, "again", 1)
    say(window, "volume up", 2)
    window._port_cancel_inference()
    say(window, "again", 2)


def test_dictation_wins_over_starting_an_issue_or_an_email():
    import inspect

    from voxa.window import MainWindow

    source = inspect.getsource(MainWindow.ask_ai)
    dictating = source.index("if self._external_dictation:")
    assert dictating < source.index("issueflow.parse_post_issue(prompt)")
    assert dictating < source.index("mail.parse_email_command(prompt)")
    assert dictating < source.index("repeat.is_repeat_action(prompt)")
