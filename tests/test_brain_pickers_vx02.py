"""vx02: Preferences lets you pick the small brain AND the big brain.

crhy/voxa#137 made the big-brain provider easy to choose, but rhY still had
"no way in Voxa to select the big brain AND small brain".  The Local AI page now
shows one "Small brain" group (the llama.cpp GGUF brain picker + Manage brains),
one "Big brain" group gated on a "Use a big brain" switch with per-provider
model/url/effort rows, and - the bug fix - exactly one "Ollama" group, not two.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from conftest import make_test_application  # noqa: E402
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

import voxa.window as window_module  # noqa: E402
from voxa.config import BIG_BRAIN_CLAUDE_EFFORTS  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

pytestmark = pytest.mark.slow


def _pump(iterations: int = 60) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


class FakeAudio:
    def __init__(self) -> None:
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, device_id, on_audio, on_level, on_error) -> None:
        self._active = True

    def stop(self) -> None:
        self._active = False

    def set_echo_mode(self, mode, source=None) -> None:
        return None


class FakeSpeech:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text, rate, voice, on_started=None, on_done=None, on_error=None, on_words=None) -> None:
        self.spoken.append(text)

    def position(self) -> float:
        return 0.0

    def stop(self) -> None:
        pass


@pytest.fixture(scope="module")
def application():
    app = make_test_application("io.github.crhy.voxa.brainpickerstest")
    return app


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("VOXA_ACTION_LOG", str(tmp_path / "state" / "actions.jsonl"))
    for name in (
        "_load_whisper",
        "_load_wake_whisper",
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
        "_warm_up_model",
    ):
        monkeypatch.setattr(MainWindow, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(window_module, "install_styles", lambda *args: None)
    win = MainWindow(application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    # The save handler iterates self.devices; empty keeps that branch quiet.
    win.devices = []
    win.present()
    _pump()
    yield win
    win._closing = True
    win.assistant.go_offline()
    win.destroy()
    _pump(20)


def _children(widget):
    if hasattr(widget, "get_child"):
        try:
            child = widget.get_child()
        except TypeError:
            child = None
        if child is not None:
            return child
    if hasattr(widget, "get_first_child"):
        return widget.get_first_child()
    return None


def _walk(widget):
    child = _children(widget)
    while child is not None:
        nxt = child.get_next_sibling()
        yield child
        yield from _walk(child)
        child = nxt


def _open_preferences(window, monkeypatch) -> Adw.PreferencesDialog:
    """Present the real dialog and hand back the widget so it can be driven."""
    captured: list[Adw.PreferencesDialog] = []
    original_present = Adw.PreferencesDialog.present

    def spy_present(self, parent=None):
        captured.append(self)
        return original_present(self, parent)

    monkeypatch.setattr(Adw.PreferencesDialog, "present", spy_present)
    window.show_preferences()
    _pump()
    assert captured, "the Preferences dialog did not open"
    return captured[0]


def _close(dialog) -> None:
    dialog.close()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        while GLib.MainContext.default().iteration(False):
            pass
        if not dialog.get_visible():
            break
        time.sleep(0.01)
    _pump(20)


def _group(dialog, title: str):
    return next(
        (w for w in _walk(dialog) if isinstance(w, Adw.PreferencesGroup) and w.get_title() == title),
        None,
    )


def _titles_of_type(dialog, widget_type):
    return [w.get_title() for w in _walk(dialog) if isinstance(w, widget_type)]


def test_groups_are_named_once_apiece(window, monkeypatch) -> None:
    dialog = _open_preferences(window, monkeypatch)
    group_titles = _titles_of_type(dialog, Adw.PreferencesGroup)
    assert group_titles.count("Small brain") == 1
    assert group_titles.count("Big brain") == 1
    # The duplicate "Ollama" group was the bug: it must appear exactly once now.
    assert group_titles.count("Ollama") == 1
    assert group_titles.count("Voxa brains") == 0  # Manage brains moved into the small brain
    _close(dialog)


def test_small_brain_group_holds_the_backend_and_manage_brains(window, monkeypatch) -> None:
    window.settings.ai_backend = "llamacpp"
    dialog = _open_preferences(window, monkeypatch)
    small = _group(dialog, "Small brain")
    row_titles = _titles_of_type(small, Adw.PreferencesRow)
    assert "Backend" in row_titles
    assert "Brain" in row_titles
    assert "Download or remove brains" in row_titles
    _close(dialog)


def test_big_brain_switch_toggles_the_other_big_rows(window, monkeypatch) -> None:
    window.settings.big_brain_provider = "local"
    dialog = _open_preferences(window, monkeypatch)
    big = _group(dialog, "Big brain")

    switch = next(w for w in _walk(big) if isinstance(w, Adw.SwitchRow) and w.get_title() == "Use a big brain")
    provider = next(w for w in _walk(big) if isinstance(w, Adw.ComboRow) and w.get_title() == "Answers from")
    url = next(w for w in _walk(big) if isinstance(w, Adw.EntryRow) and w.get_title() == "Server address")

    assert not switch.get_active()
    assert not provider.get_visible()
    switch.set_active(True)
    _pump()
    assert provider.get_visible()
    assert url.get_visible()

    switch.set_active(False)
    _pump()
    # Turning the big brain off hides every row in the group but the switch.
    assert switch.get_visible()
    assert not provider.get_visible()
    assert not url.get_visible()
    assert not any(
        w.get_visible() for w in _walk(big) if isinstance(w, Adw.EntryRow) or isinstance(w, Adw.ComboRow)
    )

    switch.set_active(True)
    _pump()
    assert provider.get_visible()
    _close(dialog)


def test_big_brain_rows_follow_the_provider(window, monkeypatch) -> None:
    window.settings.big_brain_enabled = True
    dialog = _open_preferences(window, monkeypatch)
    big = _group(dialog, "Big brain")
    provider = next(w for w in _walk(big) if isinstance(w, Adw.ComboRow) and w.get_title() == "Answers from")
    models = [w for w in _walk(big) if isinstance(w, Adw.EntryRow) and w.get_title() == "Model"]
    assert len(models) == 5  # local, claude, openai, gemini and custom each have a Model row

    def visible_model_rows() -> list:
        return [w for w in models if w.get_visible()]

    provider.set_selected(0)  # local
    _pump()
    assert [w.get_text() for w in visible_model_rows()] == [window.settings.big_brain_model]
    provider.set_selected(1)  # claude
    _pump()
    assert [w.get_text() for w in visible_model_rows()] == ["claude-opus-5-5"]
    provider.set_selected(2)  # openai / ChatGPT
    _pump()
    assert [w.get_text() for w in visible_model_rows()] == ["gpt-5"]
    provider.set_selected(3)  # gemini (vc137)
    _pump()
    assert [w.get_text() for w in visible_model_rows()] == ["gemini-4-carbon"]
    provider.set_selected(4)  # the company's own AI (vc137)
    _pump()
    assert [w.get_text() for w in visible_model_rows()] == [""]
    _close(dialog)


def test_changing_the_big_brain_rows_and_closing_saves_them(window, monkeypatch) -> None:
    window.settings.big_brain_enabled = True
    window.settings.big_brain_provider = "local"
    dialog = _open_preferences(window, monkeypatch)
    big = _group(dialog, "Big brain")

    provider = next(w for w in _walk(big) if isinstance(w, Adw.ComboRow) and w.get_title() == "Answers from")
    url = next(w for w in _walk(big) if isinstance(w, Adw.EntryRow) and w.get_title() == "Server address")
    effort = next(w for w in _walk(big) if isinstance(w, Adw.ComboRow) and w.get_title() == "Effort")
    models = [w for w in _walk(big) if isinstance(w, Adw.EntryRow) and w.get_title() == "Model"]

    # Identify each Model row by the value it loaded, then edit it. The five rows
    # are in the picker's order (local, claude, openai, gemini, custom); two of them
    # start empty, so the index is what names them.
    models[0].set_text("big-local")  # default big_brain_model is empty
    models[1].set_text("big-claude")
    models[2].set_text("big-openai")
    models[3].set_text("big-gemini")
    models[4].set_text("big-company")

    url.set_text("http://my.big:8080/v1")
    effort.set_selected(list(BIG_BRAIN_CLAUDE_EFFORTS).index("xhigh"))
    provider.set_selected(1)  # Claude
    _pump()
    _close(dialog)

    saved = window.settings
    assert saved.big_brain_enabled is True
    assert saved.big_brain_provider == "claude"
    assert saved.big_brain_url == "http://my.big:8080/v1"
    assert saved.big_brain_model == "big-local"
    assert saved.big_brain_claude_model == "big-claude"
    assert saved.big_brain_openai_model == "big-openai"
    assert saved.big_brain_gemini_model == "big-gemini"
    assert saved.big_brain_custom_model == "big-company"
    assert saved.big_brain_claude_effort == "xhigh"


def test_own_gguf_survives_opening_and_closing_preferences(window, monkeypatch) -> None:
    # A small brain that is not a downloaded catalog brain must not be swapped
    # for the first catalog entry just because Preferences was opened and closed.
    window.settings.ai_backend = "llamacpp"
    window.settings.llamacpp_model = "/home/someone/models/my-own.gguf"
    dialog = _open_preferences(window, monkeypatch)
    brain = next(w for w in _walk(dialog) if isinstance(w, Adw.ComboRow) and w.get_title() == "Brain")
    assert brain.get_selected_item().get_string() == "Own brain: my-own.gguf"
    _close(dialog)
    assert window.settings.llamacpp_model == "/home/someone/models/my-own.gguf"
