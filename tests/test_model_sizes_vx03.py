"""vx03: the model manager fills in sizes; the Local big brain lists its models.

crhy/voxa, from rhY's screenshots of the installed Flatpak: every "Manage
Ollama Models" row stayed on "Calculating size…" forever (a merge lost the
code that replaced the subtitle), and the Local big brain's "Model" field was
an empty entry with no hint of what the server offers.  Now the rows end up
"<size> GB" or "Size unknown", and a picker suffix lists /models ids the
server answers.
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

import voxa.preferences_mixin as preferences_module  # noqa: E402
from voxa.ollama import ModelInfo, OllamaError  # noqa: E402
from voxa.openai_compat import OpenAICompatibleError  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

pytestmark = pytest.mark.slow

SERVER_DOWN = "Server not answering"


def _pump(iterations: int = 60) -> None:
    ctx = GLib.MainContext.default()
    for _ in range(iterations):
        ctx.iteration(False)


def _settle(predicate, timeout: float = 5.0) -> bool:
    """Pump the GTK context while a worker thread answers (wall-clock bound)."""
    deadline = time.monotonic() + timeout
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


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
    app = make_test_application("io.github.crhy.voxa.modelsizestest")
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
    import voxa.window as window_module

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


# ---------------------------------------------------------------- size rows


class SizedClient:
    def list_models(self):
        return ["tiny", "zero"]

    def list_models_detailed(self):
        return [
            ModelInfo(name="tiny", size_bytes=int(0.6 * 1024**3)),
            ModelInfo(name="zero", size_bytes=0),
        ]


class SizelessClient:
    def list_models(self):
        return ["one", "two"]

    def list_models_detailed(self):
        raise OllamaError("/api/tags answered, /api/show sizes did not")


def _open_model_manager(window, monkeypatch) -> Adw.Dialog:
    captured: list[Adw.Dialog] = []
    real_present = Adw.Dialog.present
    monkeypatch.setattr(
        Adw.Dialog,
        "present",
        lambda dialog, parent=None: (captured.append(dialog), real_present(dialog, parent))[1],
    )
    window._show_model_manager()
    _pump()
    assert captured, "the model manager did not open"
    return captured[0]


def _subtitle(dialog, title: str) -> str:
    row = next(
        (w for w in _walk(dialog) if isinstance(w, Adw.ActionRow) and w.get_title() == title),
        None,
    )
    return row.get_subtitle() if row is not None else ""


def test_installed_rows_end_with_sizes(window, monkeypatch) -> None:
    window.settings.ai_backend = "ollama"
    monkeypatch.setattr(preferences_module, "OllamaClient", lambda *a, **k: SizedClient())
    dialog = _open_model_manager(window, monkeypatch)
    assert _settle(lambda: _subtitle(dialog, "tiny") == "0.6 GB")
    assert _subtitle(dialog, "zero") == "Size unknown"
    assert not any(
        row.get_subtitle() == "Calculating size…"
        for row in _walk(dialog)
        if isinstance(row, Adw.ActionRow)
    )
    _close(dialog)


def test_failed_size_call_leaves_size_unknown(window, monkeypatch) -> None:
    window.settings.ai_backend = "ollama"
    monkeypatch.setattr(preferences_module, "OllamaClient", lambda *a, **k: SizelessClient())
    dialog = _open_model_manager(window, monkeypatch)
    assert _settle(lambda: _subtitle(dialog, "one") == "Size unknown")
    assert _subtitle(dialog, "two") == "Size unknown"
    _close(dialog)


# ------------------------------------------------------- big brain picker


class ListingBrain:
    def __init__(self, *args) -> None:
        pass

    def list_models(self, timeout=3.0):
        return ["qwen3.8-flash-next-iq3_s", "second-model"]


class DownBrain:
    def __init__(self, *args) -> None:
        pass

    def list_models(self, timeout=3.0):
        raise OpenAICompatibleError("server not answering")


def _open_preferences(window, monkeypatch) -> Adw.PreferencesDialog:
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


def _group(dialog, title: str):
    return next(
        (w for w in _walk(dialog) if isinstance(w, Adw.PreferencesGroup) and w.get_title() == title),
        None,
    )


def _entry_under(widget):
    parent = widget.get_parent()
    while parent is not None and not isinstance(parent, Adw.EntryRow):
        parent = parent.get_parent()
    return parent


def _picker_in(dialog) -> Gtk.DropDown:
    big = _group(dialog, "Big brain")
    return next(w for w in _walk(big) if isinstance(w, Gtk.DropDown))


def test_big_brain_local_picker_lists_and_picks(window, monkeypatch) -> None:
    window.settings.big_brain_enabled = True
    window.settings.big_brain_provider = "local"
    monkeypatch.setattr(preferences_module, "OpenAICompatibleClient", lambda *a, **k: ListingBrain())
    dialog = _open_preferences(window, monkeypatch)
    picker = _picker_in(dialog)
    assert _settle(
        lambda: picker.get_model() is not None and picker.get_model().get_n_items() == 3
    )
    listed = picker.get_model()
    ids = [listed.get_string(i) for i in range(listed.get_n_items())]
    assert ids == ["Server default", "qwen3.8-flash-next-iq3_s", "second-model"]
    entry = _entry_under(picker)
    assert entry.get_title() == "Model"
    assert entry.get_tooltip_text() == "Empty: the server's default model"
    # An empty entry starts on "Server default", so even the server's FIRST
    # (or only) model is a real change of selection and lands in the entry.
    assert picker.get_selected() == 0
    picker.set_selected(1)
    assert entry.get_text() == "qwen3.8-flash-next-iq3_s"
    picker.set_selected(2)
    assert entry.get_text() == "second-model"
    picker.set_selected(0)
    assert entry.get_text() == ""
    picker.set_selected(2)
    _close(dialog)
    assert window.settings.big_brain_model == "second-model"


def test_big_brain_picker_names_a_down_server(window, monkeypatch) -> None:
    window.settings.big_brain_enabled = True
    window.settings.big_brain_provider = "local"
    monkeypatch.setattr(preferences_module, "OpenAICompatibleClient", lambda *a, **k: DownBrain())
    dialog = _open_preferences(window, monkeypatch)
    picker = _picker_in(dialog)
    assert _settle(
        lambda: (
            picker.get_model() is not None
            and picker.get_model().get_n_items() == 1
            and picker.get_model().get_string(0) == SERVER_DOWN
        )
    )
    _close(dialog)
