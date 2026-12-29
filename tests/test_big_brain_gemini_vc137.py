"""vc137 (crhy/voxa#137): Google Gemini and a company's own AI, chosen in Preferences.

Measured under xvfb like every window test here: the provider choice lists the five
brains, choosing Google Gemini shows its model and the button that opens the page
where its key is made, choosing the company AI shows an address and a model, and
pasting a key keeps it in the (fake) keyring, clears the row and says one plain
sentence about whether the brain answered. Nothing here touches the network except
the loopback gateway that stands in for Google.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
import voxa.window as window_module  # noqa: E402
from voxa.agent.secrets import SecretStore  # noqa: E402
from voxa.window import MainWindow  # noqa: E402

pytestmark = pytest.mark.slow

GEMINI_KEY_PAGE = "https://aistudio.google.com/apikey"
GEMINI_KEY = "AIzaSy-test-key-value"
ANSWER_MODELS = [{"id": "gemini-4-carbon"}, {"id": "gemini-helium"}]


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


class FakeKeyring:
    """A keyring in memory: the same three operations the real helpers have."""

    label = "fake"

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.values = dict(values or {})

    def get(self, key: str) -> str:
        return self.values.get(key, "")

    def set(self, key: str, value: str) -> bool:
        self.values[key] = value
        return True

    def delete(self, key: str) -> bool:
        return self.values.pop(key, None) is not None


class _GeminiGateway(BaseHTTPRequestHandler):
    """Google's OpenAI-compatible endpoint, on loopback: GET /models only."""

    def do_GET(self):  # noqa: N802 - http.server API
        body = json.dumps({"object": "list", "data": ANSWER_MODELS}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        return


@pytest.fixture(scope="module")
def application():
    return make_test_application("io.github.crhy.voxa.geminibigbrain")


@pytest.fixture
def gateway():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _GeminiGateway)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1beta/openai"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def window(application, tmp_path, monkeypatch, gateway):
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
    keyring = FakeKeyring()
    monkeypatch.setattr(preferences_module, "default_store", lambda: SecretStore(keyring))
    win = MainWindow(application)
    win.audio = FakeAudio()
    win.speech = FakeSpeech()
    win.whisper._model = object()
    win.devices = []
    win.settings.big_brain_enabled = True
    win.settings.big_brain_gemini_url = gateway
    win.present()
    _pump()
    yield win, keyring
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


def _row(big, kind, title: str):
    return next(
        (w for w in _walk(big) if isinstance(w, kind) and w.get_title() == title),
        None,
    )


def _show_ai_page(dialog) -> None:
    """Put the dialog on the Local AI page: a page that is not shown is not sized."""
    stack = next((w for w in _walk(dialog) if isinstance(w, Adw.ViewStack)), None)
    if stack is None:
        return
    for page in stack.get_pages():
        widget = page.get_child()
        if isinstance(widget, Adw.PreferencesPage) and widget.get_title() == "Local AI":
            stack.set_visible_child(widget)
            return


def _size(widget) -> tuple[int, int]:
    """The size the widget was actually given on screen."""
    return widget.get_allocated_width(), widget.get_allocated_height()


def _note_of(key_row) -> Gtk.Label:
    """The status label riding as the key row's suffix: a Label under that row."""
    notes = [w for w in _walk(key_row) if isinstance(w, Gtk.Label) and w.get_text() != key_row.get_title()]
    assert len(notes) == 1, f"expected one status label under the key row, found {len(notes)}"
    return notes[0]


def _wait_allocated(widget, seconds: float = 5.0) -> None:
    """Pump until the widget has really been given a size on screen."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _pump(30)
        if widget.get_allocated_width() > 100:
            return
        time.sleep(0.02)


def test_the_provider_choice_offers_the_five_brains(window, monkeypatch) -> None:
    win, _keyring = window
    dialog = _open_preferences(win, monkeypatch)
    big = _group(dialog, "Big brain")
    provider = _row(big, Adw.ComboRow, "Answers from")
    labels = [provider.get_model().get_string(i) for i in range(provider.get_model().get_n_items())]
    assert labels == ["Local server", "Claude", "ChatGPT", "Google Gemini", "My company's AI"]
    _close(dialog)


def test_google_gemini_shows_its_model_and_the_page_where_the_key_is_made(window, monkeypatch) -> None:
    win, _keyring = window
    dialog = _open_preferences(win, monkeypatch)
    _show_ai_page(dialog)
    _pump(100)
    big = _group(dialog, "Big brain")
    provider = _row(big, Adw.ComboRow, "Answers from")
    provider.set_selected(3)  # Google Gemini
    _pump(100)
    gemini_model = next(
        w for w in _walk(big) if isinstance(w, Adw.EntryRow) and w.get_text() == "gemini-4-carbon"
    )
    key = _row(big, Adw.EntryRow, "API key")
    address = _row(big, Adw.EntryRow, "Server address")
    assert gemini_model.get_visible()
    assert key.get_visible()
    assert not address.get_visible()

    page = next(
        (b for b in _walk(big) if isinstance(b, Gtk.Button) and b.get_label() == "Get a key"),
        None,
    )
    assert page is not None, "no button opens the page where the Gemini key is made"
    assert page.get_uri() == GEMINI_KEY_PAGE

    for widget, minimum in ((provider, 200), (gemini_model, 200), (key, 200), (page, 60)):
        _wait_allocated(widget)
        width, height = _size(widget)
        name = widget.get_label() if isinstance(widget, Gtk.LinkButton) else widget.get_title()
        assert width >= minimum, f"{name} was given {width}px of width"
        assert 20 < height < 200, f"{name} was given {height}px of height"
    _close(dialog)


def test_the_company_ai_offers_an_address_and_a_model(window, monkeypatch) -> None:
    win, _keyring = window
    dialog = _open_preferences(win, monkeypatch)
    _show_ai_page(dialog)
    _pump(100)
    big = _group(dialog, "Big brain")
    provider = _row(big, Adw.ComboRow, "Answers from")
    provider.set_selected(4)  # My company's AI
    _pump()

    address = _row(big, Adw.EntryRow, "Company AI address")
    key = _row(big, Adw.EntryRow, "API key")
    assert address is not None and address.get_visible()
    assert key.get_visible()
    _wait_allocated(address)
    width, height = _size(address)
    assert width > 200 and 20 < height < 200
    _close(dialog)


def test_pasting_a_key_keeps_it_in_the_keyring_and_says_one_plain_sentence(window, monkeypatch) -> None:
    win, keyring = window
    dialog = _open_preferences(win, monkeypatch)
    _show_ai_page(dialog)
    _pump(100)
    big = _group(dialog, "Big brain")
    provider = _row(big, Adw.ComboRow, "Answers from")
    provider.set_selected(3)  # Google Gemini
    _pump()

    key_row = _row(big, Adw.EntryRow, "API key")
    note = _note_of(key_row)
    key_row.set_text(GEMINI_KEY)
    key_row.emit("entry-activated")

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and note.get_text() in ("checking…", ""):
        _pump(20)
        time.sleep(0.01)

    assert key_row.get_text() == "", "the pasted key stayed in the entry"
    assert GEMINI_KEY not in note.get_text()
    assert note.get_text().endswith("."), f"the sentence is not one plain sentence: {note.get_text()!r}"
    assert "voxa/google_gemini_api_key" in keyring.values
    assert keyring.values["voxa/google_gemini_api_key"] == GEMINI_KEY
    _close(dialog)
    assert win.settings.big_brain_provider == "gemini"
    assert win.settings.big_brain_gemini_model == "gemini-4-carbon"