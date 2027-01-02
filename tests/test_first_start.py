"""The first start says what it is doing, and ends with Voxa's own brain.

Field report (2027-01-01): Voxa downloaded 1.6 GB of Whisper for a minute without a word, said "The AI
server exited with code 127", and then thought with qwen2.5:0.5b, not with Spaced 0.8b facts.
"""
import sys
import types

import pytest

from voxa import smallbrain, transcription
from voxa.config import Settings
from voxa.welcome import probe


def _hub(monkeypatch, tmp_path, cached: bool):
    calls = []

    def snapshot_download(repo, local_files_only=False, tqdm_class=None, **_kw):
        if local_files_only:
            if not cached:
                raise OSError("not here")
            (tmp_path / "model.bin").write_bytes(b"x")
            return str(tmp_path)
        calls.append(repo)
        bar = tqdm_class(total=2_000, unit="B", desc="Downloading", name="huggingface_hub.x")
        bar.update(2_000)
        bar.total = 1_000_002_000
        bar.update(500_000_000)
        bar.update(500_000_000)
        tqdm_class(total=5, desc="Fetching 5 files").update(5)
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    utils = types.SimpleNamespace(_MODELS={"turbo": "some/turbo"})
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    return calls


def test_a_missing_whisper_reports_its_download(monkeypatch, tmp_path):
    pytest.importorskip("tqdm")
    calls, seen = _hub(monkeypatch, tmp_path, cached=False), []
    transcription.fetch_whisper("turbo", lambda done, total: seen.append((done, total)))
    assert calls == ["some/turbo"]
    # The small files alone are not "100%".
    assert seen == [(0, 0), (500_002_000, 1_000_002_000), (1_000_002_000, 1_000_002_000)]


def test_a_whisper_already_here_is_not_downloaded(monkeypatch, tmp_path):
    pytest.importorskip("tqdm")
    calls, seen = _hub(monkeypatch, tmp_path, cached=True), []
    transcription.fetch_whisper("turbo", lambda *a: seen.append(a))
    assert calls == [] and seen == []


def test_an_ollama_that_never_answers_still_leads_to_her_own_brain():
    def down():
        raise OSError("down")

    assert probe("ollama", lambda: True, down, attempts=2, sleep=lambda _s: None) == "brain"


@pytest.mark.parametrize(
    ("backend", "code", "words"),
    [("ollama", 127, "Ollama is not installed"), ("llamacpp", 1, "brain is not downloaded")],
)
def test_a_missing_program_or_brain_is_named(tmp_path, backend, code, words):
    from voxa.server import SERVER_FAILED, AiServerManager

    process = types.SimpleNamespace(pid=1, returncode=code, stdout=None, poll=lambda: code, wait=lambda timeout=None: code)
    manager = AiServerManager(
        Settings(ai_backend=backend, llamacpp_model=str(tmp_path / "missing.gguf")),
        popen=lambda *_a, **_k: process, is_reachable=lambda _url: False, flatpak=lambda: False, log_dir=tmp_path,
    )
    manager._process = process
    assert manager.wait_until_ready(timeout=0) is False
    health = manager.health()
    assert health.status == SERVER_FAILED
    assert words in health.last_error.splitlines()[0]
    assert "code" not in health.last_error.splitlines()[0]


def _gtk():
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gtk

    if not Gtk.init_check():
        pytest.skip("no display for GTK")
    Adw.init()
    return Adw


def _window(Adw, **settings):
    """A plain window with the hearing mixin's setup screen on it."""
    from voxa.generation import Generation
    from voxa.hearing_mixin import HearingMixin

    class Window(HearingMixin, Adw.ApplicationWindow):
        pass

    window = Window()
    window.settings = Settings(**settings)
    window.config_store = types.SimpleNamespace(save=lambda _s: None)
    window._whisper_generation = Generation()
    window._setup_dialog, window._setup_hidden, window._closing = None, False, False
    window._welcome_followup = False
    window.statuses = []
    window._set_status = lambda text, busy=False: window.statuses.append(text)
    window.present()
    return window


def test_the_setup_screen_names_the_installation_and_its_progress():
    window = _window(_gtk())
    generation = window._whisper_generation.bump()
    window._on_whisper_download("turbo", 0, 0, generation)
    dialog = window._setup_dialog
    assert dialog.headline.get_text() == "Installing Whisper turbo, so I can understand speech"
    window._on_whisper_download("turbo", 810_000_000, 1_620_000_000, generation)
    assert window._setup_dialog is dialog
    assert dialog.detail.get_text() == "50% — 810 of 1,620 MB" and dialog.progress.get_fraction() == 0.5
    dialog.show_failure("Whisper could not be installed", "offline", lambda: None)
    assert dialog.retry_button.get_visible()
    window._setup_done()
    assert window._setup_dialog is None and window._setup_hidden is False


def test_a_setup_screen_closed_by_the_user_stays_closed():
    window = _window(_gtk())
    window._on_brain_download(0, 0)
    window._setup_dialog.emit("closed")
    window._on_brain_download(50, 100)
    assert window._setup_dialog is None and window.statuses[-1].endswith("50%")


def test_her_own_brain_is_offered_once_and_never_over_a_choice(monkeypatch):
    from voxa import hearing_mixin

    Adw = _gtk()
    monkeypatch.delenv("VOXA_NO_WELCOME", raising=False)
    shown = []
    monkeypatch.setattr(hearing_mixin, "WelcomeDialog", lambda _name, step, _do: types.SimpleNamespace(
        present=lambda _parent: shown.append(step)))
    chosen = _window(Adw, welcomed=True, ollama_model="mistral:7b", ollama_model_user_picked=True)
    chosen._offer_own_brain()
    assert shown == []
    window = _window(Adw, welcomed=True, ollama_model="qwen2.5:0.5b")
    window._offer_own_brain()
    window._offer_own_brain()
    assert shown == ["brain"]


def test_a_missing_model_is_replaced_by_her_own_brain_first():
    from tests.test_engine_ui import _fake_window  # the same stub the picker tests use
    from voxa.server import SERVER_READY
    from voxa.window import MainWindow

    win, _saved, _ = _fake_window("ollama", ollama_model="gone:1b", server_status=SERVER_READY)
    win._ai_client = lambda: types.SimpleNamespace()
    MainWindow._apply_ollama_models(win, ["mistral:7b", smallbrain.DEFAULT_OLLAMA_MODEL])
    assert win.settings.ollama_model == smallbrain.DEFAULT_OLLAMA_MODEL
