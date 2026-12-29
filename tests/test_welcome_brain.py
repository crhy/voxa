"""The llama.cpp welcome brain: pure copy first, then the primary click on a fake window."""

import types

import pytest

from voxa.welcome import brain_status, brain_step, step_text


def test_brain_step():
    assert brain_step(True) == "ready"
    assert brain_step(False) == "brain"


def test_step_text_brain():
    headline, explanation, label = step_text("brain")
    assert headline == "One thing first"
    assert "685 MB" in explanation
    assert label == "Download Voxa's brain"


def test_brain_status_table():
    assert brain_status(0, 0) == "Downloading my brain…"
    assert brain_status(0, 100) == "Downloading my brain… 0%"
    assert brain_status(50, 100) == "Downloading my brain… 50%"
    assert brain_status(100, 100) == "Downloading my brain… 100%"


def test_on_welcome_primary_brain():
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")

    from voxa.config import Settings
    from voxa.window import MainWindow

    calls: list[str] = []
    ns = types.SimpleNamespace(
        settings=Settings(),  # the default backend is llama.cpp: the brain step downloads the GGUF
        speech=types.SimpleNamespace(stop=lambda: calls.append("stop")),
        _download_small_brain=lambda: calls.append("brain"),
    )
    MainWindow._on_welcome_primary(ns, "brain")
    assert calls == ["stop", "brain"]


def test_on_welcome_primary_brain_on_ollama_installs_the_default_brain():
    """vdict0: on Ollama the brain step creates the default brain locally
    (braininstall), it does not download the llama.cpp GGUF."""
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")

    from voxa.config import Settings
    from voxa.window import MainWindow

    calls: list[str] = []
    settings = Settings(ai_backend="ollama")
    ns = types.SimpleNamespace(
        settings=settings,
        speech=types.SimpleNamespace(stop=lambda: calls.append("stop")),
        _download_small_brain=lambda: calls.append("gguf"),
        _install_welcome_brain=lambda: calls.append("install"),
    )
    MainWindow._on_welcome_primary(ns, "brain")
    assert calls == ["stop", "install"]


def test_welcome_brain_install_saves_the_created_model(monkeypatch) -> None:
    """vdict0: on Ollama the welcome install creates the default brain locally and
    saves it as the configured model — an explicit ask the migration never overrides."""
    import time

    import voxa.hearing_mixin as hm
    from voxa.config import Settings
    from voxa.generation import Generation
    from voxa.smallbrain import DEFAULT_OLLAMA_MODEL
    from voxa.window import MainWindow

    # The welcome flow lives in HearingMixin today: its idle and client bindings
    # are the ones the install runs through.
    monkeypatch.setattr(hm, "idle", lambda fn, *args, **kw: fn(*args, **kw))

    class FakeClient:
        def __init__(self, base_url):
            self.base_url = base_url

    def fake_install(client, *, cancel_event, on_progress):
        on_progress("downloading", 100, 200)
        return DEFAULT_OLLAMA_MODEL

    monkeypatch.setattr(hm, "OllamaClient", FakeClient)
    monkeypatch.setattr(hm.braininstall, "install_default_brain", fake_install)

    settings = Settings(ai_backend="ollama")
    calls: list[str] = []
    ns = types.SimpleNamespace(
        settings=settings,
        config_store=type("C", (), {"save": lambda _self, s: calls.append("save")})(),
        _welcome_downloading=False,
        _welcome_cancel=None,
        _welcome_generation=Generation(),
        _set_status=lambda text, busy=False: None,
        _refresh_ollama_models=lambda: calls.append("refresh"),
    )
    MainWindow._install_welcome_brain(ns)
    for _ in range(200):
        if not ns._welcome_downloading:
            break
        time.sleep(0.01)

    assert settings.ollama_model == DEFAULT_OLLAMA_MODEL
    assert settings.ollama_model_user_picked is True
    assert "save" in calls and "refresh" in calls


def test_welcome_brain_too_old_offers_the_ollama_update(monkeypatch) -> None:
    """An Ollama that can never load the brain is offered the update (#186),
    not left on a default that sits there broken."""
    import time

    import voxa.hearing_mixin as hm
    from voxa.config import Settings
    from voxa.generation import Generation
    from voxa.window import MainWindow

    monkeypatch.setattr(hm, "idle", lambda fn, *args, **kw: fn(*args, **kw))

    class FakeClient:
        def __init__(self, base_url):
            pass

    def fake_install(client, *, cancel_event, on_progress):
        raise hm.braininstall.OllamaTooOldError("needs Ollama 0.32 or newer")

    monkeypatch.setattr(hm, "OllamaClient", FakeClient)
    monkeypatch.setattr(hm.braininstall, "install_default_brain", fake_install)

    settings = Settings(ai_backend="ollama")
    calls: list[str] = []
    ns = types.SimpleNamespace(
        settings=settings,
        _welcome_downloading=False,
        _welcome_cancel=None,
        _welcome_generation=Generation(),
        _set_status=lambda text, busy=False: None,
        _toast=lambda message: calls.append("toast"),
        _start_ollama_install=lambda: calls.append("update"),
    )
    # the too-old handler is the window's own, run against this stub (idle is direct).
    ns._on_welcome_brain_too_old = lambda message, generation=None: MainWindow._on_welcome_brain_too_old(
        ns, message, generation
    )
    MainWindow._install_welcome_brain(ns)
    for _ in range(200):
        if not ns._welcome_downloading:
            break
        time.sleep(0.01)

    assert calls == ["toast", "update"]
    assert settings.ollama_model == Settings().ollama_model  # the default is left as it was
