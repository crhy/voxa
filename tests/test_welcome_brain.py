"""The llama.cpp welcome brain: pure copy first, then the primary click on a fake window."""

import types

import pytest

from voxa.welcome import brain_status, brain_step, mic_step, mic_verdict_sentence, step_text

MIC_ID = "device.serial:Image+_Galyimage_Live_camera_HU12345679876543"
SOURCE = "alsa_input.usb-Image__Galyimage_Live_camera_HU12345679876543-02.analog-stereo"


class FakePactl:
    """A tiny stand-in for pactl: a fixed source volume it remembers, plus the set calls."""

    def __init__(self, volume: int = 66) -> None:
        self.volume = volume
        self.set_calls: list[tuple[str, int]] = []

    def __call__(self, cmd, *_args, **_kwargs):
        if "pactl" not in cmd:
            return types.SimpleNamespace(returncode=1, stdout="")
        args = cmd[cmd.index("pactl") + 1:]
        verb = " ".join(args[:2]) if args[:2] == ["list", "short"] else args[0]
        if verb == "list short":
            out = f"1\t{SOURCE}\talsa-sink\n2\talsa_output.pci.monitor\talsa-sink\n"
            return types.SimpleNamespace(returncode=0, stdout=out)
        if args[0] == "get-source-volume":
            return types.SimpleNamespace(returncode=0,
                                         stdout=f"Source volume: front-left: {self.volume * 655 / 100:.0f} / {self.volume}% / 0.72 (mutable)")
        if args[0] == "set-source-volume":
            self.set_calls.append((args[1], int(args[2].rstrip("%"))))
            self.volume = int(args[2].rstrip("%"))
            return types.SimpleNamespace(returncode=0, stdout="")
        return types.SimpleNamespace(returncode=1, stdout="")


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


# --- the welcome's microphone check (issue #76) -----------------------------

def _mic_ns(peak_raw: float, volume: int = 66):
    from voxa.config import Settings
    from voxa.window import MainWindow

    calls: list = []
    ns = types.SimpleNamespace(
        settings=Settings(),
        devices=[types.SimpleNamespace(identifier=MIC_ID)],
        audio=types.SimpleNamespace(stop=lambda: calls.append("stop")),
        _barge_ctl=types.SimpleNamespace(speaking_now=lambda: False),
        config_store=types.SimpleNamespace(save=lambda _settings: None),
        _mic_welcome={"mic_id": MIC_ID, "generation": None, "level_raw": peak_raw,
                      "peak_raw": peak_raw, "ends": 0.0},
        _mic_welcome_dialog=types.SimpleNamespace(close=lambda: calls.append("close")),
        _mic_runner=FakePactl(volume=volume),
        _toast=lambda text: calls.append(("toast", text)),
        speech=types.SimpleNamespace(speak=lambda text, *_a, **_k: calls.append(("speak", text))),
        _reply_voice=lambda: "voice",
        _show_welcome=lambda step, generation=None, skip_mic=False: calls.append(("show", step, skip_mic)),
    )
    return ns, calls, MainWindow


def test_welcome_mic_too_quiet():
    ns, calls, MainWindow = _mic_ns(peak_raw=1036.0)  # about -30 dBFS
    MainWindow._finish_mic_welcome(ns)
    sentence = next(entry[1] for entry in calls if isinstance(entry, tuple) and entry[0] == "toast")
    assert "quiet" in sentence
    assert calls.count("close") == 1 and calls.count("stop") == 1
    assert ("show", "ready", True) in calls
    assert ns.settings.mic_levels[MIC_ID]["volume_percent"] > 66


def test_welcome_mic_good():
    ns, calls, MainWindow = _mic_ns(peak_raw=8231.0)  # about -12 dBFS
    MainWindow._finish_mic_welcome(ns)
    sentence = next(entry[1] for entry in calls if isinstance(entry, tuple) and entry[0] == "toast")
    assert "good" in sentence
    assert ("show", "ready", True) in calls


def test_welcome_mic_too_loud():
    ns, calls, MainWindow = _mic_ns(peak_raw=23197.0)  # about -3 dBFS
    MainWindow._finish_mic_welcome(ns)
    sentence = next(entry[1] for entry in calls if isinstance(entry, tuple) and entry[0] == "toast")
    assert "loud" in sentence
    assert ns.settings.mic_levels[MIC_ID]["volume_percent"] < 66


def test_welcome_mic_no_microphone():
    assert mic_step(False) == "ready"
    assert mic_step(True) == "mic"
    from voxa.welcome import NO_MIC_NOTE

    assert NO_MIC_NOTE.endswith(".")
    assert not any(char.isdigit() for char in NO_MIC_NOTE)


def test_welcome_mic_verdicts_are_plain():
    assert "quiet" in mic_verdict_sentence(-30.0)
    assert "good" in mic_verdict_sentence(-12.0)
    assert "loud" in mic_verdict_sentence(-3.0)
    for sentence in (mic_verdict_sentence(-30.0), mic_verdict_sentence(-12.0), mic_verdict_sentence(-3.0)):
        assert not any(char.isdigit() for char in sentence)


def test_on_welcome_primary_mic_skip():
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")

    from voxa.window import MainWindow

    calls: list = []
    ns = types.SimpleNamespace(
        settings=types.SimpleNamespace(tts_rate=200),
        speech=types.SimpleNamespace(
            stop=lambda: calls.append("stop"),
            speak=lambda text, *_a, **_k: calls.append(("speak", text)),
        ),
        _mic_welcome=None,
        _mic_welcome_dialog=None,
        _mic_welcome_tick_source=0,
        audio=types.SimpleNamespace(stop=lambda: calls.append("stop")),
        _toast=lambda text: calls.append(("toast", text)),
        _reply_voice=lambda: "voice",
        _stop_mic_welcome=lambda: MainWindow._stop_mic_welcome(ns),
        _say_welcome_how_to=lambda: MainWindow._say_welcome_how_to(ns),
    )
    MainWindow._on_welcome_primary(ns, "mic")
    assert calls[0] == "stop"
    assert "stop" in calls
    assert any(entry[0] == "speak" and "You're all set" in entry[1]
               for entry in calls if isinstance(entry, tuple))


def test_welcome_mic_dialog_geometry():
    gi = pytest.importorskip("gi")
    gi.require_version("Adw", "1")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")

    from voxa.ui.welcome_dialog import WelcomeDialog

    dialog = WelcomeDialog("Voxa", "mic", lambda step: None)
    assert dialog.primary_button.get_label() == "Skip"
    assert dialog.headline.get_text() == "Say something"
    assert "talk normally" in dialog.explanation.get_text()
    assert dialog.mic_area is not None and dialog.mic_status is not None
    dialog.mic_show_level(-12.0)
    assert dialog.mic_level == -12.0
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

        def list_models(self):
            return []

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
        _on_brain_download=lambda done, total: None,
        _setup_done=lambda: None,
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

        def list_models(self):
            return []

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
        _on_brain_download=lambda done, total: None,
        _setup_done=lambda: None,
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
