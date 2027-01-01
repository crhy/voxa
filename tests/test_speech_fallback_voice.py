from __future__ import annotations

import subprocess
import threading

import voxa.speech as speech_mod
from voxa.speech import SpeechService, espeak_voice


def test_espeak_voice_keeps_accent_and_gender():
    assert espeak_voice("local:maggie") == "en-gb+f3"
    assert espeak_voice("local:aoife") == "en-gb+f3"
    assert espeak_voice("local:jack") == "en-us"
    assert espeak_voice("local:oliver") == "en-gb"
    assert espeak_voice("local:french-female") == "fr-fr+f3"
    assert espeak_voice("local:german-male") == "de"


def test_espeak_voice_named_outright_and_unknown():
    assert espeak_voice("espeak:ja+f3") == "ja+f3"
    assert espeak_voice("local:nobody") == "en-us"


def test_offline_fallback_uses_character_voice(monkeypatch):
    service = SpeechService()
    service._voice = "local:maggie"
    cancel_event = threading.Event()
    service.cancel_event = cancel_event

    recorded = []

    def fake_run(argv, *args, **kwargs):
        recorded.append(argv)
        raise subprocess.CalledProcessError(1, "espeak-ng", stderr=b"")

    monkeypatch.setattr(speech_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(speech_mod, "_ui_once", lambda *args: None)

    service._synthesize_offline("hello", 180, cancel_event, "no weights")

    assert recorded
    argv = recorded[0]
    assert argv[0] == "espeak-ng"
    assert "-v" in argv
    assert argv[argv.index("-v") + 1] == "en-gb+f3"


def _pcm16_wav(amplitude: int, n: int = 4000) -> bytes:
    import io
    import math
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(
            b"".join(
                int(amplitude * math.sin(2 * math.pi * 40 * i / 16000)).to_bytes(2, "little", signed=True)
                for i in range(n)
            )
        )
    return buf.getvalue()


def _wav_peak(data: bytes) -> int:
    import wave

    with wave.open(__import__("io").BytesIO(data), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    return max(int.from_bytes(frames[i:i + 2], "little", signed=True) for i in range(0, len(frames), 2))


def test_cap_wav_peaks_loud_input_hits_ceiling():
    from voxa.speech import CEILING_DBFS, cap_wav_peaks

    loud = _pcm16_wav(30000)
    capped = cap_wav_peaks(loud)
    peak = _wav_peak(capped)
    ceiling = 32767.0 * 10.0 ** (CEILING_DBFS / 20.0)
    assert peak <= ceiling + 1


def test_cap_wav_peaks_quiet_input_untouched():
    from voxa.speech import cap_wav_peaks

    quiet = _pcm16_wav(1000)
    assert cap_wav_peaks(quiet) == quiet


def test_synthesize_offline_caps_espeak_output(monkeypatch, tmp_path):
    import subprocess
    import threading

    from voxa.speech import SpeechService, cap_wav_peaks

    service = SpeechService()
    cancel_event = threading.Event()
    service.cancel_event = cancel_event

    loud = _pcm16_wav(32000)
    result = subprocess.CompletedProcess(["espeak-ng"], 0, stdout=loud, stderr=b"")
    monkeypatch.setattr(speech_mod.subprocess, "run", lambda *a, **k: result)
    monkeypatch.setattr(speech_mod, "_ensure_gstreamer", lambda: None)
    monkeypatch.setattr(speech_mod, "_ui_once", lambda fn, *args: fn(*args))
    played = []
    monkeypatch.setattr(service, "_play_file", lambda path, event=None: played.append(path))

    service._synthesize_offline("hello", 180, cancel_event, "no weights")

    assert played
    with open(played[0], "rb") as handle:
        written = handle.read()
    assert _wav_peak(written) <= _wav_peak(cap_wav_peaks(loud)) + 1
