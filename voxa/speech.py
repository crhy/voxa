from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import queue
import re
import subprocess
import tempfile
import textwrap
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import speechrate
from .config import DEFAULT_TTS_RATE
from .speechtext import normalize_for_speech

try:
    import edge_tts
except ImportError:  # The offline fallback still works in source-only installs.
    edge_tts = None

Gst: Any = None  # Initialized lazily so importing this module needs no GStreamer or PyGObject.
GLib: Any = None

NATURAL_VOICE_ATTEMPTS = 2
NATURAL_VOICE_RETRY_SECONDS = 0.35
# Issue #171: the Edge TTS stream reads are bounded. A stalled socket used to await forever
# between messages: the retry ladder never ran and the reply was permanent silence. Each
# message gets the idle budget; the whole utterance gets the total budget from its start.
NATURAL_STREAM_IDLE_TIMEOUT = 15.0
NATURAL_STREAM_TOTAL_TIMEOUT = 180.0
# vdict9 (#171): a streaming voice that goes quiet mid-piece for longer than this hands
# the rest of the reply to the local voice; before the first audio byte the same silence
# is a failed start and takes the retry/offline ladder (the old permanent wait is gone).
STREAM_STALL_FALLBACK_SECONDS = 1.5
NATURAL_NO_AUDIO_TIMEOUT_SECONDS = 15.0
LOGGER = logging.getLogger(__name__)

# Roadmap task 4 (voxa-hearing research report 4): keep TTS output peaks around -3 dBFS so the
# speaker is not driven into compression - a distorted speaker creates nonlinear echo exactly
# where the reference has no energy, which is the echo a linear canceller cannot model.
CEILING_DBFS = -3.0


def cap_wav_peaks(data: bytes, ceiling_dbfs: float = CEILING_DBFS) -> bytes:
    """Scale 16-bit PCM WAV bytes down until their loudest sample sits at ``ceiling_dbfs``.

    Audio whose peak is already below the ceiling is returned untouched; a cleaner synthesis
    (Edge/Google voices) needs no cap and must not be made quieter. Only the samples move -
    the WAV parameters round-trip.
    """
    import array
    import io
    import wave

    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getnchannels() < 1 or wav.getsampwidth() != 2:
            return data
        params = wav.getparams()
        frames = wav.readframes(wav.getnframes())
    samples = array.array("h")
    samples.frombytes(frames)
    peak = max((abs(int(s)) for s in samples), default=0)
    ceiling = int(round(32767.0 * 10.0 ** (ceiling_dbfs / 20.0)))
    if peak <= ceiling:
        return data
    scale = ceiling / peak
    try:
        import numpy as np  # fast path when numpy is available (it is, everywhere Voxa runs)
    except ImportError:
        capped = array.array(
            "h", (max(-32768, min(32767, int(s * scale))) for s in samples)
        ).tobytes()
    else:
        capped = np.clip(
            np.frombuffer(frames, dtype="<i2") * scale, -32768, 32767
        ).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(capped)
    return out.getvalue()


# Roadmap task 8 (report 76-83, handoff 6.5): on a SUSPECT overlap Voxa ducks her OWN playback by
# 12 dB over a 20 ms ramp, and restores it on a REJECT. Ducking (not pausing) keeps the false
# positive inaudible without ever lowering the system volume (handoff 233: "Do not globally lower
# system volume as a way to pass tests"). The ramp is LINEAR and pure so it can be unit-tested off
# a device: ``duck_envelope`` returns the per-frame gain a 20 ms ramp from unity to ``duck_gain``
# applies to Voxa's stream, and the same gain back up when she resumes.
DUCK_DB = 12.0
DUCK_RAMP_MS = 20.0
# The 0..1 factor a 12 dB duck maps to (10^(-12/20) = 0.251).
DUCK_GAIN = 10.0 ** (-DUCK_DB / 20.0)


def duck_envelope(n_frames: int, frame_ms: float, *, duck_gain: float = DUCK_GAIN,
                  ramp_ms: float = DUCK_RAMP_MS, up: bool = False) -> list[float]:
    """The per-frame linear gain of a ``ramp_ms`` duck ramp (``up=False``) or restore (``up=True``).

    Down: unity for the first frame, then a linear glide to ``duck_gain`` over ``ramp_ms``; frames
    after the ramp hold ``duck_gain``. Up: the same glide in reverse back to unity. A negative or
    zero frame count returns nothing.
    """
    if n_frames <= 0:
        return []
    steps = max(1.0, ramp_ms / max(1e-9, frame_ms))
    gains: list[float] = []
    start, end = (1.0, duck_gain) if not up else (duck_gain, 1.0)
    for i in range(n_frames):
        frac = min(1.0, i / steps)
        gains.append(start + (end - start) * frac)
    return gains


def _forget_stored_duck(pipeline: Any) -> bool:
    """Undo the volume that versions up to 0.1.14 left in the sound server (issue #187).

    Only a stream at exactly the ducked volume is put back to full. The user's own setting in a
    mixer is something else: even 63 % there, the nearest step, is a different number.
    """
    try:
        sinks = pipeline.iterate_recurse()
        while True:
            step, element = sinks.next()
            if step != Gst.IteratorResult.OK:
                break
            if element.get_factory() is None or element.get_factory().get_name() != "pulsesink":
                continue
            if abs(element.get_property("volume") - DUCK_GAIN) < 0.0002:
                element.set_property("volume", 1.0)
                LOGGER.info("restored the stream volume an interrupted reply had left lowered")
    except Exception:  # noqa: BLE001 - playback matters more than its volume
        LOGGER.debug("could not check the stored stream volume", exc_info=True)
    return False


FEMALE_VOICES = frozenset({
    "ar-SA-ZariyahNeural", "de-DE-KatjaNeural", "en-GB-SoniaNeural", "en-IE-EmilyNeural", "en-IN-NeerjaNeural",
    "en-NG-EzinneNeural", "en-US-AriaNeural", "en-US-JennyNeural", "es-MX-DaliaNeural", "fr-FR-DeniseNeural",
    "ja-JP-NanamiNeural",
})
_GOOGLE_TLD = {"en-US": "com", "en-GB": "co.uk", "en-IE": "ie", "en-IN": "co.in", "en-NG": "com.ng", "es-MX": "com.mx"}
_ESPEAK_LANGUAGE = {"en-US": "en-us", "en-GB": "en-gb", "en-IE": "en-gb", "en-IN": "en-gb", "en-NG": "en-gb",
                    "es-MX": "es-419", "fr-FR": "fr-fr", "de-DE": "de", "ja-JP": "ja", "ar-SA": "ar"}


def log_voice_switch(reason: str, frm: str, to: str) -> None:
    """One ``voice-switch`` line in barge.log whenever she is about to speak with a voice
    other than the one the user chose (vx12, rhY 2026-12-04 "she also switched voices
    suddenly"). Fallbacks stay allowed - they just stop being invisible: the next switch
    is read off the log (reason, from, to) instead of lived through again. Never raises:
    tracing is no reason for speech to fail.
    """
    try:
        from .agent.actionlog import default_path

        path = default_path().with_name("barge.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} voice-switch reason={reason!r} from={frm!r} to={to!r}\n")
    except Exception:  # noqa: BLE001 - tracing must never disturb the conversation
        LOGGER.info("voice-switch: %s -> %s (%s)", frm, to, reason)


def _barge_write(line: str) -> None:
    """One line in barge.log; never raises (tracing is no reason for speech to fail)."""
    try:
        from .agent.actionlog import default_path

        path = default_path().with_name("barge.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:  # noqa: BLE001
        LOGGER.info("%s", line)


def log_voice_server(message: str) -> None:
    """One ``voice-server`` line in barge.log about Maggie's server: starting, healthy, warm,
    exited, restarted (vx19 - the server is supervised now, and the log says so)."""
    _barge_write(f"{time.strftime('%H:%M:%S')} voice-server {message}")


def google_voice_params(voice: str) -> tuple[str, str]:
    """(language, Google domain) for an Edge voice id like "en-IE-EmilyNeural"; ("en", "com") when unknown."""
    locale = "-".join(voice.split("-")[:2])
    language = locale.split("-")[0] if locale else ""
    return (language or "en", _GOOGLE_TLD.get(locale, "com"))


def espeak_voice(voice: str) -> str:
    """eSpeak voice for an Edge voice id: its language, "+f3" for a female voice; "en-us" when unknown.

    A local voice (vx16, "local:maggie"; vx17 every character) falls back to the Edge
    voice its character answers for, so the offline robot matches that character's
    language and gender ("en-gb+f3" for Maggie, plain "en-us" for a US man, and so on).
    """
    if is_local_voice(voice):
        return espeak_voice(local_voice_edge_fallback(voice))
    locale = "-".join(voice.split("-")[:2])
    language = _ESPEAK_LANGUAGE.get(locale, "en-us")
    if voice in FEMALE_VOICES:
        language += "+f3"
    return language


# vx16: a DESIGNED, fully local voice (Maggie). The voice id "local:<name>" asks the host voice
# server (voice-server/, installed by voxa/voiceinstall.py) for speech: same piece/prefetch
# pipeline as edge-tts, same fallbacks when it is down. A local voice is never Microsoft and
# never the network: it synthesizes on this machine from a clip designed from text.
LOCAL_VOICE_PREFIX = "local:"
# The Edge voice the local chain falls back to when the server is down: Aoife's, so the accent
# and gender match Maggie's. The espeak NG fallback then maps from this id unchanged.
LOCAL_VOICE_EDGE_FALLBACK = "en-IE-EmilyNeural"
# Issue #171: the local whole-WAV budget scales with the text. CPU Kokoro synthesizes slower
# than realtime, so the old fixed 2 s failed any real reply; the warm-up already allows 120 s
# for one synthesis, and that allowance is the floor here. A real utterance gets the same floor
# plus a per-character budget for the slower pace, capped so a hung server still fails into the
# ladder within a bounded wait.
LOCAL_VOICE_TIMEOUT_FLOOR = 120.0
LOCAL_VOICE_TIMEOUT_PER_CHAR = 0.5
LOCAL_VOICE_TIMEOUT_MAX = 600.0


def local_voice_timeout(text: str) -> float:
    """The whole-WAV synthesis budget for ``text``: the warm-up allowance plus per-character."""
    return min(LOCAL_VOICE_TIMEOUT_MAX, LOCAL_VOICE_TIMEOUT_FLOOR + LOCAL_VOICE_TIMEOUT_PER_CHAR * len(text))


def is_local_voice(voice: str) -> bool:
    """True for a voice id like "local:maggie" — the designed local voice chain."""
    return (voice or "").startswith(LOCAL_VOICE_PREFIX)


def local_voice_name(voice: str) -> str:
    """"maggie" from "local:maggie"; "maggie" for a bare "local:"."""
    return (voice or "")[len(LOCAL_VOICE_PREFIX) :].strip() or "maggie"


def local_voice_edge_fallback(voice: str) -> str:
    """The Edge voice a local voice answers for when its server is down (vx17).

    Each designed voice falls back to the roster character's own Edge voice, so the
    accent and gender of the ladder match the character picked; Maggie/Aoife keep
    Emily, the vx16 fallback. Unknown local ids fall back to Emily unchanged.
    """
    name = local_voice_name(voice)
    if name in ("maggie", "aoife"):
        return LOCAL_VOICE_EDGE_FALLBACK
    from .ui.avatars import get_avatar

    avatar = get_avatar(name)
    return avatar.voice if avatar is not None else LOCAL_VOICE_EDGE_FALLBACK


def voice_server_url() -> str:
    """The local voice server's base URL; the installer's default, overridable for tests."""
    return (os.environ.get("VOXA_VOICE_SERVER") or f"{default_voice_server_url()}").rstrip("/")


def default_voice_server_url() -> str:
    """The URL the installed launcher answers on (VOXA_VOICE_PORT or 8767)."""
    port = (os.environ.get("VOXA_VOICE_PORT") or "").strip() or "8767"
    return f"http://127.0.0.1:{port}"


def voice_server_health(timeout: float = 0.5) -> dict | None:
    """The GET /health JSON when the local voice server answers, else None."""
    try:
        with urlopen(f"{voice_server_url()}/health", timeout=timeout) as response:  # noqa: S310
            data = json.loads(response.read() or b"{}")
            return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 - down means down
        return None


def voice_server_healthy(timeout: float = 0.5) -> bool:
    """True when the local voice server answers GET /health; window uses it to (re)start it."""
    health = voice_server_health(timeout)
    return bool(health and health.get("ok") is True)


def synthesize_local_voice(text: str, voice: str, timeout: float | None = None) -> bytes:
    """POST {"text", "voice"} to the local voice server; returns the WAV bytes.

    Raises OSError/urllib errors when the server is down, which the caller turns into the
    edge-tts and espeak-ng fallbacks. The speaking rate is the voice's own (the designed
    clip carries its pace); no text leaves this machine. The timeout defaults to the
    length-scaled :func:`local_voice_timeout` budget (issue #171): the fixed 2 s the old
    default gave could not cover a real reply synthesized by CPU Kokoro.
    """
    body = json.dumps({"text": text, "voice": local_voice_name(voice)}).encode("utf-8")
    request = Request(
        f"{voice_server_url()}/synthesize", data=body, headers={"Content-Type": "application/json"}
    )
    if timeout is None:
        timeout = local_voice_timeout(text)
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed localhost port
        audio = response.read()
    if not audio:
        raise RuntimeError("the local voice server returned no audio")
    return audio


def synthesize_local_voice_stream(
    text: str, voice: str, on_chunk, timeout: float = 30.0, should_stop=None
) -> bool:
    """POST /synthesize_stream; call ``on_chunk(pcm_bytes)`` as the server speaks (vx19).

    The reply is one JSON meta line ({"rate","channels","bits":16}) then raw little-endian
    PCM, flushed as Kokoro produces each clause - so the first words are audible seconds
    before the sentence ends. Returns False when the server has no streaming endpoint
    (an older install: the caller keeps the whole-WAV path); raises OSError/urllib errors
    when the server is down.
    """
    body = json.dumps({"text": text, "voice": local_voice_name(voice)}).encode("utf-8")
    request = Request(
        f"{voice_server_url()}/synthesize_stream", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        response = urlopen(request, timeout=timeout)  # noqa: S310 - fixed localhost port
    except urllib_error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    with response:
        meta_line = response.readline(4097)
        if len(meta_line) > 4096:
            raise RuntimeError("the local voice server stream header is too large")
        try:
            meta = json.loads(meta_line)
            rate, channels, bits = int(meta["rate"]), int(meta["channels"]), int(meta["bits"])
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"the local voice server sent a bad stream header: {meta_line!r}") from exc
        if bits != 16:
            raise RuntimeError(f"the local voice server offered {bits}-bit audio")
        if not 8000 <= rate <= 192000 or not 1 <= channels <= 8:
            raise RuntimeError("the local voice server offered an invalid PCM format")
        frame_bytes = channels * 2
        pending = b""
        read1 = getattr(response, "read1", None) or response.read
        while True:
            if should_stop is not None and should_stop():
                break
            chunk = read1(8192)
            if not chunk:
                if pending:
                    raise RuntimeError("the local voice server ended with an incomplete PCM frame")
                break
            pending += chunk
            complete = len(pending) - len(pending) % frame_bytes
            if complete:
                on_chunk({"rate": rate, "channels": channels, "data": pending[:complete]})
                pending = pending[complete:]
    return True


# vdict9 (crhy/voxa#188, release blocker): the Flatpak bundles Kokoro-82M's fp32 ONNX
# graph, the shared voices.bin and every designed voice JSON under /app/share/voxa, so
# EVERY user speaks with a local Kokoro voice from a fresh install - no host install,
# no network, no Microsoft. The fp32 graph is the measured choice: on the test machine
# (2026-12-19) int8 ran at RTF ~1.2 on CPU while fp32 ran at RTF ~0.25, and both were
# word-perfect, so int8's size saving would have cost real-time speech (see the
# voxa-kokoro module's comment in io.github.crhy.voxa.yml). The host voice-server
# (voiceinstall.py) remains only for the heavy engines (Chatterbox / Qwen3-TTS designs)
# that the bundle is too big for.
BUNDLED_MODEL_DIR = "/app/share/voxa/models/kokoro"
BUNDLED_VOICE_DIR = "/app/share/voxa/voices"

_KOKORO_CACHE: dict[tuple[str, str, str], object] = {}


def _host_voice_bundle() -> Path:
    return Path(os.path.expanduser("~")) / ".local" / "share" / "voxa" / "voice-server"


def _first_existing_file(*candidates: str) -> Path | None:
    for candidate in candidates:
        if candidate:
            path = Path(candidate)
            if path.is_file():
                return path
    return None


def kokoro_model_path() -> Path | None:
    """The Kokoro-82M ONNX graph that is installed here: env override, then the host
    voice-server bundle, then the Flatpak's own copy (vdict9). None when nowhere."""
    return _first_existing_file(
        os.environ.get("VOXA_KOKORO_MODEL", ""),
        str(_host_voice_bundle() / "models" / "kokoro" / "model.onnx"),
        f"{BUNDLED_MODEL_DIR}/model.onnx",
    )


def kokoro_voices_path() -> Path | None:
    """The shared Kokoro embedding archive (voices.bin), same search order as the model."""
    return _first_existing_file(
        os.environ.get("VOXA_KOKORO_VOICES", ""),
        str(_host_voice_bundle() / "models" / "kokoro" / "voices.bin"),
        f"{BUNDLED_MODEL_DIR}/voices.bin",
    )


def designed_voice_meta(voice: str) -> dict:
    """The designed voice's provenance JSON: env clips dir, then the host bundle, then
    the Flatpak's bundled copy (vdict9). {} when the voice has no design file here."""
    for directory in (
        os.environ.get("VOXA_VOICE_CLIPS", ""),
        str(_host_voice_bundle() / "voices"),
        BUNDLED_VOICE_DIR,
    ):
        if not directory:
            continue
        meta_path = Path(directory) / f"{voice}.json"
        if meta_path.is_file():
            with contextlib.suppress(ValueError, OSError):
                loaded = json.loads(meta_path.read_text())
                if isinstance(loaded, dict):
                    return loaded
    return {}


def bundled_kokoro_voice(voice: str) -> bool:
    """True when this voice's designed Kokoro blend can be spoken from the weights that
    are installed on this machine (vdict9: the Flatpak bundle or a host install)."""
    if not designed_voice_meta(local_voice_name(voice)).get("blend"):
        return False
    return kokoro_model_path() is not None and kokoro_voices_path() is not None


def voice_sample_path(voice: str) -> Path | None:
    """The pre-rendered sample clip of a designed voice (vdict9 step 3: the Play-sample
    button), searched where the voice's design files live: the env clips dir, the host
    voice-server bundle, the Flatpak's bundled copy, then a dev checkout's
    voice-server/voices. None when no clip is installed here."""
    name = local_voice_name(voice)
    if not name:
        return None
    clips_dir = os.environ.get("VOXA_VOICE_CLIPS", "").strip()
    repo_voices = Path(__file__).resolve().parents[1] / "voice-server" / "voices"
    return _first_existing_file(
        f"{clips_dir}/{name}.wav" if clips_dir else "",
        str(_host_voice_bundle() / "voices" / f"{name}.wav"),
        f"{BUNDLED_VOICE_DIR}/{name}.wav",
        str(repo_voices / f"{name}.wav"),
    )


_SAMPLE_PIPELINES: list[Any] = []


def _on_sample_bus_message(_bus, message, pipeline) -> bool:
    if Gst is None:
        return False
    if message.type in (Gst.MessageType.EOS, Gst.MessageType.ERROR):
        pipeline.set_state(Gst.State.NULL)
    return True


def play_sample_file(path: str | Path, rate: int = DEFAULT_TTS_RATE) -> bool:
    """Play one pre-rendered voice sample through the app's output (vdict9 step 3).

    The previous sample is torn down, so only one plays at a time; VOXA_AUDIO_SINK
    redirects it like every other speech path, which is how the tests hear it. False
    when the clip is missing or GStreamer is unavailable - the caller toasts."""
    path = Path(path)
    return path.is_file() and play_wav(path.read_bytes(), rate)


def play_wav(wav: bytes, rate: int = DEFAULT_TTS_RATE) -> bool:
    """Play a WAV file from memory, in the place of the one before."""
    try:
        _ensure_gstreamer()
    except Exception:  # noqa: BLE001 - no GStreamer here means no sample playback
        return False
    try:
        for old in _SAMPLE_PIPELINES:
            old.set_state(Gst.State.NULL)
        _SAMPLE_PIPELINES.clear()
        audio = speechrate.paced_wav(wav, rate)
        pipeline = Gst.parse_launch(
            f"appsrc name=sample ! wavparse ! audioconvert ! {_audio_sink_tail()}"
        )
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", _on_sample_bus_message, pipeline)
        _SAMPLE_PIPELINES.append(pipeline)
        pipeline.set_state(Gst.State.PLAYING)
        source = pipeline.get_by_name("sample")
        source.emit("push-buffer", Gst.Buffer.new_wrapped(audio))
        return source.emit("end-of-stream") == Gst.FlowReturn.OK
    except Exception:  # noqa: BLE001 - a bad uri or a missing element means no playback
        return False


def _kokoro_onnx_provider() -> str:
    """vdict9 step 5: Kokoro rides the graphics card ONLY when the GPU plan gives the
    voice a card after Whisper and the brain; otherwise, and on a CPU-only runtime,
    it stays on the processor (the measured laptop RTF said int8 on CPU is no slower)."""
    card = ""
    if _GPU_ENV_PROVIDER is not None:
        try:
            card = (_GPU_ENV_PROVIDER() or {}).get("CUDA_VISIBLE_DEVICES") or ""
        except Exception:  # noqa: BLE001 - a broken probe must never break speech
            card = ""
    if not card or card.strip().lower() == "cpu":
        return "CPUExecutionProvider"
    try:
        import onnxruntime

        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            return "CUDAExecutionProvider"
    except Exception:  # noqa: BLE001 - no onnxruntime here means the CPU path
        pass
    return "CPUExecutionProvider"


def _kokoro_instance(model: Path, voices_bin: Path):
    """The cached Kokoro session: the model is loaded once per process, so the FIRST
    reply does not pay the load and every later piece is warm (vx28's promise)."""
    import kokoro_onnx

    provider = _kokoro_onnx_provider()
    key = (str(model), str(voices_bin), provider)
    instance = _KOKORO_CACHE.get(key)
    if instance is None:
        previous = os.environ.get("ONNX_PROVIDER")
        os.environ["ONNX_PROVIDER"] = provider
        try:
            instance = kokoro_onnx.Kokoro(str(model), str(voices_bin))
        finally:
            if previous is None:
                os.environ.pop("ONNX_PROVIDER", None)
            else:
                os.environ["ONNX_PROVIDER"] = previous
        _KOKORO_CACHE[key] = instance
    return instance


def _kokoro_paths(voice: str) -> tuple[Path | None, Path | None, dict]:
    """(model.onnx, voices.bin, provenance JSON) of the installed Kokoro blend, or
    None entries when a piece of it is not on this machine (vdict9 search order)."""
    return kokoro_model_path(), kokoro_voices_path(), designed_voice_meta(voice)


def in_process_kokoro_chunks(text: str, voice: str, on_chunk, rate: int = DEFAULT_TTS_RATE) -> bool:
    """Speak a designed Kokoro voice in THIS process (vdict9: the primary local path).

    The Flatpak bundles the weights, so this needs no host install and no network; the
    session is cached per process, and the same tapped pipeline carries the audio. False
    when the weights, the design file or the runtime are not here (the caller's ladder
    continues with the host voice server, then Emily).
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - the runtime is bundled with the app
        return False
    model, voices_bin, meta = _kokoro_paths(local_voice_name(voice))
    weights = dict(meta.get("blend") or {})
    if model is None or voices_bin is None or not weights:
        return False
    try:
        embeddings = np.load(voices_bin)
        parts, total = [], float(sum(weights.values())) or 1.0
        for name in weights:
            parts.append(np.asarray(embeddings[name], dtype=np.float32))
        style = None
        for (_name, weight, part) in zip(weights, weights.values(), parts, strict=True):
            piece = part * (weight / total)
            style = piece if style is None else style + piece
        kokoro = _kokoro_instance(model, voices_bin)

        async def _stream() -> None:
            async for audio, sample_rate in kokoro.create_stream(
                text, voice=style, speed=speechrate.speed(rate), lang=str(meta.get("lang", "en-us"))
            ):
                on_chunk({"rate": sample_rate, "channels": 1,
                          "data": (audio * 32767).astype("int16").tobytes()})

        asyncio.run(_stream())
    except Exception:  # noqa: BLE001 - weights, npz, ONNX: anything here means "not this path"
        LOGGER.info("in-process Kokoro could not speak", exc_info=True)
        return False
    return True


def voice_server_command() -> list[str] | None:
    """The command that starts Maggie's local voice server (vx16), or None when not installed.

    $VOXA_VOICE_SERVER_BIN overrides the search; the default is voiceinstall.py's host folder.
    The server picks cuda when a card has room for the voice's measured need (628 MiB peak plus
    headroom) and the CPU otherwise — it never touches Strata's server beyond sharing the machine.
    """
    from voxa.agent.host import run

    override = os.environ.get("VOXA_VOICE_SERVER_BIN", "").strip()
    home = os.path.expanduser("~")
    candidates = [override] if override else [
        f"{home}/.local/share/voxa/voice-server/run-voice-server.sh",
    ]
    for path in candidates:
        try:
            found = run(["test", "-x", path], timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            found = False
        if found:
            return [path]
    return None


# Issue #171: the readiness wait is bounded. A restarting server used to look like a hang:
# the full 300 s patience was awaited in silence before the ladder ran. This is long enough
# for a warm restart's /health to answer; when the patience runs out a ``voice starting``
# status is logged and the caller takes the announced ladder while the supervisor keeps
# bringing the server up.
VOICE_SERVER_READY_PATIENCE = 15.0


class VoiceServerSupervisor:
    """vx19: keep Maggie's host voice server UP - never one lazy attempt per process.

    Voxa starts it when the chosen voice is local (window start, a Preferences pick, the
    first reply), checks ``GET /health`` every ``interval`` seconds, and restarts the
    process on exit or hang with backoff. A warm-up synthesis follows every start, so the
    first sentence is not the model load. While it is starting or restarting the LOCAL
    voice is kept: :meth:`ready_or_exhausted` queues the current sentence while the server
    starts, up to a bounded patience (issue #171: never a silent 300 s wait - when the
    patience runs out a ``voice starting`` status is logged). The ladder - in-process
    Kokoro, then Emily - is allowed only when the launcher gives up entirely
    (``max_starts`` starts without one healthy answer) or the patience runs out first, and
    the reason is logged. Everything the supervisor does is a ``voice-server`` line in
    barge.log.
    """

    def __init__(self, *, interval: float = 5.0, start_deadline: float = 120.0,
                 max_starts: int = 3, backoff_floor: float = 1.0) -> None:
        self.interval = interval
        self.start_deadline = start_deadline
        self.max_starts = max_starts
        self.backoff_floor = backoff_floor
        self._lock = threading.Lock()
        self._watcher: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._spawned_at = 0.0
        self._starts_without_health = 0
        self._backoff_step = 0
        self._health_logged = False
        self._no_launcher_logged = False
        self._unhealthy_checks = 0

    # ---------------------------------------------------------------- state for callers

    def active(self) -> bool:
        """True when a launcher exists AND the configured URL is the one it answers on.

        An explicit ``VOXA_VOICE_SERVER`` pointing somewhere else is an EXTERNAL server:
        nothing may be spawned for it, and down is down (the vx12/vx16 ladder answers).
        """
        if voice_server_command() is None:
            return False
        return voice_server_url() == default_voice_server_url()

    def ensure(self) -> None:
        """Start watching (once per process); starts the server when it is down."""
        if not self.active():
            return
        with self._lock:
            if self._watcher is not None and self._watcher.is_alive():
                return
            self._watcher = threading.Thread(target=self._watch, name="voice-server-watch", daemon=True)
            self._watcher.start()

    def healthy(self) -> bool:
        return voice_server_healthy(timeout=2.0)

    def server_running(self) -> bool:
        """Cheap process-alive check: True while the supervisor's own voice server lives.

        Never touches the network, so it is safe on a reply's hot path; the stage
        journal asks it for the cold/warm report field. An EXTERNAL server has no
        process here and reads False - that is what this field reports.
        """
        proc = self._proc
        return proc is not None and proc.poll() is None

    def exhausted(self) -> bool:
        return self._starts_without_health >= self.max_starts

    def ready_or_exhausted(self, cancel_event: threading.Event | None = None,
                           patience: float = VOICE_SERVER_READY_PATIENCE) -> bool:
        """True when the server answers /health; waits while it is starting or restarting.

        Never False while a start is still in flight within the patience ("never switch away
        from Maggie, never wait" is resolved by the queue, not by a voice switch): the caller
        speaks local until this says False, which means the launcher gave up or the bounded
        patience ran out. Issue #171: the wait is no longer a silent 300 s - when the
        patience runs out without an answer a ``voice starting`` status is logged and False
        is returned, so the caller takes the announced ladder while the supervisor keeps
        restarting the server.
        """
        deadline = time.monotonic() + patience
        while True:
            if self.healthy():
                return True
            if cancel_event is not None and cancel_event.is_set():
                return False
            if self.exhausted() and not self._spawning():
                return False
            if time.monotonic() >= deadline:
                log_voice_server(
                    f"voice starting: /health did not answer within {patience:.0f}s; "
                    "the ladder speaks this piece"
                )
                return False
            time.sleep(0.25)

    def _spawning(self) -> bool:
        proc = self._proc
        return (proc is not None and proc.poll() is None
                and time.monotonic() - self._spawned_at < self.start_deadline)

    # ---------------------------------------------------------------- the watcher

    def _watch(self) -> None:
        log_voice_server("watching")
        while True:
            health = voice_server_health(timeout=2.0)
            if health is not None and health.get("ok") is True:
                self._unhealthy_checks = 0
                if not self._health_logged:
                    self._health_logged = True
                    self._starts_without_health = 0
                    self._backoff_step = 0
                    voices = ",".join(health.get("voices") or []) or "?"
                    log_voice_server(f"healthy device={health.get('device', '?')} voices={voices}")
                    self._warm_up()
                time.sleep(self.interval)
                continue
            self._unhealthy_checks += 1
            if not self._restart_if_dead_or_hung():
                time.sleep(self.interval)
                continue

    def _restart_if_dead_or_hung(self) -> bool:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            if self._spawning():
                return False  # still loading the model: give it the rest of its deadline
            if self._unhealthy_checks < 2:
                return False  # one missed health check may be a stall, not a hang
            log_voice_server("hung: /health stopped answering, restarting")
            self._terminate(proc)
        elif proc is not None:
            log_voice_server(f"exited code={proc.returncode}, restarting")
        if self._backoff_step:
            delay = min(60.0, self.backoff_floor * (2 ** (self._backoff_step - 1)))
            log_voice_server(f"restart-in {delay:.0f}s attempt={self._starts_without_health + 1}")
            time.sleep(delay)
        command = voice_server_command()
        if command is None:
            if not self._no_launcher_logged:
                self._no_launcher_logged = True
                log_voice_server("not installed: no launcher to start")
            return False
        from voxa.agent.host import host_command

        gpu_env = _GPU_ENV_PROVIDER() if _GPU_ENV_PROVIDER is not None else None
        if gpu_env:
            # flatpak-spawn --host starts the host program with the host's own
            # environment, so the card variables are named on the command line
            # with env as well (server.py's _host_command does the same).
            command = ["env", *[f"{name}={value}" for name, value in gpu_env.items()], *command]

        try:
            self._proc = subprocess.Popen(  # noqa: S603 - validated launcher path
                host_command(command),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            self._proc = None
            self._starts_without_health += 1
            self._backoff_step += 1
            log_voice_server(f"could not start: {exc}")
            return False
        self._spawned_at = time.monotonic()
        self._starts_without_health += 1
        self._backoff_step += 1
        self._health_logged = False
        self._unhealthy_checks = 0
        log_voice_server(f"started pid={self._proc.pid} attempt={self._starts_without_health}")
        return False

    def _terminate(self, proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            with contextlib.suppress(OSError):
                proc.kill()
        self._proc = None

    def _warm_up(self) -> None:
        """One synthesis right after a start: the model load is not the user's first word."""

        def worker() -> None:
            started = time.monotonic()
            try:
                synthesize_local_voice("Warming up.", "local:maggie", timeout=120.0)
                log_voice_server(f"warm t={time.monotonic() - started:.1f}s")
            except Exception as exc:  # noqa: BLE001 - warm-up is a courtesy, not speech
                log_voice_server(f"warm failed: {exc}")

        threading.Thread(target=worker, name="voice-server-warm", daemon=True).start()


_SUPERVISOR: VoiceServerSupervisor | None = None

# Task vx32: the window steers Maggie's voice server onto the chosen card. The
# provider is asked at every start, so a choice made in Preferences or by voice
# reaches the next start without restarting Voxa; None means "no steering".
_GPU_ENV_PROVIDER: Any = None


def set_gpu_env_provider(provider) -> None:
    """Register the callable that names the card the voice server starts on."""
    global _GPU_ENV_PROVIDER
    _GPU_ENV_PROVIDER = provider


def default_supervisor() -> VoiceServerSupervisor:
    global _SUPERVISOR
    if _SUPERVISOR is None:
        _SUPERVISOR = VoiceServerSupervisor()
    return _SUPERVISOR


def local_voice_installed() -> bool:
    """True when a local voice can speak on this machine (vdict9: the Flatpak bundles
    Kokoro, so every designed local voice is installed out of the box; a host voice-server
    bundle still counts, for the heavy engines and for source installs)."""
    if kokoro_model_path() is not None and kokoro_voices_path() is not None:
        return True
    return voice_server_command() is not None


def _warm_bundled_kokoro(voice: str) -> None:
    """Load the bundled Kokoro session in the background so the first reply does not pay
    the model load (vx28's promise, now for the in-process path vdict9 made primary)."""

    def worker() -> None:
        try:
            in_process_kokoro_chunks("Warming up.", voice, lambda _chunk: None)
        except Exception:  # noqa: BLE001 - a warm-up failure must never break anything
            LOGGER.debug("bundled Kokoro warm-up failed", exc_info=True)

    threading.Thread(target=worker, name="kokoro-warmup", daemon=True).start()


def ensure_local_voice_server(voice: str) -> str:
    """Make the chosen local voice speakable (vdict9: the bundled Kokoro blend is the
    primary local path; the host voice server is supervised only for the heavy engines).

    Returns the voice to speak with, so a window can ask inline. The one-attempt-per-process
    rule is gone: a supervisor keeps the server up (health check, restart with backoff,
    warm-up after every start) and speech keeps the local voice while the server is starting
    (bounded by ``VOICE_SERVER_READY_PATIENCE``; past it the announced ladder speaks,
    issue #171).
    """
    if is_local_voice(voice):
        if bundled_kokoro_voice(voice):
            _warm_bundled_kokoro(voice)
        else:
            default_supervisor().ensure()
    return voice

# Speech engines may pronounce Markdown emphasis and list markers as
# "asterisk", and may read emoji names out loud ("smiling face with smiling
# eyes").  Leave the displayed reply untouched, but remove emoji and Markdown
# at the common speech boundary so streamed, prepared, and fallback voices
# all receive the same speakable text.  An optional backslash removes the
# Markdown escape along with the mark rather than making Voxa say "backslash".
_ASTERISK_MARKS = re.compile(r"\\?[*∗＊]")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_CODE = re.compile(r"`+")
# vf04: Markdown emphasis is removed as a PAIR, never by stripping every _ and
# ~: "snake_case" must survive intact. U+2217 (∗, ASTERISK OPERATOR) is back in
# _ASTERISK_MARKS (vf02 dropped it). A leading ~ before a number ("~5 minutes")
# is how models write "about": keep the meaning instead of dropping the tilde.
_MD_UNDERSCORE = re.compile(r"(?<![\w~])(_{1,2})(?=\S)(.*?)(?<=\S)\1(?![\w~])", re.DOTALL)
_MD_STRIKE = re.compile(r"~~(?=\S)(.*?)(?<=\S)~~", re.DOTALL)
_MD_APPROX = re.compile(r"(?<![\w~])~(?=\d)")
_MD_HEADING = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_MD_BLOCKQUOTE = re.compile(r"(?m)^[ \t]*>[ \t]?")
_MD_BULLET = re.compile(r"(?m)^[ \t]*[-+][ \t]+")

# vx10: a reply that cites its own source ("... of children.” (SpacedFacts1226.md:15), but ...")
# reads that tag out and, worse, edge-tts turns the surrounding markup and the blank lines between
# sentences into long low-level pauses inside a single piece. A "(File.ext:NN)" tag is a citation,
# not words to speak: strip it (the reply shown on screen keeps it). Blank lines and the stray
# quote marks that models put around a cited sentence are removed too, so one sentence is spoken as
# one short clause with no internal gap.
_SOURCE_TAG = re.compile(r"\(\s*[\w./-]*\.\w{1,6}\s*:\s*\d+(?:[-,]\s*\d+)*\s*\)")
_BLANK_LINES = re.compile(r"\n[ \t]*(?:\n[ \t]*)+")
# Double quotes (curly or straight) and guillemets wrap a cited sentence; edge-tts reads them as a
# quoted clause and adds a pause around it. An apostrophe, curly (’) or straight ('), is part of a
# contraction and is left alone.
_STRAY_QUOTES = re.compile(r"[“”„‟«»\"]")
# Emoji, pictographs, dingbats, variation selectors and the zero-width joiner
# that stitches multi-codepoint emoji together. No ASCII and no ordinary
# punctuation falls in these ranges, so only real emoji are removed.
_EMOJI = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"  # regional indicators / flags
    "\U0001F300-\U0001FAFF"  # pictographs, emoticons, symbols & pictographs extended
    "\U00002600-\U000027BF"  # misc symbols and dingbats
    "\U00002B00-\U00002BFF"  # arrows/squares block
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U000020E3"  # combining enclosing keycap
    "\U0000200D"  # zero-width joiner
    "]+"
)


def _speakable_text(text: str) -> str:
    text = _EMOJI.sub(" ", text)
    # Emoji removal can leave a double space where the pictograph sat; collapse
    # it now, before the Markdown passes create their own spacing, so a removed
    # emoji never makes TTS pause and the escaped-mark test's spacing is kept.
    text = re.sub(r" {2,}", " ", text)
    # vx10: a "(File.ext:NN)" source tag is a citation, not words; and the blank lines a model
    # puts between sentences become a long low-level pause inside one edge-tts piece. Drop the
    # tag (the reply shown on screen keeps it) and collapse blank lines to a single newline, so
    # the Markdown heading/quote/bullet passes below still see their line starts.
    text = _SOURCE_TAG.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = _BLANK_LINES.sub("\n", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_HEADING.sub("", text)
    text = _MD_BLOCKQUOTE.sub("", text)
    text = _MD_BULLET.sub("", text)
    text = _MD_CODE.sub("", text)
    text = _ASTERISK_MARKS.sub("", text)
    text = _MD_UNDERSCORE.sub(r"\2", text)
    text = _MD_STRIKE.sub(r"\1", text)
    text = _MD_APPROX.sub("about ", text)
    # Tildes left over are still markup ("reply: ~~ emoji" must clean to "");
    # underscores stay, because snake_case identifiers are real words.
    text = text.replace("~", "")
    # vf02/vf04: bare heading sigils and table pipes are still markup, even when
    # a model writes them without the canonical spaces.
    text = re.sub(r"(?<![\w])#(?=\w)", "", text)
    text = text.replace("|", " ")
    # vx10: quote marks around a cited sentence make edge-tts speak a quoted clause and pause
    # around it; remove them (an apostrophe, curly or straight, stays). A lone newline is a
    # line wrap, not a pause: speak it as a single space.
    text = _STRAY_QUOTES.sub("", text)
    text = text.replace("\n", " ")
    # vx19: the flawless pass - "Super Bowl LIX", "2 p.m.", "3.5%" become words a
    # voice can say, for every voice (local and cloud alike).
    return normalize_for_speech(text.strip())


def is_speakable(text: str) -> bool:
    """True when a piece has words to say once markup, emoji, source tags and blank lines go.

    False for a chunk that is only punctuation, a citation or an emoji (vx10): such a piece is
    skipped and never handed to the voice, where it would only add a silent beat.
    """
    cleaned = _speakable_text(text)
    return any(unicodedata.category(c) in ("Ll", "Lu", "Lt", "Lo", "Nd") for c in cleaned)


def pop_next_speakable(queue: list) -> str:
    """Pop and return the first speakable piece from ``queue``; drop chunks with nothing to say.

    vx10: the early-speech pump speaks one piece at a time (never the whole joined queue) and
    skips a chunk of only punctuation, a citation or an emoji so it is never sent to the voice.
    """
    while queue:
        piece = queue.pop(0)
        if is_speakable(piece):
            return piece
    return ""


def _download_google_voice(text: str, path: str, lang: str = "en", tld: str = "com") -> None:
    """Download natural MP3 speech without pulling in gTTS's conflicting CLI dependencies."""
    chunks = textwrap.wrap(text, width=180, break_long_words=True, replace_whitespace=True)
    if not chunks:
        raise RuntimeError("No text was provided for speech")
    headers = {"User-Agent": "Mozilla/5.0"}
    with open(path, "wb") as audio:
        for chunk in chunks:
            query = urlencode({"ie": "UTF-8", "client": "tw-ob", "tl": lang, "q": chunk})
            request = Request(f"https://translate.google.{tld}/translate_tts?{query}", headers=headers)
            with urlopen(request, timeout=10) as response:  # noqa: S310 - fixed HTTPS host
                audio.write(response.read())


def _word_timing_option() -> dict:
    """Ask Edge TTS for per-WORD timings. Newer versions send only sentence timings unless asked, which left
    the face without the word times its lip sync is built on."""
    try:
        import inspect

        if edge_tts is not None and "boundary" in inspect.signature(edge_tts.Communicate.__init__).parameters:
            return {"boundary": "WordBoundary"}
    except (TypeError, ValueError):
        pass
    return {}


_WORD_TIMING = _word_timing_option()


def _run_quietly(coro):
    """Run *coro* on a fresh event loop, closing async generators before the loop is closed."""
    loop = asyncio.new_event_loop()
    try:
        try:
            value = loop.run_until_complete(coro)
        except BaseException:
            loop.run_until_complete(loop.shutdown_asyncgens())
            raise
        loop.run_until_complete(loop.shutdown_asyncgens())
        return value
    finally:
        loop.close()


async def _next_stream_message(stream, total_deadline: float):
    """One message from an Edge TTS stream, bounded by the idle and total timeouts (#171).

    ``async for`` on a stalled socket awaited forever: the retry ladder never ran and the
    reply was silence. Here each message waits at most ``NATURAL_STREAM_IDLE_TIMEOUT`` and
    the whole utterance at most ``NATURAL_STREAM_TOTAL_TIMEOUT`` from its start; a stall
    raises ``TimeoutError``, which the callers already treat as a failed attempt and fall
    through to the announced fallback. ``StopAsyncIteration`` passes through unchanged.
    """
    remaining = total_deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("The speech stream used its whole time budget.")
    try:
        return await asyncio.wait_for(stream.__anext__(), timeout=min(NATURAL_STREAM_IDLE_TIMEOUT, remaining))
    except TimeoutError as exc:
        raise TimeoutError("The speech service stopped answering mid-stream.") from exc


def _ui_once(callback, *args) -> None:
    """Run ``callback`` once on the GTK thread at default priority.

    Idle priority is not enough: a window that is animating can keep idle callbacks waiting, which delayed
    the start of speech and the Speaking/Ready captions.
    """

    def run() -> bool:
        callback(*args)
        return False

    if GLib is None:
        # GLib is loaded lazily with GStreamer; a path that has not touched GStreamer yet (fetching the voice
        # to a file) must not find it missing.
        _ensure_gstreamer()
    GLib.idle_add(run, priority=GLib.PRIORITY_DEFAULT)


def _ensure_gstreamer() -> Any:
    global Gst, GLib
    if Gst is None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import GLib as _GLib
        from gi.repository import Gst as _Gst

        _Gst.init(None)
        Gst = _Gst
        GLib = _GLib
    return Gst


def _audio_sink_spec() -> str:
    """The configured output sink, e.g. ``file:/tmp/x.wav``, or "" for the user's default output."""
    return os.environ.get("VOXA_AUDIO_SINK", "").strip()


def _audio_sink_tail() -> str:
    """The GStreamer elements that render speech.

    Normally ``autoaudiosink`` (the user's default output device). With
    ``VOXA_AUDIO_SINK=file:<path>`` the decoded speech is written to that file
    instead of the speakers, which proves the whole speaking chain
    (edge-tts -> decodebin -> ... -> sink) with no sound card and no microphone.
    """
    spec = _audio_sink_spec()
    if spec.startswith("file:"):
        path = spec[len("file:") :].strip()
        if path:
            # named "sink" like the live path: the render tap and the vx19 audio-start probe
            # attach in front of / onto the sink whichever output this machine uses.
            # async=false: a filesink that waits for its first buffer to finish the
            # state change (this machine's default) leaves the pipeline in PAUSED.
            return f'wavenc ! filesink name=sink async=false location="{path}"'
    return "autoaudiosink"


def _sink_latency_seconds(pipeline: Any) -> float | None:
    """The pipeline's reported minimum latency in seconds, for the ESTIMATED playback
    mark only - never a delivery claim. ``None`` when it will not answer (the same
    ``Gst.Query.new_latency`` path :class:`voxa.timeline.GstSinkClock` uses, without
    its fallback: an unmarked ``sink_playback`` stage is honest, a fabricated one is not).
    """
    if Gst is None:
        return None
    try:
        query = Gst.Query.new_latency()
        if not pipeline.query(query):
            return None
        _live, minimum, maximum = query.parse_latency()
    except Exception:  # noqa: BLE001 - a pipeline that will not answer is not fatal
        return None
    value = minimum if minimum and minimum > 0 else maximum
    if not value or value <= 0 or not (0 < value < (1 << 63)):
        return None
    return value / 1_000_000_000.0


def _file_sink_path() -> str:
    """The WAV path VOXA_AUDIO_SINK=file:<path> asks the speech pipeline to write.

    Empty when unset, in which case the pipeline uses the user's default output
    (autoaudiosink). Only the streaming path honours it; normal use leaves the
    sink at autoaudiosink.
    """
    sink = (os.environ.get("VOXA_AUDIO_SINK") or "").strip()
    if sink.startswith("file:") and len(sink) > len("file:"):
        return sink[len("file:"):]
    return ""


class Prepared:
    """One utterance whose audio is being (or has been) fetched ahead of time."""

    def __init__(self, text: str, rate: int, voice: str) -> None:
        self.text, self.rate, self.voice = text, rate, voice
        self.path = ""
        self.words: list = []
        self.error = ""
        self.extra = None  # whatever on_ready attached (the neural face's frame buffer)
        self.ready = threading.Event()
        self.cancelled = threading.Event()

    def discard(self) -> None:
        """Not going to be played: stop fetching and remove the file."""
        self.cancelled.set()
        if self.path:
            with contextlib.suppress(OSError):
                os.unlink(self.path)


def pilot_wav_bytes(seconds: float = 0.35) -> bytes:
    """Task v11d: the deterministic 300 Hz..3.4 kHz calibration chirp as 16-bit mono WAV.

    A known chirp is the only way to measure the map-vs-microphone travel on the live
    microphone before any reply exists: its matched-filter gain is its time-bandwidth
    product, so a few hundred milliseconds resolve a travel that is only a few percent of
    the captured energy (the v11d probe measured it to 0.3 ms where seconds of speech
    content did not resolve it at all). It is deterministic so the capture side can verify
    it if it ever wants to, and tapered so it never clicks the speaker."""
    import io
    import math
    import struct
    import wave

    rate = 16000
    n = int(seconds * rate)
    f0, f1 = 300.0, 3400.0
    k = (f1 - f0) / seconds
    samples = []
    for i in range(n):
        t = i / rate
        edge = min(1.0, t / 0.01, max(0.0, (seconds - t) / 0.01))
        phase = 2.0 * math.pi * (f0 * t + 0.5 * k * t * t)
        samples.append(int(0.25 * edge * math.sin(phase) * 32767.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


class SpeechService:
    """Stream natural speech, with optional online and eSpeak NG fallbacks."""

    def __init__(
        self,
        *,
        allow_online_fallback: bool = True,
        allow_offline_fallback: bool = True,
        stream_tag: str | None = None,
    ) -> None:
        self.allow_online_fallback = allow_online_fallback
        self.allow_offline_fallback = allow_offline_fallback
        #: Marks this player's stream in the sound server. Voxa leaves it None; VoxaTest passes
        #: "voxatest" so Voxa's echo reference can exclude the test voice (voxa/reference.py).
        self.stream_tag = stream_tag or None
        self.stream_tag_applied: dict[str, bool] = {}
        self.pipeline: Any | None = None
        self.appsrc: Any | None = None
        self.temp_path: str | None = None
        self.cancel_event = threading.Event()
        self._on_started = None
        self._on_done = None
        self._on_error = None
        self._on_words = None
        self._started_at = None
        self._started_emitted = False
        self._finished = False
        self._before_play = None
        self._voice = ""
        # Roadmap task 1: the render timeline (voxa/timeline.py) that records what this service hands
        # the speakers. None means no tap: playback is unchanged and the capture path keeps using the
        # monitor it has always used.
        self.render_timeline: Any | None = None
        # What the last tap attempt did ({"attached": bool, "error": ...}), for the log and the tests.
        self.tap: dict[str, Any] = {}
        self._generation: str | None = None
        self._generation_counter = 0
        # Roadmap task 8: True while this service's OWN stream is ducked for a suspect overlap.
        self._ducked = False
        self._playbin_volume: Any | None = None
        # Task vxr1 (issue #72): the echo pilot's own pipeline while its chirp is still playing.
        # A reply that starts cancels it (stop() -> _cancel_pilot) so the reply always gets the
        # output; a stuck pilot never outlives the conversation the way rc4's did.
        self._pilot_pipeline: Any | None = None
        # Task vspeed1 (issue #69): persistent per-service hooks for the turn's stage journal.
        # ``audio_start_at`` is reset by every speak() call, so a multi-piece reply needs these
        # instead: on_first_pcm(delivery_ts, estimated_playback_ts) fires once per playback at
        # the sink probe's first buffer; on_delivery_gap(gap_seconds) fires for every stall.
        self.on_first_pcm: Callable[[float, float | None], None] | None = None
        self.on_delivery_gap: Callable[[float], None] | None = None
        # vdict9 (#171): fires once when a streaming voice goes quiet mid-piece for more
        # than STREAM_STALL_FALLBACK_SECONDS. The window hands the REST of the reply to
        # the local voice; the piece being played finishes what arrived.
        self.on_stream_stall: Callable[[], None] | None = None

    def attach_render_timeline(self, timeline: Any | None) -> None:
        """Give this service the render timeline to submit its own playback to (roadmap task 1)."""
        self.render_timeline = timeline

    def _open_generation(self, path: str) -> str | None:
        """One generation per utterance: the id every sample of this playback is filed under.

        A generation is what a cancel refers to. Without it, samples still queued in the sink after a
        stop would be treated as heard, and the reference would keep cancelling audio that never left
        the speakers.
        """
        timeline = self.render_timeline
        if timeline is None:
            return None
        self._generation_counter += 1
        generation = f"tts-{self._generation_counter}-{time.monotonic():.3f}"
        timeline.open(generation, path)
        self._generation = generation
        return generation

    def _attach_reference_tap(self, pipeline: Any, path: str) -> None:
        """Record the PCM this playback hands the speakers, immediately before the sink.

        The tap is a tee in front of the sink: it sees the decoded audio after mixing, gain and
        ducking, which is the only thing that can be an echo. Encoded bytes at the appsrc, the text,
        and the face animation's clock are all the wrong place to measure from. A failure here is
        logged and carried in :attr:`tap`; it never stops speech, because the capture path falls back
        to the monitor when the timeline has nothing in it.
        """
        timeline = self.render_timeline
        if timeline is None or pipeline is None:
            self.tap = {"attached": False, "error": "no render timeline"}
            return
        from .timeline import GstSinkClock, attach_render_tap

        sink_element = None
        if _audio_sink_spec().startswith("file:"):
            # VOXA_AUDIO_SINK=file appends wavenc to the tail: tapping the encoded
            # bytes is useless AND unlinkable (wavenc speaks x-wav, the tap branch
            # wants raw). Feed the tee the PCM one stage earlier, like the live
            # autoaudiosink chain always does.
            sink_element = pipeline.get_by_name("voxa_volume")
        try:
            self.tap = attach_render_tap(
                pipeline, timeline, self._generation or path, path, Gst,
                sink_element=sink_element,
                sink_clock=GstSinkClock(pipeline, timeline.sample_rate))
        except Exception as exc:  # noqa: BLE001 - multimedia boundary
            self.tap = {"attached": False, "error": str(exc)}
        if not self.tap.get("attached"):
            LOGGER.info("render tap unavailable for %s: %s", path, self.tap.get("error"))

    PILOT_SECONDS = 0.35
    # Task vxr1 (issue #72): the pilot's bus wait is a TIMEOUT duration of this many seconds.
    # rc4 passed the pipeline clock's current time plus three seconds - an ABSOLUTE clock
    # time that timed_pop_filtered reads as a duration, so the wait ran for decades: a pilot
    # whose EOS never arrived (the live stuck, corked sound-server stream) was never torn down.
    PILOT_BUS_TIMEOUT_SECONDS = 3.0

    def render_pilot(self) -> None:
        """Task v11d: play the calibration chirp through the tapped render pipeline.

        The pilot takes the same way as a reply (decoded bytes through the same tap in
        front of the same sink), so the render timeline files its samples exactly like any
        reply's - and the capture side can read the travel off the pair before the first
        reply needs to resolve one from its own content. It rides its OWN pipeline: the
        app calls this while speech is idle (at conversation start), and a pipeline from
        this chirp must never land in the speak() state fields where a later utterance's
        stop()/cancel_event owns a different pipeline. Task vxr1 (issue #72): the chirp's
        pipeline is tracked in ``_pilot_pipeline`` and a reply that starts cancels it
        (:meth:`stop` -> :meth:`_cancel_pilot`), so a stuck pilot can never hold the
        speakers out of a reply; its bus wait is a bounded 3-second timeout and the
        pipeline is ALWAYS set to NULL, whether EOS arrives or not."""
        if self.render_timeline is None:
            return
        _ensure_gstreamer()
        cap = ""
        if Gst.ElementFactory.make("limiter", "pilot-cap") is not None:
            cap = f"limiter name=pilot_cap threshold={CEILING_DBFS:.1f} ! "
        pipeline = Gst.parse_launch(
            "appsrc name=source format=bytes block=true max-bytes=1048576 ! "
            "queue max-size-bytes=2097152 ! "
            f"decodebin ! audioconvert ! audioresample ! {cap}autoaudiosink name=sink"
        )
        appsrc = pipeline.get_by_name("source")
        if appsrc is None:
            pipeline.set_state(Gst.State.NULL)
            return
        self._tag_stream(pipeline.get_by_name("sink"))
        self._open_generation("pilot")
        self._attach_reference_tap(pipeline, "pilot")
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            LOGGER.info("echo pilot: the pipeline could not start")
            pipeline.set_state(Gst.State.NULL)
            return
        self._pilot_pipeline = pipeline

        def push() -> None:
            try:
                appsrc.emit("push-buffer", Gst.Buffer.new_wrapped(pilot_wav_bytes(self.PILOT_SECONDS)))
                appsrc.send_event(Gst.Event.new_eos())
                bus = pipeline.get_bus()
                # A duration, never an absolute clock time (rc4's bug): 3 seconds, bounded.
                bus.timed_pop_filtered(int(self.PILOT_BUS_TIMEOUT_SECONDS * Gst.SECOND),
                                       Gst.MessageType.EOS | Gst.MessageType.ERROR)
            except Exception as exc:  # noqa: BLE001 - multimedia boundary
                LOGGER.info("echo pilot: %s", exc)
            finally:
                # Always torn down - EOS arrived, the timeout expired, or the pipeline was
                # cancelled under us. Only clear the slot when it is still THIS pilot, so a
                # newer chirp (an epoch replay) is never untracked by the old thread.
                if self._pilot_pipeline is pipeline:
                    self._pilot_pipeline = None
                with contextlib.suppress(Exception):
                    pipeline.set_state(Gst.State.NULL)

        threading.Thread(target=push, name="echo-pilot", daemon=True).start()

    def _cancel_pilot(self) -> None:
        """Task vxr1 (issue #72): a reply that starts cancels a still-running pilot.

        The pilot rides its OWN pipeline, so ``stop()``/``cancel_event`` never touched it:
        rc4's pilot, whose sound-server stream went stuck (corked, never uncorked), kept its
        pipeline and stream alive into the reply - the reply then had no clean output to
        start on and showed "Speaking…" with no sound. Nulling the pilot here releases that
        stream the moment a reply begins, so the reply always plays. The pilot's own thread
        still finishes within its 3-second bus timeout and tears the pipeline down again (a
        no-op here); the identity check in its ``finally`` keeps it from untracking a newer
        chirp."""
        pipeline = self._pilot_pipeline
        if pipeline is None:
            return
        self._pilot_pipeline = None
        with contextlib.suppress(Exception):
            pipeline.set_state(Gst.State.NULL)

    def speak(
        self,
        text: str,
        rate: int,
        voice: str,
        *,
        on_started,
        on_done,
        on_error,
        on_words=None,
        before_play=None,
    ) -> None:
        text = _speakable_text(text)
        if not text:
            # vf04: a reply that is ONLY emoji/markup cleans to "". Hand it to
            # no engine at all: edge-tts would raise "returned no audio" and a
            # silent reply would look like a speech failure. Finish at once.
            if on_done is not None:
                on_done()
            return
        self.stop()
        cancel_event = threading.Event()
        self.cancel_event = cancel_event
        self._on_started = on_started
        self._on_done = on_done
        self._on_error = on_error
        self._on_words = on_words
        self._before_play = before_play
        self._voice = voice
        self._started_at = None
        self._started_emitted = False
        self._finished = False
        self.audio_start_event = threading.Event()
        self.audio_start_at = None
        self.sink_gaps = []

        if is_local_voice(voice):
            # vx16: the designed local voice first; Edge TTS and eSpeak NG take over when the
            # server is down (the same fallback ladder as every other voice).
            self._start_local_voice(text, rate, voice, cancel_event)
            return

        if edge_tts is None:
            self._start_fallback_worker(text, rate, cancel_event, "Edge TTS is unavailable")
            return
        self._start_natural_once(text, rate, voice, cancel_event)

    def _start_natural_once(
        self,
        text: str,
        rate: int,
        voice: str,
        cancel_event: threading.Event,
    ) -> None:
        """Start the natural (edge-tts) voice, retrying ONCE before the fallback ladder.

        vx12: one network or start failure must not change her voice mid-conversation: the
        natural path gets its second try (the same one its workers give a failed download),
        and only after that do Google and eSpeak NG speak - announced as a voice-switch.
        """
        natural_error = ""
        for attempt in range(NATURAL_VOICE_ATTEMPTS):
            try:
                if self._before_play is not None:
                    # Something (the neural face) needs the whole sentence before it is heard: fetch the
                    # voice to a file first, hand it over, then play the file.
                    self._start_natural_file(text, rate, voice, cancel_event)
                else:
                    self._start_natural_stream(text, rate, voice, cancel_event)
                return
            except Exception as exc:  # noqa: BLE001 - multimedia boundary
                natural_error = str(exc)
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    return
                if attempt + 1 < NATURAL_VOICE_ATTEMPTS:
                    LOGGER.info("Natural voice could not start; retrying: %s", exc)
                    time.sleep(NATURAL_VOICE_RETRY_SECONDS)
        self._start_fallback_worker(text, rate, cancel_event, natural_error)

    def _start_local_voice(self, text: str, rate: int, voice: str, cancel_event: threading.Event) -> None:
        threading.Thread(
            target=self._local_voice_worker,
            args=(text, rate, voice, cancel_event),
            name="local-voice-speak",
            daemon=True,
        ).start()

    def _local_voice_worker(self, text: str, rate: int, voice: str, cancel_event: threading.Event) -> None:
        """vx19: Maggie speaks through the tapped pipeline, sentence by sentence, STREAMED.

        Never drops: while the supervisor is starting or restarting the server this piece
        waits in the queue (the local voice is kept), up to the bounded readiness patience
        (issue #171: never a silent 300 s wait); the ladder runs when the launcher gives up
        entirely or that patience runs out - in-process Kokoro first, Emily last, each
        announced. Never unheard: the PCM goes through the same appsrc ->
        render-tap -> sink chain edge-tts streams into, so the reference follows Maggie.
        """
        # vdict9: the bundled Kokoro blend (Flatpak or host install) speaks in-process
        # first - no host server needed; the supervisor below is the heavy-engine path.
        if bundled_kokoro_voice(voice):
            if self._speak_local_chunks(
                lambda on_chunk: in_process_kokoro_chunks(text, voice, on_chunk, rate), cancel_event
            ):
                return

        supervisor = default_supervisor()
        if supervisor.active() and not supervisor.ready_or_exhausted(cancel_event):
            if cancel_event.is_set() or cancel_event is not self.cancel_event:
                return
            log_voice_server("cannot start the server; in-process Kokoro, Emily last")
            if self._speak_local_chunks(
                lambda on_chunk: in_process_kokoro_chunks(text, voice, on_chunk, rate), cancel_event
            ):
                return
            log_voice_switch("local voice server could not start", voice, local_voice_edge_fallback(voice))
            self._local_voice_ladder(text, rate, voice, cancel_event, "the local voice server could not start")
            return

        def server_chunks(on_chunk) -> bool:
            tempo = speechrate.Tempo(rate, on_chunk)
            streamed = synthesize_local_voice_stream(
                text, voice, tempo.push,
                should_stop=lambda: cancel_event.is_set() or cancel_event is not self.cancel_event,
            )

            if streamed and not cancel_event.is_set():
                tempo.finish()
            return streamed

        try:
            if self._speak_local_chunks(server_chunks, cancel_event):
                return
            data = speechrate.paced_wav(synthesize_local_voice(text, voice), rate)  # an install without /synthesize_stream
        except Exception as exc:  # noqa: BLE001 - the server may simply be down
            if cancel_event.is_set() or cancel_event is not self.cancel_event:
                return
            LOGGER.info("Local voice server unavailable; falling back to Edge TTS: %s", exc)
            # vx12: Maggie down mid-conversation is a voice switch, and now a visible one.
            log_voice_switch("local voice server is down", voice, local_voice_edge_fallback(voice))
            self._local_voice_ladder(text, rate, voice, cancel_event, "the local voice server is down")
            return
        if cancel_event.is_set() or cancel_event is not self.cancel_event:
            return
        with tempfile.NamedTemporaryFile(prefix="voxa-voice-", suffix=".wav", delete=False) as handle:
            handle.write(cap_wav_peaks(data))
            path = handle.name
        if self._before_play is not None:
            try:
                self._before_play(path)
            except Exception:  # noqa: BLE001 - callback must not prevent speech
                # Issue #175: the callback's failure was a bare pass - the face never moved
                # and nothing said why. Name it, the same the prepared-speech path does.
                LOGGER.warning("speech playback callback failed", exc_info=True)
        _ui_once(self._play_file, path, cancel_event)

    def _local_voice_ladder(
        self, text: str, rate: int, voice: str, cancel_event: threading.Event, error: str
    ) -> None:
        """The last resort, announced: Edge TTS (then Google, eSpeak NG) answer for Maggie."""
        self._voice = local_voice_edge_fallback(voice)
        if edge_tts is not None:
            # vx12: the Edge fallback gets the same one-retry natural start as every
            # other voice before the ladder drops to Google and eSpeak NG.
            self._start_natural_once(text, rate, self._voice, cancel_event)
            return
        self._start_fallback_worker(text, rate, cancel_event, error)

    def _prepared_local_wav(self, text: str, voice: str, cancelled: threading.Event,
                            rate: int = DEFAULT_TTS_RATE) -> bytes | None:
        """The whole WAV for a prepared local piece, never switching voice on the way (vx19).

        Returns None only when the ladder has already been announced (the external server
        is down, or the launcher gave up and in-process Kokoro is not available either).
        """
        # vdict9: the bundled Kokoro blend is the primary local path for a prepared piece.
        if bundled_kokoro_voice(voice):
            wav = self._in_process_kokoro_wav(text, voice, rate)
            if wav is not None:
                return wav

        supervisor = default_supervisor()
        if not supervisor.active():
            try:
                return speechrate.paced_wav(synthesize_local_voice(text, voice), rate)
            except Exception as exc:  # noqa: BLE001 - external server: down means the ladder
                LOGGER.info("Local voice server unavailable; falling back to Edge TTS: %s", exc)
                # vx12: a prepared piece switching voice is as visible as any switch.
                log_voice_switch("local voice server is down", voice, local_voice_edge_fallback(voice))
                return None
        for _attempt in range(10):
            if cancelled.is_set():
                return None
            if supervisor.ready_or_exhausted(cancelled):
                try:
                    return speechrate.paced_wav(synthesize_local_voice(text, voice), rate)
                except Exception:  # noqa: BLE001 - died between health and fetch: wait for the restart
                    continue
            log_voice_server("cannot start the server; in-process Kokoro, Edge last")
            wav = self._in_process_kokoro_wav(text, voice, rate)
            if wav is None:
                log_voice_switch("local voice server could not start", voice,
                                 local_voice_edge_fallback(voice))
            return wav
        return None

    @staticmethod
    def _in_process_kokoro_wav(text: str, voice: str, rate: int = DEFAULT_TTS_RATE) -> bytes | None:
        """``in_process_kokoro_chunks`` collected into one WAV (the prepared path has no sink yet)."""
        parts: list[bytes] = []
        meta: dict = {}

        def on_chunk(chunk) -> None:
            meta["rate"], meta["channels"] = chunk.get("rate"), chunk.get("channels")
            parts.append(chunk["data"])

        if not in_process_kokoro_chunks(text, voice, on_chunk, rate) or not parts:
            return None
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(int(meta.get("channels") or 1))
            wav.setsampwidth(2)
            wav.setframerate(int(meta.get("rate") or 24000))
            wav.writeframes(b"".join(parts))
        return buf.getvalue()

    def _speak_local_chunks(self, source, cancel_event: threading.Event) -> bool:
        """Stream PCM from ``source`` into the same tapped sink chain edge-tts uses.

        ``source(on_chunk)`` pushes ``{"rate","channels","data"}`` dicts as Kokoro speaks;
        it returns False when there is no streaming protocol (an older install), which this
        reports the same way so the caller can fetch the whole WAV instead. The FIRST
        chunk builds the pipeline and is audible right away; the producer keeps feeding
        while the sink plays, so one sentence overlaps the next.
        """
        _ensure_gstreamer()
        incoming: queue.Queue = queue.Queue(maxsize=16)
        no_stream = object()
        consumer_done = threading.Event()

        def cancelled() -> bool:
            return consumer_done.is_set() or cancel_event.is_set() or cancel_event is not self.cancel_event

        def put(item) -> None:
            while not cancelled():
                try:
                    incoming.put(item, timeout=0.05)
                    return
                except queue.Full:
                    continue

        def take():
            while not cancelled():
                try:
                    return incoming.get(timeout=0.05)
                except queue.Empty:
                    continue
            return None

        def on_chunk(chunk) -> None:
            if cancelled():
                raise InterruptedError("speech cancelled")
            put(chunk)

        def producer() -> None:
            try:
                if not source(on_chunk):
                    put(no_stream)
            except Exception as exc:  # noqa: BLE001 - synthesis boundary
                put(exc)
            finally:
                put(None)

        threading.Thread(target=producer, name="local-voice-source", daemon=True).start()
        try:
            first = take()
            if cancelled():
                return True
            if first is no_stream:
                return False
            if first is None or isinstance(first, BaseException):
                if isinstance(first, BaseException):
                    raise first
                raise RuntimeError("the local voice server returned no audio")
            if cancel_event.is_set() or cancel_event is not self.cancel_event:
                return True

            channels = int(first.get("channels", 1) or 1)
            sample_rate = int(first.get("rate", 24000) or 24000)
            cap = ""
            if Gst.ElementFactory.make("limiter", "tts-cap") is not None:
                cap = f"limiter name=tts_cap threshold={CEILING_DBFS:.1f} ! "
            sink_spec = _audio_sink_spec()
            if sink_spec.startswith("file:") and sink_spec[len("file:") :].strip():
                sink_tail = _audio_sink_tail()
            else:
                sink_tail = "autoaudiosink name=sink"
            pipeline = Gst.parse_launch(
                "appsrc name=source format=time block=true max-bytes=1048576 ! "
                "queue max-size-bytes=2097152 ! "
                f"audioconvert ! audioresample ! {cap}volume name=voxa_volume ! {sink_tail}"
            )
            appsrc = pipeline.get_by_name("source")
            if appsrc is None:
                pipeline.set_state(Gst.State.NULL)
                raise RuntimeError("GStreamer appsrc is unavailable.")
            self._tag_stream(pipeline.get_by_name("sink"))
            self._open_generation("local-stream")
            self._attach_reference_tap(pipeline, "local-stream")
            self._attach_sink_probe(pipeline, "local-stream")
            self._log_reply_audio(pipeline, "local-stream")

            bus = pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message::eos", self._on_eos, cancel_event)
            bus.connect("message::error", self._on_error_message, cancel_event)
            self.pipeline = pipeline
            self.appsrc = appsrc
            # this system's PyGObject does not expose the Gst.AppSrc class (no set_caps
            # method), but appsrc's "caps" property sets exactly what it does.
            appsrc.set_property("caps", Gst.Caps.from_string(
                f"audio/x-raw,format=S16LE,channels={channels},rate={sample_rate},layout=interleaved"))
            result = pipeline.set_state(Gst.State.PLAYING)
            if result == Gst.StateChangeReturn.FAILURE:
                self._finish_media()
                raise RuntimeError("The streaming speech pipeline could not start.")

            received_audio = threading.Event()

            frames_sent = 0

            def push(data: bytes) -> None:
                nonlocal frames_sent
                frame_bytes = channels * 2  # S16LE, interleaved
                if not data or len(data) % frame_bytes:
                    raise ValueError("speech PCM must contain complete, nonempty frames")
                frames = len(data) // frame_bytes
                buffer = Gst.Buffer.new_allocate(None, len(data), None)
                buffer.fill(0, data)
                buffer.pts = frames_sent * Gst.SECOND // sample_rate
                buffer.duration = (frames_sent + frames) * Gst.SECOND // sample_rate - buffer.pts
                buffer.offset = frames_sent
                buffer.offset_end = frames_sent + frames
                frames_sent += frames
                flow = appsrc.emit("push-buffer", buffer)
                if flow != Gst.FlowReturn.OK:
                    raise RuntimeError(f"GStreamer rejected speech audio ({flow.value_nick}).")

            try:
                push(first["data"])
                self._mark_audio_received(cancel_event, received_audio)
                while True:
                    item = take()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        # the server died mid-sentence: finish what arrived, keep the voice
                        # (a restart is coming; switching now would be the vx16 drop)
                        log_voice_server(f"stream broke mid-sentence: {item}")
                        break
                    push(item["data"])
            except Exception as exc:  # noqa: BLE001 - the pipeline or producer said no
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    return True
                log_voice_server(f"stream failed: {exc}")
                if received_audio.is_set():
                    # some of Maggie was heard: say so, the supervisor brings her back next piece
                    _ui_once(self._emit_error_for, f"Maggie was interrupted: {exc}", cancel_event)
                    return True
                # nothing heard yet: tell the caller, whose ladder (in-process Kokoro, Emily
                # last) runs now instead of this half-streamed attempt.
                return False
            if cancel_event.is_set() or cancel_event is not self.cancel_event:
                return True
            if self._is_current(cancel_event) and appsrc is self.appsrc:
                appsrc.emit("end-of-stream")
            return True
        finally:
            # Release a producer blocked on our bounded queue after any consumer failure.
            consumer_done.set()

    def _attach_sink_probe(self, pipeline: Any, kind: str) -> None:
        """Measure first PCM arrival and delivery gaps just before the sink.

        This is a software delivery measurement, before the sink synchronizes the
        buffer with its clock; it does not prove physical speaker audibility.
        Task vspeed1 (issue #69): the first buffer and every stall are also handed to
        the service's stage hooks - ``on_first_pcm`` (delivery instant plus the
        estimated sink playback instant) and ``on_delivery_gap`` - so the turn's
        journal can join them with the VAD/endpoint/STT/route marks.
        """
        try:
            # Observe raw PCM before a file sink's wavenc can rewrite its header at EOS.
            # Encoded container headers have no audio duration and are not speech gaps.
            volume = pipeline.get_by_name("voxa_volume")
            sink = pipeline.get_by_name("sink")
            pad = (volume.get_static_pad("src") if volume is not None
                   else sink.get_static_pad("sink") if sink is not None else None)
            if pad is None:
                return
        except Exception:  # noqa: BLE001 - a pipeline that will not answer is not fatal
            return
        cancel_event = self.cancel_event
        state = {"first": True, "arrival": 0.0, "duration": 0.0, "latency": None, "queried": False}
        # A reply can be replaced before this streaming thread delivers a buffer.
        # Keep its generation-bound hooks, even if the next reply installs new ones.
        first_pcm_callback = self.on_first_pcm
        delivery_gap_callback = self.on_delivery_gap

        def probe(_pad, info):
            try:
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    return Gst.PadProbeReturn.OK
                now = time.monotonic()
                if state["first"]:
                    state["first"] = False
                    self.audio_start_at = now
                    self.audio_start_event.set()
                    _barge_write(f"{time.strftime('%H:%M:%S')} audio-start t={now:.3f} path={kind}")
                    if not state["queried"]:
                        state["queried"] = True
                        state["latency"] = _sink_latency_seconds(pipeline)
                    callback = first_pcm_callback
                    if callback is not None:
                        estimated = None if state["latency"] is None else now + state["latency"]
                        try:
                            callback(now, estimated)
                        except Exception:  # noqa: BLE001 - measuring must never stop the sound
                            LOGGER.warning("first-PCM stage hook failed", exc_info=True)
                else:
                    gap = now - (state["arrival"] + state["duration"])
                    if gap > 0.12:
                        self.sink_gaps.append(gap)
                        _barge_write(f"{time.strftime('%H:%M:%S')} sink-gap t={now:.3f} gap={gap:.3f}")
                        callback = delivery_gap_callback
                        if callback is not None:
                            try:
                                callback(gap)
                            except Exception:  # noqa: BLE001 - measuring must never stop the sound
                                LOGGER.warning("delivery-gap stage hook failed", exc_info=True)
                buffer = info.get_buffer()
                duration = buffer.duration if buffer is not None else -1
                state["arrival"] = now
                state["duration"] = duration / Gst.SECOND if duration is not None and 0 < duration < (1 << 63) else 0.0
            except Exception:  # noqa: BLE001 - measuring must never stop the sound
                pass
            return Gst.PadProbeReturn.OK

        pad.add_probe(Gst.PadProbeType.BUFFER, probe)

    def prepare(self, text: str, rate: int, voice: str, on_ready=None) -> Prepared:
        """Fetch the voice for ``text`` in the background, without touching what is playing now.

        ``on_ready(item)`` runs in the worker thread once the audio file exists (used to start the neural face
        on it early). Play the result with :meth:`speak_prepared`.
        """
        text = _speakable_text(text)
        item = Prepared(text=text, rate=rate, voice=voice)
        if not text:
            # vf04: emoji/markup-only reply: ready at once, no audio, no error
            # (speak_prepared finishes it without touching a TTS engine).
            item.ready.set()
            return item

        def notify_ready() -> None:
            if on_ready is not None and item.path and not item.cancelled.is_set():
                try:
                    on_ready(item)
                except Exception:  # noqa: BLE001 - preparation extras must never lose the audio
                    LOGGER.warning("Prepared-speech callback failed", exc_info=True)

        def worker() -> None:
            try:
                edge_voice = voice
                if is_local_voice(voice):
                    # vx16: designed local voice in the SAME piece/prefetch pipeline: fetch the
                    # WAV from the local server to a file, exactly like the Edge fetch below.
                    # vx19: a supervised server is WAITED for (never a voice switch while it
                    # starts or restarts); only a launcher that cannot bring it up at all
                    # drops to in-process Kokoro, and Emily behind that.
                    data = self._prepared_local_wav(text, voice, item.cancelled, rate)
                    if data is not None:
                        with tempfile.NamedTemporaryFile(
                            prefix="voxa-voice-", suffix=".wav", delete=False
                        ) as handle:
                            handle.write(cap_wav_peaks(data))
                            item.path = handle.name
                        item.error = ""
                        notify_ready()
                        return
                    edge_voice = local_voice_edge_fallback(voice)
                    item.voice = edge_voice
                if edge_tts is None:
                    raise RuntimeError("Edge TTS is unavailable")
                for attempt in range(NATURAL_VOICE_ATTEMPTS):
                    try:
                        item.path, item.words = _run_quietly(
                            self._fetch_to_file(text, rate, edge_voice, item.cancelled.is_set)
                        )
                        item.error = ""
                        notify_ready()
                        break
                    except Exception as exc:  # noqa: BLE001 - network/service boundary
                        item.error = str(exc)
                        if item.cancelled.is_set() or attempt + 1 == NATURAL_VOICE_ATTEMPTS:
                            break
                        LOGGER.info("Natural voice preparation failed; retrying: %s", exc)
                        time.sleep(NATURAL_VOICE_RETRY_SECONDS)
            except Exception as exc:  # noqa: BLE001 - missing dependency boundary
                item.error = str(exc)
            finally:
                # Issue #160: discard() marks cancelled, but while a fetch is still
                # running item.path is empty, so it has nothing to unlink there.
                # Whoever finished writing the file unlinks it, or a piece discarded
                # mid-fetch leaks its temp file.
                if item.cancelled.is_set() and item.path:
                    with contextlib.suppress(OSError):
                        os.unlink(item.path)
                    item.path = ""
                item.ready.set()

        threading.Thread(target=worker, name="natural-speech-prepare", daemon=True).start()
        return item

    def speak_prepared(self, item: Prepared, *, on_started, on_done, on_error, on_words=None, before_play=None) -> None:
        """Play audio fetched by :meth:`prepare` (waiting for it if it is not ready yet)."""
        self._voice = item.voice
        self.stop()
        cancel_event = threading.Event()
        self.cancel_event = cancel_event
        self._on_started, self._on_done, self._on_error = on_started, on_done, on_error
        self._on_words, self._before_play = on_words, None
        self._started_at = None
        self._started_emitted = False
        self._finished = False
        self.audio_start_event = threading.Event()
        self.audio_start_at = None
        self.sink_gaps = []

        def worker() -> None:
            item.ready.wait(30)
            if cancel_event.is_set() or cancel_event is not self.cancel_event:
                item.discard()
                return
            if not item.text.strip():
                # vf04: an emoji/markup-only reply has nothing to speak: finish
                # at once (on_done, no TTS call, no error).
                _ui_once(self._finish_done, cancel_event)
                return
            if item.error or not item.path:
                _ui_once(self._begin_offline_fallback, item.text, item.rate, cancel_event, item.error or "no audio")
                return
            if on_words is not None and item.words:
                on_words(item.words)
            if before_play is not None:
                try:
                    before_play(item)
                except Exception:  # noqa: BLE001 - callback must not prevent speech
                    LOGGER.warning("Prepared-speech playback callback failed", exc_info=True)
            _ui_once(self._play_file, item.path, cancel_event)

        threading.Thread(target=worker, name="natural-speech-prepared", daemon=True).start()

    async def _fetch_to_file(self, text: str, rate: int, voice: str, should_stop) -> tuple[str, list]:
        """Download one utterance to a temporary MP3. Returns (path, word timings)."""
        communicate = edge_tts.Communicate(text, voice or "en-US-AriaNeural", rate=speechrate.edge_rate(rate), **_WORD_TIMING)
        words: list[tuple[str, float, float]] = []
        with tempfile.NamedTemporaryFile(prefix="voxa-speech-", suffix=".mp3", delete=False) as handle:
            path = handle.name
            wrote = False
            total_deadline = time.monotonic() + NATURAL_STREAM_TOTAL_TIMEOUT
            stream = communicate.stream()
            try:
                while True:
                    try:
                        message = await _next_stream_message(stream, total_deadline)
                    except StopAsyncIteration:
                        break
                    if should_stop():
                        break
                    kind = message.get("type")
                    if kind == "WordBoundary":
                        words.append(
                            (
                                message.get("text", ""),
                                message.get("offset", 0) / 10_000_000,
                                message.get("duration", 0) / 10_000_000,
                            )
                        )
                    elif kind == "audio" and message.get("data"):
                        handle.write(message["data"])
                        wrote = True
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                raise
            finally:
                with contextlib.suppress(Exception):
                    await stream.aclose()
        if not wrote or should_stop():
            with contextlib.suppress(OSError):
                os.unlink(path)
            if should_stop():
                return "", []
            raise RuntimeError("The speech service returned no audio.")
        return path, words

    def _start_natural_file(self, text: str, rate: int, voice: str, cancel_event: threading.Event) -> None:
        threading.Thread(
            target=self._natural_file_worker,
            args=(text, rate, voice, cancel_event),
            name="natural-speech-file",
            daemon=True,
        ).start()

    def _natural_file_worker(self, text: str, rate: int, voice: str, cancel_event: threading.Event) -> None:
        path = ""
        for attempt in range(NATURAL_VOICE_ATTEMPTS):
            try:
                path = _run_quietly(self._fetch_natural_audio(text, rate, voice, cancel_event))
                break
            except Exception as exc:  # noqa: BLE001 - network/service boundary
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    return
                if attempt + 1 == NATURAL_VOICE_ATTEMPTS:
                    _ui_once(self._begin_offline_fallback, text, rate, cancel_event, str(exc))
                    return
                LOGGER.info("Natural voice download failed; retrying: %s", exc)
                time.sleep(NATURAL_VOICE_RETRY_SECONDS)
        if not path or cancel_event.is_set() or cancel_event is not self.cancel_event:
            if path:
                with contextlib.suppress(OSError):
                    os.unlink(path)
            return
        if self._before_play is not None:
            try:
                self._before_play(path)
            except Exception:  # noqa: BLE001 - callback must not prevent speech
                # Issue #175: the callback's failure was a bare pass - the face never moved
                # and nothing said why. Name it, the same the prepared-speech path does.
                LOGGER.warning("speech playback callback failed", exc_info=True)
        _ui_once(self._play_file, path, cancel_event)

    async def _fetch_natural_audio(self, text: str, rate: int, voice: str, cancel_event: threading.Event) -> str:
        """Download the whole utterance to a temporary MP3; word timings are reported as they arrive."""
        communicate = edge_tts.Communicate(text, voice or "en-US-AriaNeural", rate=speechrate.edge_rate(rate), **_WORD_TIMING)
        words: list[tuple[str, float, float]] = []
        with tempfile.NamedTemporaryFile(prefix="voxa-speech-", suffix=".mp3", delete=False) as handle:
            path = handle.name
            wrote = False
            total_deadline = time.monotonic() + NATURAL_STREAM_TOTAL_TIMEOUT
            stream = communicate.stream()
            try:
                while True:
                    try:
                        message = await _next_stream_message(stream, total_deadline)
                    except StopAsyncIteration:
                        break
                    if cancel_event.is_set() or cancel_event is not self.cancel_event:
                        break
                    kind = message.get("type")
                    if kind == "WordBoundary":
                        words.append(
                            (
                                message.get("text", ""),
                                message.get("offset", 0) / 10_000_000,
                                message.get("duration", 0) / 10_000_000,
                            )
                        )
                    elif kind == "audio" and message.get("data"):
                        handle.write(message["data"])
                        wrote = True
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(path)
                raise
            finally:
                with contextlib.suppress(Exception):
                    await stream.aclose()
        if not wrote:
            with contextlib.suppress(OSError):
                os.unlink(path)
            raise RuntimeError("The speech service returned no audio.")
        if words and self._on_words is not None:
            self._on_words(words)
        return path

    def _start_natural_stream(
        self,
        text: str,
        rate: int,
        voice: str,
        cancel_event: threading.Event,
    ) -> None:
        _ensure_gstreamer()
        # Roadmap task 4: cap the peaks at -3 dBFS on the way to the speaker. The reference
        # tap (attached immediately before the sink) then records exactly the capped audio it
        # will be asked to cancel, so the cap and the echo reference agree. A machine without
        # the limiter element plays uncapped, and says nothing here because playback itself
        # must not depend on a cap.
        cap = ""
        if Gst.ElementFactory.make("limiter", "tts-cap") is not None:
            cap = f"limiter name=tts_cap threshold={CEILING_DBFS:.1f} ! "
        # vf02's _audio_sink_tail() proves the chain through a WAV sink, but leaves the live
        # autoaudiosink unnamed; the render tap (Roadmap task 4) needs the sink named "sink" to
        # attach in front of it, so the live path keeps the name and the file: path the WAV.
        sink_spec = _audio_sink_spec()
        if sink_spec.startswith("file:") and sink_spec[len("file:") :].strip():
            sink_tail = _audio_sink_tail()
        else:
            sink_tail = "autoaudiosink name=sink"
        pipeline = Gst.parse_launch(
            "appsrc name=source format=bytes block=true max-bytes=1048576 ! "
            "queue max-size-bytes=2097152 ! "
            f"decodebin ! audioconvert ! audioresample ! {cap}volume name=voxa_volume ! {sink_tail}"
        )
        appsrc = pipeline.get_by_name("source")
        if appsrc is None:
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer appsrc is unavailable.")
        self._tag_stream(pipeline.get_by_name("sink"))
        self._open_generation("tts-stream")
        self._attach_reference_tap(pipeline, "tts-stream")
        # Task vspeed1 (issue #69): the first-PCM/delivery-gap probe on every voice path,
        # not just the local one, so the stage journal covers Edge TTS replies too.
        self._attach_sink_probe(pipeline, "tts-stream")
        self._log_reply_audio(pipeline, "stream")

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::eos", self._on_eos, cancel_event)
        bus.connect("message::error", self._on_error_message, cancel_event)
        self.pipeline = pipeline
        self.appsrc = appsrc
        result = pipeline.set_state(Gst.State.PLAYING)
        if result == Gst.StateChangeReturn.FAILURE:
            self._finish_media()
            raise RuntimeError("The streaming speech pipeline could not start.")

        threading.Thread(
            target=self._natural_worker,
            args=(text, rate, voice, appsrc, cancel_event),
            name="natural-speech-stream",
            daemon=True,
        ).start()

    def _log_reply_audio(self, pipeline: Any, kind: str) -> None:
        """One diagnostic line per reply: the output it played to, its mute and stream volume.

        A silent Voxa can then be diagnosed from the log alone: a muted or zero-volume stream,
        or a sink that is not the machine's default output, is the difference between "the model
        answered nothing" and "the model answered but the sound went nowhere".
        """
        try:
            volume = mute = None
            element = pipeline.get_by_name("voxa_volume")
            if element is not None:
                volume = float(element.get_property("volume"))
                mute = bool(element.get_property("mute"))
            spec = _audio_sink_spec()
            device = spec[len("file:") :] if spec.startswith("file:") else "default output (autoaudiosink)"
            LOGGER.info(
                "voxa reply audio: sink=%s kind=%s mute=%s stream_volume=%s",
                device,
                kind,
                mute,
                "" if volume is None else round(volume, 2),
            )
        except Exception:  # noqa: BLE001 - a diagnostic must never break speech
            LOGGER.debug("could not log reply audio", exc_info=True)

    def _natural_worker(
        self,
        text: str,
        rate: int,
        voice: str,
        appsrc,
        cancel_event: threading.Event,
    ) -> None:
        _ensure_gstreamer()
        received_audio = threading.Event()
        for attempt in range(NATURAL_VOICE_ATTEMPTS):
            try:
                _run_quietly(
                    self._push_natural_audio(
                        text,
                        rate,
                        voice,
                        appsrc,
                        cancel_event,
                        lambda: self._mark_audio_received(cancel_event, received_audio),
                    )
                )
                return
            except Exception as exc:  # noqa: BLE001 - network/service boundary
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    return
                if received_audio.is_set():
                    _ui_once(
                        self._emit_error_for,
                        f"Natural voice was interrupted: {exc}",
                        cancel_event,
                    )
                    return
                if attempt + 1 == NATURAL_VOICE_ATTEMPTS:
                    _ui_once(
                        self._begin_offline_fallback,
                        text,
                        rate,
                        cancel_event,
                        str(exc),
                    )
                    return
                LOGGER.info("Natural voice stream failed; retrying: %s", exc)
                time.sleep(NATURAL_VOICE_RETRY_SECONDS)

    async def _push_natural_audio(
        self,
        text: str,
        rate: int,
        voice: str,
        appsrc,
        cancel_event: threading.Event,
        on_first_audio,
    ) -> None:
        _ensure_gstreamer()
        if edge_tts is None:
            raise RuntimeError("Edge TTS is unavailable")
        communicate = edge_tts.Communicate(
            text,
            voice or "en-US-AriaNeural",
            rate=speechrate.edge_rate(rate),
            **_WORD_TIMING,
        )
        received_audio = False
        cancelled = False
        total_deadline = time.monotonic() + NATURAL_STREAM_TOTAL_TIMEOUT
        stream = communicate.stream()
        try:
            # vdict9 (#171): never await a stalled socket forever. Before the first byte
            # the silence is a failed start (the retry/offline ladder below, bounded by
            # the idle timeout and the whole-utterance budget); mid-piece it is a stall:
            # the piece ends with what arrived and the window hands the rest of the
            # reply to the local voice.
            while True:
                if received_audio:
                    timeout = STREAM_STALL_FALLBACK_SECONDS
                else:
                    timeout = min(
                        NATURAL_STREAM_IDLE_TIMEOUT,
                        NATURAL_NO_AUDIO_TIMEOUT_SECONDS,
                        total_deadline - time.monotonic(),
                    )
                try:
                    message = await asyncio.wait_for(stream.__anext__(), timeout=timeout)
                except TimeoutError:
                    if received_audio:
                        _ui_once(self._emit_stream_stall, cancel_event)
                        break
                    raise TimeoutError("The speech service stopped answering.") from None
                except StopAsyncIteration:
                    break
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    cancelled = True
                    break
                if message.get("type") == "WordBoundary":
                    if self._on_words is not None:
                        word = message.get("text", "")
                        start_s = message.get("offset", 0) / 10_000_000
                        duration_s = message.get("duration", 0) / 10_000_000
                        self._on_words([(word, start_s, duration_s)])
                    continue
                if message.get("type") != "audio":
                    continue
                data = message.get("data", b"")
                if not data:
                    continue
                if not received_audio:
                    received_audio = True
                    on_first_audio()
                buffer = Gst.Buffer.new_allocate(None, len(data), None)
                buffer.fill(0, data)
                flow = appsrc.emit("push-buffer", buffer)
                if flow != Gst.FlowReturn.OK:
                    if cancel_event.is_set():
                        cancelled = True
                        break
                    raise RuntimeError(f"GStreamer rejected speech audio ({flow.value_nick}).")
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()

        if cancelled:
            return
        if not received_audio:
            raise RuntimeError("The speech service returned no audio.")
        if self._is_current(cancel_event) and appsrc is self.appsrc:
            appsrc.emit("end-of-stream")

    def _mark_audio_received(
        self,
        cancel_event: threading.Event,
        received_audio: threading.Event,
    ) -> None:
        received_audio.set()
        _ui_once(self._emit_started_for, cancel_event)

    def _emit_stream_stall(self, cancel_event: threading.Event) -> None:
        """vdict9 (#171): tell the window its streaming voice stalled mid-piece. Only for
        the generation still speaking, and never louder than the sound itself."""
        if self.on_stream_stall is None or not self._is_current(cancel_event):
            return
        try:
            self.on_stream_stall()
        except Exception:  # noqa: BLE001 - measuring and switching must never stop the sound
            LOGGER.warning("stream-stall hook failed", exc_info=True)

    def _begin_offline_fallback(
        self,
        text: str,
        rate: int,
        cancel_event: threading.Event,
        natural_error: str,
    ) -> bool:
        _ensure_gstreamer()
        if not self._is_current(cancel_event):
            return False
        self._finish_media()
        self._start_fallback_worker(text, rate, cancel_event, natural_error)
        return False

    def _start_fallback_worker(
        self,
        text: str,
        rate: int,
        cancel_event: threading.Event,
        natural_error: str,
    ) -> None:
        threading.Thread(
            target=self._synthesize_fallback,
            args=(text, rate, cancel_event, natural_error),
            name="backup-speech-synthesis",
            daemon=True,
        ).start()

    def _synthesize_fallback(
        self,
        text: str,
        rate: int,
        cancel_event: threading.Event,
        natural_error: str,
    ) -> None:
        """Try a natural Google voice before considering the robotic offline voice."""
        fallback_error = f"Edge TTS failed ({natural_error})"
        if self.allow_online_fallback:
            path = ""
            # vx12: Google TTS is a different voice from the chosen Edge one - say so in
            # barge.log before it speaks, so "she switched voices" names the ladder, not guesswork.
            lang, tld = google_voice_params(self._voice)
            log_voice_switch(f"edge-tts failed: {natural_error}", self._voice, f"Google TTS ({lang}/{tld})")
            try:
                with tempfile.NamedTemporaryFile(
                    prefix="voxa-google-", suffix=".mp3", delete=False
                ) as handle:
                    path = handle.name
                _download_google_voice(text, path, *google_voice_params(self._voice))
                if cancel_event.is_set() or cancel_event is not self.cancel_event:
                    with contextlib.suppress(OSError):
                        os.unlink(path)
                    return
                if not os.path.getsize(path):
                    raise RuntimeError("Google TTS returned no audio")
                if speechrate.speed(rate) != 1:
                    paced = speechrate.paced_wav(Path(path).read_bytes(), rate)
                    with tempfile.NamedTemporaryFile(prefix="voxa-google-", suffix=".wav", delete=False) as wav:
                        wav.write(paced)
                    os.unlink(path)
                    path = wav.name
                if self._before_play is not None:
                    try:
                        self._before_play(path)
                    except Exception:  # noqa: BLE001 - callback must not prevent speech
                        # Issue #175: the callback's failure was a bare pass - name it.
                        LOGGER.warning("speech playback callback failed", exc_info=True)
                _ui_once(self._play_file, path, cancel_event)
                return
            except Exception as exc:  # noqa: BLE001 - network/service boundary
                if path:
                    with contextlib.suppress(OSError):
                        os.unlink(path)
                fallback_error += f"; Google TTS failed ({exc})"

        if not self.allow_offline_fallback:
            message = f"Natural test voice unavailable; acoustic test was not run. {fallback_error}"
            _ui_once(self._emit_error_for, message, cancel_event)
            return

        LOGGER.warning("Natural voices unavailable; using eSpeak NG fallback: %s", fallback_error)
        self._synthesize_offline(text, rate, cancel_event, fallback_error)

    def _synthesize_offline(
        self,
        text: str,
        rate: int,
        cancel_event: threading.Event,
        natural_error: str,
    ) -> None:
        _ensure_gstreamer()
        # vx12: the robotic offline voice is the loudest voice switch there is - announce it.
        log_voice_switch(
            f"natural voices failed: {natural_error}",
            self._voice,
            f"eSpeak NG ({espeak_voice(self._voice)})",
        )
        try:
            result = subprocess.run(
                ["espeak-ng", "--stdout", "-v", espeak_voice(self._voice), "-s", str(rate), text],
                check=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
            )
            if cancel_event.is_set():
                return
            with tempfile.NamedTemporaryFile(
                prefix="voxa-",
                suffix=".wav",
                delete=False,
            ) as handle:
                # Roadmap task 4: the robotic fallback is also the loudest synthesis here, and
                # eSpeak NG renders peaks near 0 dBFS; cap it before it reaches the speaker.
                handle.write(cap_wav_peaks(result.stdout))
                path = handle.name
            if self._before_play is not None:
                try:
                    self._before_play(path)
                except Exception:  # noqa: BLE001 - callback must not prevent speech
                    # Issue #175: the callback's failure was a bare pass - name it.
                    LOGGER.warning("speech playback callback failed", exc_info=True)
            _ui_once(self._play_file, path, cancel_event)
        except FileNotFoundError:
            detail = f"Natural voice failed ({natural_error}); eSpeak NG is not installed."
            _ui_once(self._emit_error_for, detail, cancel_event)
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", errors="replace")[:200]
            message = f"Natural voice failed ({natural_error}); offline speech failed: {detail}"
            _ui_once(self._emit_error_for, message, cancel_event)
        except subprocess.TimeoutExpired:
            detail = "espeak-ng timed out after 30 seconds"
            message = f"Natural voice failed ({natural_error}); offline speech failed: {detail}"
            _ui_once(self._emit_error_for, message, cancel_event)

    def _play_file(self, path: str, cancel_event: threading.Event) -> bool:
        _ensure_gstreamer()
        if not self._is_current(cancel_event):
            with contextlib.suppress(OSError):
                os.unlink(path)
            return False
        self.temp_path = path
        spec = _audio_sink_spec()
        if spec.startswith("file:") and spec[len("file:") :].strip():
            # Offline proof of the speaking chain: render the prepared audio through
            # decodebin into the same WAV sink the live pipeline would use, no speakers.
            sink_path = spec[len("file:") :].strip()
            pipeline = Gst.parse_launch(
                f'filesrc location="{path}" ! decodebin ! audioconvert ! audioresample ! '
                f"volume name=voxa_volume ! wavenc ! filesink location=\"{sink_path}\""
            )
            # Task vspeed1 (issue #69): same first-PCM probe, in front of the WAV encoder
            # (voxa_volume's src pad carries raw PCM, like the local streaming path).
            self._attach_sink_probe(pipeline, "file")
            self._log_reply_audio(pipeline, "file")
            bus = pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message::eos", self._on_eos, cancel_event)
            bus.connect("message::error", self._on_error_message, cancel_event)
            self.pipeline = pipeline
            pipeline.set_state(Gst.State.PLAYING)
            self._emit_started_for(cancel_event)
            return False
        pipeline = Gst.ElementFactory.make("playbin")
        if pipeline is None:
            with contextlib.suppress(OSError):
                os.unlink(path)
            self._emit_error_for("GStreamer playback is unavailable.", cancel_event)
            return False
        pipeline.set_property("uri", Path(path).as_uri())
        # Her own gain, inside the pipeline: playbin's "volume" is the PulseAudio stream volume, which the
        # sound server remembers, so a lowered reply could leave every later one quiet (#217).
        self._playbin_volume = Gst.ElementFactory.make("volume", "voxa_volume")
        if self._playbin_volume is not None:
            pipeline.set_property("audio-filter", self._playbin_volume)
        self._tag_stream(pipeline)
        self._open_generation("tts-file")
        self._attach_reference_tap(pipeline, "tts-file")
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::eos", self._on_eos, cancel_event)
        bus.connect("message::error", self._on_error_message, cancel_event)
        self.pipeline = pipeline
        pipeline.set_state(Gst.State.PLAYING)
        if GLib is not None:
            # The sound server has the stream, and the volume it remembers, a moment after the start (#187).
            GLib.timeout_add(400, _forget_stored_duck, pipeline)
        self._emit_started_for(cancel_event)
        return False

    def _is_current(self, cancel_event: threading.Event) -> bool:
        return cancel_event is self.cancel_event and not cancel_event.is_set()

    def _tag_stream(self, element: Any, gst: Any = None) -> None:
        """Mark this playback as the test voice in the sound server, when the caller asked for it.

        Voxa's own playback is never tagged: it is what her echo reference must contain. VoxaTest
        passes ``stream_tag="voxatest"``, and :mod:`voxa.reference` then keeps that stream out of the
        reference (or says in a WARNING that it cannot).
        """
        if not self.stream_tag or element is None:
            return
        from .reference import TEST_STREAM_TAG, apply_stream_tag

        if self.stream_tag != TEST_STREAM_TAG:
            return
        try:
            self.stream_tag_applied = apply_stream_tag(element, gst if gst is not None else Gst)
        except Exception:  # noqa: BLE001 - tagging is never a reason for speech to fail
            self.stream_tag_applied = {}
    def _finish_done(self, cancel_event: threading.Event) -> bool:
        """Clean end for an utterance with nothing to speak: on_done, no audio, no error.

        Gated on the utterance's own cancel token (issue #159), like ``_on_eos`` and
        ``_emit_started_for``: a piece superseded before its queued finish ran must not
        tear down the newer reply's pipeline or fire the newer reply's ``on_done``.
        """
        if not self._is_current(cancel_event) or self._finished:
            return False
        self._finished = True
        self._finish_media()
        if self._on_done is not None:
            self._on_done()
        return False

    def _emit_started_for(self, cancel_event: threading.Event) -> bool:
        if not self._is_current(cancel_event) or self._started_emitted or self._finished:
            return False
        self._started_emitted = True
        self._started_at = time.monotonic()
        if self._on_started is not None:
            self._on_started()
        return False

    def position(self) -> float:
        """Seconds of audio actually played in the current utterance, for the face renderer.

        ``0.0`` until sound is really coming out and again once the utterance has finished, so a mouth
        driven by this clock is shut before and after the voice. The pipeline's own position is used when
        it can be queried (it starts counting only when playback starts); the wall clock since
        :meth:`on_started` is the fallback for players that cannot report one.
        """
        if self._finished or not self._started_emitted:
            return 0.0
        pipeline = self.pipeline
        if pipeline is not None:
            try:
                ok, nanoseconds = pipeline.query_position(Gst.Format.TIME)
                # appsrc pipelines can report a successful TIME query with a
                # permanent zero position even while their audio sink is
                # playing.  Treat that as unknown so the lip-sync clock keeps
                # advancing from the actual playback-start callback.
                if ok and nanoseconds > 0:
                    return nanoseconds / 1_000_000_000
            except Exception:  # noqa: BLE001 - a clock that cannot answer falls back to the wall clock
                pass
        if self._started_at is not None:
            return time.monotonic() - self._started_at
        return 0.0

    def _on_eos(self, _bus, _message, cancel_event: threading.Event) -> None:
        if not self._is_current(cancel_event):
            return
        self._finished = True
        self._close_generation("finished")
        self._finish_media()
        if self._on_done is not None:
            self._on_done()

    def _on_error_message(self, _bus, message, cancel_event: threading.Event) -> None:
        if not self._is_current(cancel_event):
            return
        error, _debug = message.parse_error()
        self._emit_error_for(error.message, cancel_event)

    def _emit_error_for(self, message: str, cancel_event: threading.Event) -> bool:
        if not self._is_current(cancel_event):
            return False
        self._finished = True
        self._close_generation("error")
        self._finish_media()
        if self._on_error is not None:
            self._on_error(message)
        return False

    def stop(self) -> None:
        self.cancel_event.set()
        # Task vxr1 (issue #72): a reply that starts cancels a still-running pilot, so the
        # reply always gets the output - the pilot's stuck pipeline never outlives it.
        self._cancel_pilot()
        self._close_generation("stopped")
        self._finish_media()

    def duck(self, amount_db: float = DUCK_DB) -> bool:
        """Duck ONLY this service's own playback by ``amount_db`` (roadmap task 8).

        A suspect overlap lowers Voxa's stream (never the system volume, never another app's audio):
        the ``voxa_volume`` element inside her pipeline is lowered, the handoff's "duck her stream,
        keep the audio pinned", not a global mute. ``resume`` undoes it, and every reply starts at full
        level because it starts with a new pipeline. Both are no-ops when no GStreamer pipeline is
        playing; the return says whether the stream was actually lowered.
        """
        self._ducked = self._set_own_gain(10.0 ** (-abs(amount_db) / 20.0)) or self._ducked
        return self._ducked

    def _set_own_gain(self, gain: float) -> bool:
        if Gst is None or self.pipeline is None:
            return False
        try:
            element = self._playbin_volume or self.pipeline.get_by_name("voxa_volume")
            if element is None:
                LOGGER.warning("no volume element in this pipeline: her voice cannot be lowered")
                return False
            element.set_property("volume", gain)
            return True
        except Exception:  # noqa: BLE001 - her level must never break playback
            LOGGER.warning("could not set her own level", exc_info=True)
            return False

    def resume(self) -> bool:
        """Restore the duck applied by :meth:`duck`: this stream back to unity gain."""
        if not getattr(self, "_ducked", False) or not self._set_own_gain(1.0):
            return False
        self._ducked = False
        return True

    @property
    def ducked(self) -> bool:
        return bool(getattr(self, "_ducked", False))


    def _close_generation(self, reason: str) -> None:
        """Tell the timeline this utterance is over: heard up to the play position, cancelled after.

        Stopping a reply does not silence what the sink already queued, and the reference must not go
        on cancelling audio that will never be heard. The timeline splits the generation at the play
        position for exactly that reason.
        """
        timeline, generation = self.render_timeline, self._generation
        self._generation = None
        if timeline is None or generation is None:
            return
        try:
            if reason == "finished":
                timeline.finish(generation)
            else:
                timeline.cancel(generation, reason=reason)
        except Exception as exc:  # noqa: BLE001 - the bookkeeping must never break the stop path
            LOGGER.info("render timeline could not close %s: %s", generation, exc)

    def _finish_media(self) -> None:
        if Gst is None:
            return
        appsrc, self.appsrc = self.appsrc, None
        if appsrc is not None:
            with contextlib.suppress(Exception):
                appsrc.emit("end-of-stream")
        pipeline, self.pipeline = self.pipeline, None
        self._ducked = False
        self._playbin_volume = None
        if pipeline is not None:
            pipeline.set_state(Gst.State.NULL)
        path, self.temp_path = self.temp_path, None
        if path:
            with contextlib.suppress(OSError):
                os.unlink(path)
