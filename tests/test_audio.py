from __future__ import annotations

import threading
import time
import types
from typing import Any

import numpy as np

import voxa.audio as audio_mod
from voxa.audio import AudioCapture, AudioDevice, ReferenceRing, _stable_field, is_monitor_source
from voxa.echo import DeviceWatcher, device_snapshot


class FakeGstProperties(dict):
    """Stand-in for Gst.Structure: duck-typed key/value bag."""

    def __init__(self, values: dict[str, Any] | None = None) -> None:
        super().__init__(values or {})

    def has_field(self, key: str) -> bool:
        return key in self

    def get_value(self, key: str) -> Any:
        return self.get(key)

    def to_string(self) -> str:
        return f"fakeGstStructure({'; '.join(f'{k}={v!r}' for k, v in self.items())})"


def pipewire_mics() -> dict[str, FakeGstProperties]:
    return {
        "blue": FakeGstProperties(
            {
                "object.stable-id": "pipewire_device_3.n",
                "device.serial": "00:1E:06:11:44:44",
                "node.name": "Blue Microphone",
                "display-name": "Blue Microphone",
            }
        ),
        "blue_monitor": FakeGstProperties(
            {
                "object.stable-id": "pipewire_device_3.n.monitor.",
                "node.name": "monitor of Blue Microphone",
                "display-name": "Monitor of Blue Microphone",
                "alsa.card_name": "Blue Microphone",
            }
        ),
        "headset": FakeGstProperties(
            {
                "object.stable-id": "pipewire_device_9.n",
                "node.name": "Headset Microphone",
                "display-name": "Headset Microphone",
            }
        ),
    }


def test_monitor_source_detected_by_stable_id() -> None:
    props, _ = next(iter(pipewire_mics().items()))
    assert is_monitor_source(props, "Blue Microphone") is False
    monitor = pipewire_mics()["blue_monitor"]
    assert is_monitor_source(monitor, "Monitor of Blue Microphone") is True
    # The display name would mislead a weaker heuristic, but the stable id
    # keeps the verdict even if the user renames or the label is missing.
    assert is_monitor_source(monitor, "Blue Microphone") is True


def test_monitor_source_detected_by_display_name_for_alsa_monitors() -> None:
    props = FakeGstProperties({"display-name": "Monitor of Blue Microphone"})
    assert is_monitor_source(props, "Monitor of Blue Microphone") is True
    plain = FakeGstProperties({"display-name": "Blue Microphone"})
    assert is_monitor_source(plain, "Blue Microphone") is False


def test_monitor_detection_is_case_insensitive_and_none_safe() -> None:
    props = FakeGstProperties({"display-name": "MONITOR OF Blue Microphone"})
    assert is_monitor_source(props, props.get_value("display-name")) is True
    assert is_monitor_source(None, "monitor of anything") is True
    assert is_monitor_source(None, "Blue Microphone") is False
    assert is_monitor_source(FakeGstProperties(), "") is False


def test_stable_field_tolerates_non_structure_properties() -> None:
    assert _stable_field(FakeGstProperties({"device.serial": "A1"}), "device.serial") == "A1"
    assert _stable_field(FakeGstProperties(), "device.serial") == ""
    assert _stable_field(None, "device.serial") == ""
    assert _stable_field(object(), "device.serial") == ""


def test_device_identifier_prefers_stable_fields() -> None:
    blue = pipewire_mics()["blue"]
    assert AudioCapture._device_identifier(blue, "Microphone 1") == "device.serial:00:1E:06:11:44:44"
    # With no stable field, the identifier falls back to the structure dump.
    assert AudioCapture._device_identifier(FakeGstProperties(), "Fallback") == "fakeGstStructure()"
    assert AudioCapture._device_identifier(None, "Fallback") == "Fallback"


def test_start_refuses_a_stale_monitor_selection() -> None:
    """A monitor selected by an old profile must be refused with a clear error,
    before any GStreamer pipeline is built."""
    monitor = pipewire_mics()["blue_monitor"]
    device = AudioDevice(
        identifier="node.name:monitor of Blue Microphone",
        name="Monitor of Blue Microphone",
        device=None,
        properties=monitor,
    )
    capture = AudioCapture()
    capture._devices = [device]
    try:
        capture.start("node.name:monitor of Blue Microphone", lambda *_: None, None, lambda _e: None)
    except RuntimeError as exc:
        assert "monitor" in str(exc).casefold()
    else:
        raise AssertionError("opening a monitor source must fail")
    assert capture.pipeline is None


# ------------------------------------------------- issues #157 / #158: the epoch swap and the bus ----

class _FakeElement:
    """Duck-typed GStreamer element: enough for the plain capture pipeline in start()."""

    def set_property(self, _key, _value) -> None:
        pass

    def find_property(self, _key):
        return object()

    def get_property(self, _key):
        return 0

    def connect(self, *_args) -> bool:
        return True

    def link(self, _other) -> bool:
        return True


class _FakePipeline:
    def __init__(self, name: str) -> None:
        self.name = name
        self.states: list = []

    def add(self, _element) -> None:
        pass

    def set_state(self, state) -> int:
        self.states.append(state)
        return 1  # SUCCESS

    def get_bus(self):
        return types.SimpleNamespace(add_signal_watch=lambda: None, connect=lambda *_a: None)


def _fake_capture_gst():
    """A tiny fake Gst module: enough for the plain capture pipeline (never the webrtc route)."""
    gst = types.ModuleType("Gst")
    gst.ElementFactory = types.SimpleNamespace(make=lambda _name: _FakeElement())
    gst.Caps = types.SimpleNamespace(from_string=lambda text: text)
    gst.Pipeline = types.SimpleNamespace(new=_FakePipeline)
    gst.State = types.SimpleNamespace(PLAYING=1, NULL=0, STOPPED=2)
    gst.StateChangeReturn = types.SimpleNamespace(SUCCESS=1, ASYNC=2, NO_PREROLL=3, FAILURE=0)
    gst.SECOND = 1_000_000_000
    return gst


def test_a_mid_chunk_device_epoch_never_sees_a_closed_or_missing_canceller(monkeypatch) -> None:
    """Issue #157: the watcher thread swaps the canceller while the capture thread processes.

    The old swap set canceller=None, closed the old instance and only THEN built the replacement
    (DTLN loads two ONNX sessions inside that window): a chunk that passed the not-None check
    could use a closed canceller, and chunks arriving during the build window passed raw. The
    replacement is now built first and published under one lock; the old canceller stays live
    until the new one is ready.
    """

    class FakeCanceller:
        """Slow to build (stands in for DTLN's two ONNX sessions); loud about closed use."""

        instances: list = []

        def __init__(self) -> None:
            self.closed = False
            self.closed_used = 0
            time.sleep(0.02)
            FakeCanceller.instances.append(self)

        def process(self, mic, ref):
            if self.closed:
                self.closed_used += 1
            return np.asarray(mic, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(audio_mod, "EchoCanceller", FakeCanceller)
    cap = AudioCapture()
    cap._echo_mode = "voxa"
    first = FakeCanceller()
    cap.canceller = first
    cap._canceller_enabled = True
    cap._ref_ring = ReferenceRing(48000)
    cap._ref_ring.append(np.full(4800, 0.05, dtype=np.float32))
    cap._mic_counter = 0

    stats = {"none_seen": 0, "errors": []}
    stop = threading.Event()
    chunk = b"\x00\x00" * 320  # 20 ms of PCM

    def capture_loop() -> None:
        while not stop.is_set():
            if cap.canceller is None:
                stats["none_seen"] += 1
            try:
                cap._mix_or_passthrough(chunk)
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(repr(exc))

    worker = threading.Thread(target=capture_loop, daemon=True)
    worker.start()
    for _ in range(4):
        cap.begin_epoch(reason="test")
    stop.set()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert stats["errors"] == []
    assert stats["none_seen"] == 0  # no raw-passthrough window while the swap was in flight
    assert cap.epoch == 4
    assert all(inst.closed_used == 0 for inst in FakeCanceller.instances)
    assert cap.canceller is FakeCanceller.instances[-1]
    assert cap.canceller is not None and not cap.canceller.closed
    assert first.closed  # the predecessor was closed exactly once, after the replacement published


def test_a_bus_error_tears_the_pipeline_down_even_if_the_app_callback_raises(monkeypatch) -> None:
    """Issue #158: _on_bus_error called the app's _on_error unguarded - a callback that raised
    skipped stop() entirely, leaving the session with a dead pipeline and no way back."""
    monkeypatch.setattr(audio_mod, "_ensure_gstreamer", _fake_capture_gst)
    cap = AudioCapture()
    pipeline = _FakePipeline("voxa-capture")
    cap.pipeline = pipeline
    seen: list[str] = []

    def app_callback(detail: str) -> None:
        seen.append(detail)
        raise RuntimeError("the app's handler blew up")

    cap._on_error = app_callback
    message = types.SimpleNamespace(
        parse_error=lambda: (types.SimpleNamespace(message="boom"), None))
    cap._on_bus_error(None, message)  # the guard must swallow the callback's failure
    assert seen == ["boom"]
    assert pipeline.states == [0]  # the pipeline was driven to NULL ...
    assert cap.pipeline is None  # ... and stop() ran regardless


def test_eos_uses_the_same_failure_path_and_start_restores_the_device_watch(monkeypatch) -> None:
    """Issue #158: EOS/starvation rides the same guarded failure path as a bus error, and the
    device watcher the app armed comes back after a bus-error stop() + restart - the old code
    stopped it in stop() and never restarted it, so device epochs silently died for the rest of
    the session."""
    monkeypatch.setattr(audio_mod, "_ensure_gstreamer", _fake_capture_gst)

    def pactl_runner(argv, **_kwargs):
        # A machine with no audio at all: every read answers empty, the watcher stays silent.
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    cap = AudioCapture()
    errors: list[str] = []
    cap._on_error = errors.append
    cap.start_device_watch(runner=pactl_runner)
    assert cap._device_watcher is not None

    # The capture source starves: EOS reaches the app and the pipeline comes down.
    cap.pipeline = _FakePipeline("voxa-capture")
    cap._on_bus_eos(None, None)
    assert errors and "end-of-stream" in errors[0]
    assert cap.pipeline is None  # stop() ran: the watcher halts but is REMEMBERED
    assert cap._device_watcher is None
    assert cap._device_watch_wanted is True

    # The app restarts the microphone: start() re-arms the device watch (the old code did not).
    cap.start("test-mic", lambda *_: None, None, errors.append)
    assert cap._device_watcher is not None
    cap.stop()
    assert cap._device_watcher is None


def test_the_dtln_epoch_builds_off_thread_and_claims_the_owner_at_publish(monkeypatch) -> None:
    """Issue #157: DTLN's two ONNX sessions must not load on the watcher thread (the old code
    built them synchronously inside the swap, with canceller=None and the old instance closed
    around them), and the neural stage now claims the AEC owner like AEC3/WebRTC - the one-owner
    guard used to miss overlapping instances."""
    from voxa import anc

    class FakeDtln:
        def __init__(self, *, claim: bool = True) -> None:
            self.built_on = threading.current_thread().name
            self.claimed = claim
            self.closed = False

        def process(self, mic, ref):
            return np.asarray(mic, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(audio_mod, "DtlnCanceller", FakeDtln)
    cap = AudioCapture()
    cap._echo_mode = "dtln"
    try:
        cap.begin_epoch(reason="test")
        deadline = time.monotonic() + 5.0
        while cap.canceller is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert cap.canceller is not None, "the DTLN builder thread never published"
        assert cap.canceller.built_on == "voxa-dtln-build"  # NOT the watcher or capture thread
        assert cap.canceller.claimed is False  # built unclaimed; the publish step claims it
        assert anc.aec_owner_kind() == "dtln"
    finally:
        canceller = cap.canceller
        cap.stop()
        if canceller is not None:
            anc.release_aec_owner(canceller)


def test_a_foreign_owner_blocks_the_dtln_swap_without_killing_the_builder(monkeypatch) -> None:
    """Issue #157 (vrel4b): a claim that collides with a LIVE owner used to raise out of
    _publish_canceller and kill the voxa-dtln-build thread with the built stage in hand
    ("Exception in thread voxa-dtln-build"). The builder now drops the replacement, keeps
    the live path where it is, and the next epoch - once the path is free - publishes."""
    from voxa import anc

    class FakeDtln:
        instances: list = []

        def __init__(self, *, claim: bool = True) -> None:
            self.claimed = claim
            self.closed = False
            FakeDtln.instances.append(self)

        def process(self, mic, ref):
            return np.asarray(mic, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(audio_mod, "DtlnCanceller", FakeDtln)
    FakeDtln.instances.clear()
    cap = AudioCapture()
    cap._echo_mode = "dtln"

    class Blocker:
        pass

    blocker = Blocker()  # weakref-able: the owner is held by reference, not by name
    anc.claim_aec_owner(blocker, "dtln")  # someone else holds the echo path
    try:
        cap.begin_epoch(reason="test")
        deadline = time.monotonic() + 5.0
        while (not FakeDtln.instances or not FakeDtln.instances[0].closed) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert FakeDtln.instances, "the DTLN builder thread never ran"
        assert FakeDtln.instances[0].closed, "the collision killed the builder thread (no graceful drop)"
        assert anc.aec_owner() is blocker  # the path was NOT stolen from its live owner
        assert cap.canceller is None  # the replacement was dropped, never published

        anc.release_aec_owner(blocker)  # the path is free again: the next epoch publishes
        cap.begin_epoch(reason="test-2")
        deadline = time.monotonic() + 5.0
        while cap.canceller is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert cap.canceller is not None, "the DTLN builder never published after the path freed"
        assert anc.aec_owner_kind() == "dtln"
    finally:
        canceller = cap.canceller
        cap.stop()
        if canceller is not None:
            anc.release_aec_owner(canceller)
        if anc.aec_owner() is not None:
            anc.release_aec_owner(anc.aec_owner())


def test_echo_mode_off_gives_up_the_canceller_claim() -> None:
    """Issue #157 (vrel4b): "off" replaced the canceller without releasing its claim, so the
    next claim - and every test after it - failed on an owner nobody gave up."""
    from voxa import anc

    class CancelledCanceller:
        pass

    cap = AudioCapture()
    canceller = CancelledCanceller()  # weakref-able, like every real canceller
    anc.claim_aec_owner(canceller, "dtln")
    cap.canceller = canceller
    cap.set_echo_mode("off")
    assert cap.canceller is None
    assert anc.aec_owner() is None


def test_stop_gives_up_the_canceller_claim_and_start_reclaims_it(monkeypatch) -> None:
    """Issue #157 (vrel4b): a stopped session left its canceller's claim on the echo path, so
    the next session's claim - and every test after it - failed. stop() now releases it;
    start() re-claims it for the session that is starting (the canceller _prepare_microphone
    built already carries its claim kind)."""
    from voxa import anc

    monkeypatch.setattr(audio_mod, "_ensure_gstreamer", _fake_capture_gst)
    cap = AudioCapture()

    class SessionCanceller:
        def process(self, mic, ref):
            return np.asarray(mic, dtype=np.float32)

    canceller = SessionCanceller()
    anc.claim_aec_owner(canceller, "dtln")  # what _prepare_microphone's build leaves behind
    cap.canceller = canceller
    cap.start("test-mic", lambda *_: None, None, None)
    assert anc.aec_owner() is canceller  # start() re-claimed for the session that is running
    cap.stop()
    assert anc.aec_owner() is None  # the stopped session gave the path up


# ---------------------------------------------------------------------------
# Task vdict8 (issue #188): the echo chain sleeps while idle and wakes with the reply.
# ---------------------------------------------------------------------------


class _FakeClock:
    """A monotonic clock the test drives by hand.

    The capture path (through voxa.audio's ``time``) and the render timeline both read THIS one
    clock, so every alignment between microphone chunks and rendered audio is exact and no test
    ever sleeps.
    """

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _fake_gst_for_samples():
    """A tiny fake Gst module: only what :meth:`AudioCapture._on_sample` touches."""
    gst = types.ModuleType("Gst")
    gst.MapFlags = types.SimpleNamespace(READ=1)
    gst.FlowReturn = types.SimpleNamespace(OK=0, ERROR=-1)
    return gst


def _install_fake_clock(monkeypatch, clock):
    """Point voxa.audio's clock and GStreamer at fakes driven by ``clock``; returns the fake gst."""
    fake_time = types.SimpleNamespace(monotonic=clock, time=clock, sleep=time.sleep)
    monkeypatch.setattr(audio_mod, "time", fake_time)
    gst = _fake_gst_for_samples()
    monkeypatch.setattr(audio_mod, "_ensure_gstreamer", lambda: gst)
    return gst


class _FakeMapped:
    def __init__(self, data: bytes) -> None:
        self.data = data


class _FakeBuffer:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def map(self, _flags):
        return True, _FakeMapped(self._data)

    def unmap(self, _mapped) -> None:
        pass


class _FakeSample:
    def __init__(self, data: bytes) -> None:
        self._buffer = _FakeBuffer(data)

    def get_buffer(self):
        return self._buffer


class _CannedSink:
    """An appsink stand-in: hands out the canned chunks in order, repeating the last when spent."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks) or [_mic_chunk(0)]

    def emit(self, _signal: str):
        chunk = self._chunks.pop(0) if len(self._chunks) > 1 else self._chunks[0]
        return _FakeSample(chunk)


class CountingCanceller:
    """Stands in for the shipping canceller: counts the chunks it is handed and does a fixed,
    measurable amount of spectral work per chunk, so the CPU-budget test has a real chain to
    weigh against the idle path."""

    continuous = False
    delay_samples = 0

    def __init__(self) -> None:
        self.calls = 0
        self._window = np.hanning(int(0.02 * audio_mod.REFERENCE_RATE)).astype(np.float32)

    def process(self, mic, ref):
        self.calls += 1
        mic_f = np.asarray(mic, dtype=np.float32)
        ref_f = np.asarray(ref, dtype=np.float32)
        n = min(mic_f.size, ref_f.size)
        mic_f, ref_f = mic_f[:n], ref_f[:n]
        spec_m = np.fft.rfft(mic_f * self._window[:n])
        spec_r = np.fft.rfft(ref_f * self._window[:n])
        gain = np.clip(np.abs(spec_r) / (np.abs(spec_m) + 1e-6), 0.1, 1.0)
        return np.fft.irfft(spec_m * gain, n=n)[:n].astype(np.float32)


def _mic_chunk(seed: int) -> bytes:
    """20 ms of deterministic microphone noise at the reference rate (320 int16 samples)."""
    rng = np.random.default_rng(seed)
    n = int(0.02 * audio_mod.REFERENCE_RATE)
    return rng.integers(-4000, 4000, size=n, dtype=np.int16).tobytes()


def _gated_capture(clock) -> tuple[AudioCapture, CountingCanceller, list]:
    """A capture wired exactly like the shipping own-render mode, on a hand-driven clock."""
    from voxa.timeline import RenderTimeline

    cap = AudioCapture()
    cap._echo_mode = "voxa"
    canceller = CountingCanceller()
    cap.canceller = canceller
    cap._canceller_enabled = True
    cap.use_own_reference(RenderTimeline(clock=clock))
    delivered: list[tuple[bytes, float]] = []
    cap._on_audio = lambda pcm, level: delivered.append((pcm, level))
    return cap, canceller, delivered


def _feed(cap, clock, n, sink, gst) -> None:
    """Drive ``n`` chunks of 20 ms through the capture callback, one clock tick apart."""
    for _ in range(n):
        clock.now += 0.02
        assert cap._on_sample(sink, None) is gst.FlowReturn.OK


def _render_speech(timeline, clock, seconds: float = 0.6) -> None:
    """Submit loud rendered audio audible AT the current clock moment, so the chunks fed next
    have a live reference window (the pre-roll's windows, which end at the clock moment, stay
    blank: there was no echo to cancel before the reply started)."""
    timeline.submit(np.full(int(seconds * audio_mod.REFERENCE_RATE), 0.3, dtype=np.float32),
                    generation=f"reply-{clock.now:.3f}", path="tts", now=clock.now)


def test_the_echo_chain_sleeps_idle_and_wakes_with_the_reply_and_its_tail(monkeypatch) -> None:
    """Task vdict8 step 2 (issue #188): the expensive per-chunk work - the canceller, the
    reference alignment and the reference window - only runs while there is something to cancel:
    her reply being rendered (the timeline's turn, live through the echo tail) or the pilot
    chirp still resolving. Idle listening keeps the raw microphone flowing to the wake-word path
    and buffers the pre-roll, which the waking chain picks up exactly once."""
    clock = _FakeClock()
    gst = _install_fake_clock(monkeypatch, clock)
    cap, canceller, delivered = _gated_capture(clock)
    sink = _CannedSink([_mic_chunk(0)])

    # Idle: nobody speaks and no reply is rendering. The chain must not run at all, but the raw
    # microphone still reaches the app (the wake-word/VAD path runs on it).
    _feed(cap, clock, 10, sink, gst)
    assert canceller.calls == 0
    assert len(delivered) == 10
    assert cap._echo_chain_needed() is False
    assert cap._preroll_samples == 10 * int(0.02 * audio_mod.REFERENCE_RATE)

    # Her reply starts: the chain wakes, and every chunk with a live reference reaches it. The
    # pre-roll (buffered before the reply) has a blank reference - nothing was playing yet - so
    # it passes through untouched; the live chunks are cleaned.
    cap.timeline.open_turn(now=clock.now)
    _render_speech(cap.timeline, clock)
    _feed(cap, clock, 3, sink, gst)
    assert canceller.calls == 3
    assert cap.timeline.turn_is_live() is True
    assert cap._echo_chain_live is True
    assert cap._preroll_samples == 0  # the wake drained it exactly once

    # The reply ends: the turn is CLOSED but the echo tail (ECHO_TAIL_SECONDS) still needs the
    # chain - the room and the microphone are still carrying the end of what she said.
    cap.timeline.close_turn(now=clock.now)
    _feed(cap, clock, 3, sink, gst)
    assert canceller.calls == 6
    assert cap.timeline.turn_is_live() is True

    # The tail passes: idle again. The chain sleeps and the pre-roll starts refilling.
    clock.now += audio_mod.PREROLL_SECONDS + audio_mod.BLANK_WINDOW_LOG_SECONDS + 1.0
    _feed(cap, clock, 5, sink, gst)
    assert canceller.calls == 6  # frozen: the expired turn wakes nothing
    assert cap._echo_chain_needed() is False
    assert cap._preroll_samples == 5 * int(0.02 * audio_mod.REFERENCE_RATE)

    # A new reply: the chain wakes again and flushes the new pre-roll exactly once.
    cap.timeline.open_turn(now=clock.now)
    _render_speech(cap.timeline, clock)
    _feed(cap, clock, 1, sink, gst)
    assert canceller.calls == 7
    assert cap._preroll_samples == 0
    assert cap.timeline.turn_is_live() is True


def test_the_pre_roll_keeps_at_least_300ms_of_speech_for_the_waking_chain(monkeypatch) -> None:
    """Task vdict8 step 2 (issue #188): the pre-roll ring buffers the raw microphone while the
    chain sleeps, bounded at PREROLL_SECONDS, so the first syllable of the reply is not lost when
    the chain wakes. The flushed chunks are delivered to the app byte-for-byte (their references
    are blank - the reply had not started - so the canceller never sees them)."""
    clock = _FakeClock()
    gst = _install_fake_clock(monkeypatch, clock)
    cap, canceller, delivered = _gated_capture(clock)
    sink = _CannedSink([_mic_chunk(i) for i in range(60)])

    _feed(cap, clock, 30, sink, gst)  # 600 ms of idle audio
    cap_samples = int(0.02 * audio_mod.REFERENCE_RATE)
    assert cap._preroll_samples == int(audio_mod.PREROLL_SECONDS * audio_mod.REFERENCE_RATE)
    assert cap._preroll_samples >= int(0.3 * audio_mod.REFERENCE_RATE)  # >= the first 300 ms
    assert len(cap._preroll) == int(audio_mod.PREROLL_SECONDS * audio_mod.REFERENCE_RATE) // cap_samples

    cap.timeline.open_turn(now=clock.now)
    _render_speech(cap.timeline, clock)
    _feed(cap, clock, 1, sink, gst)  # the wake: flush + the live chunk

    assert canceller.calls == 1  # only the live chunk has a reference; the pre-roll is blank
    assert cap._preroll_samples == 0 and len(cap._preroll) == 0
    flushed = [pcm for pcm, _level in delivered[30:55]]
    assert flushed == [pcm for pcm, _level in delivered[5:30]]  # the newest 25 idle chunks, intact
    assert len(delivered) == 30 + 25 + 1


def test_driving_capture_chunks_never_creates_a_thread(monkeypatch) -> None:
    """Task vdict8 step 5 (issue #188): in the field the Python thread names had reached
    Dummy-29675 after ~11 minutes of idle listening (~40/s = one per capture chunk). The capture
    path must not spawn anything per chunk: the chunk is processed synchronously on the streaming
    thread, and the hearing worker is fed from a bounded ring, not from a thread per chunk."""
    clock = _FakeClock()
    gst = _install_fake_clock(monkeypatch, clock)
    cap, canceller, _delivered = _gated_capture(clock)
    sink = _CannedSink([_mic_chunk(0)])

    threads_before = {t.name for t in threading.enumerate()}
    _feed(cap, clock, 40, sink, gst)  # 40 idle chunks
    cap.timeline.open_turn(now=clock.now)
    _render_speech(cap.timeline, clock)
    _feed(cap, clock, 10, sink, gst)  # 10 live chunks, including the pre-roll flush
    threads_after = {t.name for t in threading.enumerate()}
    assert threads_after == threads_before
    assert canceller.calls > 0  # the chain really ran: the test is not vacuous


def test_ten_seconds_of_idle_capture_costs_a_fraction_of_the_old_chain_cpu(monkeypatch) -> None:
    """Task vdict8 step 5 (issue #188): the CPU-budget smoke test with fake audio.

    The field measured 118 % of one core while idle (IdeaPad, Ryzen 5 5600H, 0.1.13-rc1 Flatpak):
    11.8 CPU-seconds per 10 s of wall time, 94 % of it in the GStreamer streaming thread running
    the always-on echo chain. This test weighs the SAME 10 s of audio driven through the old
    always-on chain against the gated idle path. The owner's real-hardware command:
    ``top -b -n2 -d5 -H -p $(pgrep -f voxa.py)``."""
    clock = _FakeClock()
    gst = _install_fake_clock(monkeypatch, clock)
    n_chunks = int(10.0 / 0.02)  # 10 s of audio at 20 ms per chunk

    # The old behaviour: no gate - the chain ran on every chunk, idle or not.
    cap_old, old_canceller, _old_delivered = _gated_capture(clock)
    cap_old._echo_chain_needed = lambda: True
    sink_old = _CannedSink([_mic_chunk(0)])
    cpu_old = 0.0
    # This thread only: threads left by earlier tests must not count as capture work.
    t0 = time.thread_time()
    for i in range(n_chunks):
        if i % 20 == 0:
            _render_speech(cap_old.timeline, clock, seconds=0.5)
        clock.now += 0.02
        assert cap_old._on_sample(sink_old, None) is gst.FlowReturn.OK
    cpu_old = time.thread_time() - t0
    assert old_canceller.calls == n_chunks  # the old path really cleaned every chunk

    # The gated idle path: the same 10 s of audio, the chain asleep.
    cap_idle, idle_canceller, _idle_delivered = _gated_capture(clock)
    sink_idle = _CannedSink([_mic_chunk(0)])
    clock.now = 200.0
    cpu_idle = 0.0
    t0 = time.thread_time()
    _feed(cap_idle, clock, n_chunks, sink_idle, gst)
    cpu_idle = time.thread_time() - t0
    assert idle_canceller.calls == 0

    # The idle path is a small fraction of the old figure - and a rounding error against the
    # field's 11.8 CPU-seconds per 10 s (the old figure's own per-chunk work is what this
    # machine-independent ratio measures).
    assert cpu_idle < cpu_old / 4.0
    assert cpu_idle < 1.0  # generous ceiling: the old figure was 11.8 s per 10 s of wall time


def test_the_blank_reference_window_log_is_rate_limited(monkeypatch) -> None:
    """Task vdict8 step 4 (issue #165): the field measured ~60 "reference window blank" lines
    per second with idle capture - one per chunk, from the capture thread. The diagnostic is
    still worth having, but it is now rate-limited to at most one line per
    BLANK_WINDOW_LOG_SECONDS, and the suppressed count rides along in that one line."""
    clock = _FakeClock()
    gst = _install_fake_clock(monkeypatch, clock)

    class FakeLog:
        def __init__(self) -> None:
            self.infos: list[str] = []

        def info(self, msg, *args) -> None:
            self.infos.append(msg % args if args else msg)

        def debug(self, *args, **kwargs) -> None:
            pass

        def warn(self, *args, **kwargs) -> None:
            pass

        def error(self, *args, **kwargs) -> None:
            pass

        def critical(self, *args, **kwargs) -> None:
            pass

        def exception(self, *args, **kwargs) -> None:
            pass

    FakeLog.warning = FakeLog.warn

    fake_log = FakeLog()
    monkeypatch.setattr(audio_mod, "log", fake_log)
    cap, canceller, _delivered = _gated_capture(clock)
    sink = _CannedSink([_mic_chunk(0)])

    # Rendered audio from 10 s ago: the timeline is not empty, but no reference window overlaps
    # the chunks arriving now - every one of them is blank.
    cap.timeline.submit(np.full(int(0.6 * audio_mod.REFERENCE_RATE), 0.3, dtype=np.float32),
                        generation="stale", path="tts", now=clock.now - 10.0)
    cap.timeline.open_turn(now=clock.now)  # the chain runs: the turn is live
    _feed(cap, clock, 50, sink, gst)

    blank_lines = [m for m in fake_log.infos if "reference window blank" in m]
    assert len(blank_lines) == 1  # one line, not one per chunk (the old figure: ~60/s)
    assert cap._blank_log_suppressed == 49  # 1 blank window per chunk x 50 chunks - 1 logged
    assert canceller.calls == 0  # a blank reference is silence: the canceller is never fed a lie


def test_a_failed_residual_mask_is_rebuilt_for_the_next_turn() -> None:
    """Issue #170: a mask failure used to disable the residual stage for the WHOLE session,
    until an epoch/mode change. It now degrades that turn only: the stage stays down for the
    rest of the failed turn - not one retry inside it, which a deterministic failure would
    turn into a rebuild/raise/warn every frame - and the next turn of hers gets a fresh mask."""
    from voxa.refmask import LockedResidualMask
    from voxa.timeline import RenderTimeline

    clock = _FakeClock()
    cap = AudioCapture()
    cap.set_echo_mode("voxa")
    cap.use_own_reference(RenderTimeline(sample_rate=audio_mod.REFERENCE_RATE, clock=clock))
    assert isinstance(cap._residual_mask, LockedResidualMask)

    class BrokenMask:
        def set_running_erle(self, _erle_db: float) -> None:
            return None

        def process(self, _out, _ref):
            raise RuntimeError("model exploded")

    cap._residual_mask = BrokenMask()
    cleaned = _mic_chunk(3)
    ref = np.zeros(int(0.02 * audio_mod.REFERENCE_RATE), dtype=np.float64)
    timeline = cap.timeline
    assert timeline is not None

    # Her reply is live: the broken mask fails, the stage hands the canceller's bytes back and
    # goes down for the rest of THIS turn.
    timeline.open_turn(now=clock.now)
    assert cap._residual_stage(cleaned, cleaned, ref) == cleaned
    assert cap._residual_mask is None
    assert cap._residual_retry is True
    # The same turn never retries: the mask stays down until a DIFFERENT turn opens.
    assert cap._residual_stage(cleaned, cleaned, ref) == cleaned
    assert cap._residual_mask is None

    # The next turn of hers: the stage rebuilds a fresh mask and works again.
    clock.now += 0.1
    timeline.open_turn()
    out = cap._residual_stage(cleaned, cleaned, ref)
    assert isinstance(cap._residual_mask, LockedResidualMask)
    assert len(out) == len(cleaned)  # the rebuilt stage still returns exactly len(chunk) bytes


def test_a_reference_pipeline_that_will_not_start_reports_through_on_error() -> None:
    """Issue #165: _start_reference ignored the set_state(PLAYING) result and held the pipeline
    as if it were live, so the canceller could run with zero/stale reference while the app
    believed cancellation was active. A failed start now surfaces through on_error and keeps no
    half-dead reference pipeline; a start that succeeds still keeps it."""
    errors: list[str] = []
    state = {"fail": True}

    class Element:
        def set_property(self, *_args) -> None:
            return None

        def find_property(self, _key):
            return object()

        def connect(self, *_args, **_kwargs) -> bool:
            return True

        def link(self, _other) -> bool:
            return True

    class Pipeline:
        def __init__(self, name: str) -> None:
            self.name = name

        def add(self, _element) -> None:
            return None

        def set_state(self, _state) -> int:
            return 0 if state["fail"] else 1  # FAILURE, else SUCCESS

    def fake_gst():
        return types.SimpleNamespace(
            ElementFactory=types.SimpleNamespace(make=lambda _name: Element()),
            Caps=types.SimpleNamespace(from_string=lambda _caps: None),
            Pipeline=types.SimpleNamespace(new=Pipeline),
            State=types.SimpleNamespace(PLAYING="playing", NULL="null"),
            StateChangeReturn=types.SimpleNamespace(SUCCESS=1, ASYNC=2, NO_PREROLL=3, FAILURE=0),
            SECOND=1000,
        )

    cap = AudioCapture()
    cap._on_error = errors.append
    cap.reference_source = "alsa_output.monitor"
    cap._start_reference(fake_gst())
    assert cap._ref_pipeline is None
    assert len(errors) == 1 and "echo reference unavailable" in errors[0]

    state["fail"] = False
    cap._start_reference(fake_gst())
    assert cap._ref_pipeline is not None  # the guard does not over-correct: a live start is kept
    assert len(errors) == 1


# ------------------------------------------------- issue #167: the watcher's pulse, retry, cost ----

def _vrel12_daemon(default_sink: str):
    """A scripted read-only pactl whose only facts are the default sink and source."""

    def runner(argv, **_kwargs):
        out = ""
        if "get-default-sink" in argv:
            out = default_sink
        elif "get-default-source" in argv:
            out = "alsa_input.usb-mic.analog-stereo"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    return runner


def test_a_pulse_wake_polls_at_once_and_the_wake_is_consumed() -> None:
    """Issue #167: the wake event must end the wait immediately and be cleared before the poll.

    The old loop waited on the stop event with `True` - a 1.0 s wait - once a wake was set, never
    cleared the wake in the loop body, and a wake arriving mid-wait did not shorten the current
    wait at all: with poll_seconds=30 a pulse event left the watcher waiting out the whole wait.
    """
    polls: list[float] = []
    watcher = DeviceWatcher(None, runner=_vrel12_daemon("alsa_output.a"), poll_seconds=30.0)
    watcher.poll_once()  # the baseline read
    real_poll = watcher.poll_once

    def counted() -> dict | None:
        polls.append(time.monotonic())
        return real_poll()

    watcher.poll_once = counted
    watcher.start()
    time.sleep(0.2)  # let the watch thread enter its long wait
    wake_at = time.monotonic()
    watcher._wake.set()
    try:
        deadline = wake_at + 1.0
        while time.monotonic() < deadline and not polls:
            time.sleep(0.01)
        assert polls, "a wake event must poll the device at once, not after the long wait"
        time.sleep(0.2)
        assert not watcher._wake.is_set(), (
            "the wake must be cleared before the poll, so the loop waits poll_seconds again "
            "instead of degrading into a 1 s stop-event wait for good")
    finally:
        watcher.stop()


def test_idle_device_watch_reuses_one_pool_and_keeps_the_thread_count_flat(monkeypatch) -> None:
    """vc188 (#188): the watcher polls every couple of seconds; every poll used to build a
    fresh four-thread pool, so threads churned while the app sat idle (a field report saw
    them stack up as Dummy-NNNN). One pool for the process: many polls start at most four
    pactl workers, and the live thread count stays flat."""
    started: list[str] = []
    original_start = threading.Thread.start

    def counted_start(self) -> None:
        started.append(self.name)
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", counted_start)
    baseline = len(threading.enumerate())
    watcher = DeviceWatcher(None, runner=_vrel12_daemon("alsa_output.a"), poll_seconds=0.05)
    for _ in range(12):
        watcher.poll_once()
    pactl = [name for name in started if name.startswith("voxa-pactl")]
    assert len(pactl) <= 4, f"a fresh pool per poll churned threads: {pactl}"
    assert len(threading.enumerate()) <= baseline + 4


def test_a_failed_device_change_is_retried_on_the_next_poll() -> None:
    """Issue #167: a change whose on_change raised was logged and LOST - the snapshot had already
    moved to the new state, so no later poll ever saw a change again. The undelivered change is
    now retained and retried on the next poll."""
    attempts: list[dict] = []

    def flaky(change: dict) -> None:
        attempts.append(change)
        if len(attempts) == 1:
            raise RuntimeError("transient epoch failure")

    watcher = DeviceWatcher(flaky, runner=_vrel12_daemon("alsa_output.a"), poll_seconds=0.05)
    assert watcher.poll_once() is None  # the baseline read only
    watcher.runner = _vrel12_daemon("alsa_output.b")  # the user switches the output
    assert watcher.poll_once() is not None  # change detected; the callback fails; nothing is lost
    assert len(attempts) == 1
    assert watcher.poll_once() is not None  # the next poll RETRIES the failed epoch
    assert len(attempts) == 2
    assert watcher.poll_once() is None  # delivered: repeats do not re-fire
    assert watcher.changes == 1


def test_an_undelivered_change_that_moves_on_is_superseded_not_dropped() -> None:
    """Issue #167: while a failed epoch is pending the output can move again. The watcher keeps
    ONE pending change - from the last state the app can be sure it knows to the CURRENT one - so
    the callback still lands on the present device."""
    attempts: list[dict] = []

    def flaky(change: dict) -> None:
        attempts.append(change)
        if len(attempts) < 2:
            raise RuntimeError("transient epoch failure")

    watcher = DeviceWatcher(flaky, runner=_vrel12_daemon("alsa_output.a"), poll_seconds=0.05)
    watcher.poll_once()  # baseline A
    watcher.runner = _vrel12_daemon("alsa_output.b")
    watcher.poll_once()  # A->B detected; callback #1 fails
    watcher.runner = _vrel12_daemon("alsa_output.c")
    change = watcher.poll_once()  # the output moved again: the pending change is superseded
    assert change is not None
    assert change["from"].sink == "alsa_output.a"  # the last state the app certainly knows
    assert change["to"].sink == "alsa_output.c"
    assert len(attempts) == 2  # the superseded change is delivered, and this time it succeeds
    assert watcher.changes == 2  # two epochs were DETECTED


def test_the_four_snapshot_reads_run_in_parallel() -> None:
    """Issue #167: one poll used to run four pactl calls one after another, each with a 6 s
    timeout ceiling, so a poll could cost four times the ceiling. The reads now run together: the
    poll's total time is the SLOWEST single read, not the sum. A barrier only completes when all
    four reads are in flight at the same time; sequential reads time it out and fail."""
    barrier = threading.Barrier(4, timeout=5.0)

    def runner(argv, **_kwargs):
        barrier.wait()
        out = ""
        if "get-default-sink" in argv:
            out = "alsa_output.a"
        elif "get-default-source" in argv:
            out = "alsa_input.a"
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    snap = device_snapshot(runner=runner)
    assert snap is not None and snap.sink == "alsa_output.a"
