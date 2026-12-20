from __future__ import annotations

import threading
import time
import types
from typing import Any

import numpy as np

import voxa.audio as audio_mod
from voxa.audio import AudioCapture, AudioDevice, ReferenceRing, _stable_field, is_monitor_source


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
