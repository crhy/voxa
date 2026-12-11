"""Task vxr1 (issue #72): the rc4 echo pilot must never keep holding the speakers.

rc4 (9b1af7b3) showed "Speaking…" and made no sound. ``SpeechService.render_pilot()`` passed
``pipeline.get_clock().get_time() + 3 * Gst.SECOND`` to ``bus.timed_pop_filtered()``. That
argument is a TIMEOUT duration, not an absolute clock time, so the pilot's bus wait was
decades long: a pilot whose EOS never arrived (the live stuck, corked sound-server stream)
kept its pipeline and its stream alive forever, and nothing in the reply path ever cancelled
it. These tests fail on that base and pass once the pilot's bus wait is a real timeout, its
pipeline is always set to NULL, and a reply that starts cancels a still-running pilot.
"""

from __future__ import annotations

import threading
import time

from voxa import speech as speech_mod
from voxa.speech import SpeechService
from voxa.timeline import RenderTimeline

# What a live pipeline clock reads: seconds since boot/epoch in ns - a huge number, NOT a
# duration. The rc4 bug fed exactly this kind of value to timed_pop_filtered as its timeout.
LIVE_CLOCK_NS = 1_770_000_000 * 1_000_000_000
GST_SECOND = 1_000_000_000


class _FakeState:
    NULL = "null"
    READY = "ready"
    PLAYING = "playing"


class _FakeStateChangeReturn:
    FAILURE = "failure"
    ASYNC = "async"
    SUCCESS = "success"


class _FakeMessageType:
    EOS = 1 << 12
    ERROR = 1 << 13


class _FakeElementFactory:
    @staticmethod
    def make(_kind: str, _name: str):
        # A machine without the limiter element: the pilot plays uncapped, like rc4 does here.
        return None


class _FakeBuffer:
    @staticmethod
    def new_wrapped(data: bytes):
        return ("buffer", bytes(data))


class _FakeEvent:
    @staticmethod
    def new_eos():
        return ("eos",)


def make_fake_gst(pipeline) -> type:
    """A Gst stand-in whose parse_launch hands back ``pipeline`` - no sound server, no devices."""

    class FakeGst:
        SECOND = 1_000_000_000
        State = _FakeState
        StateChangeReturn = _FakeStateChangeReturn
        MessageType = _FakeMessageType
        ElementFactory = _FakeElementFactory
        Buffer = _FakeBuffer
        Event = _FakeEvent

        @staticmethod
        def parse_launch(_description: str):
            return pipeline

    return FakeGst


class FakeClock:
    def get_time(self) -> int:
        return LIVE_CLOCK_NS


class FakeBus:
    """A GStreamer bus. ``deliver_eos=False`` models the live stuck sink: EOS never arrives."""

    def __init__(self, deliver_eos: bool = True) -> None:
        self.timeouts: list[int] = []
        self._deliver_eos = deliver_eos
        self._release = threading.Event()

    def timed_pop_filtered(self, timeout: int, _mask: int):
        self.timeouts.append(int(timeout))
        if self._deliver_eos:
            return object()
        self._release.wait()
        return None

    def release(self) -> None:
        self._release.set()


class FakeAppSrc:
    def __init__(self) -> None:
        self.pushed: list = []
        self.eos = 0
        self.fail_with: BaseException | None = None

    def emit(self, _signal: str, buffer=None):
        if self.fail_with is not None:
            raise self.fail_with
        self.pushed.append(buffer)
        return 0

    def send_event(self, _event) -> bool:
        self.eos += 1
        return True


class FakeSink:
    def get_static_pad(self, _name: str):
        # No pad: the reference tap fails gracefully ("nothing feeds the sink to tap"),
        # exactly like a pipeline the tap cannot rewire. The tap is not what these test.
        return None


_DEFAULT_CLOCK = object()  # a fresh FakeClock per pipeline unless the test passes one (or None)


class FakePipeline:
    def __init__(self, bus: FakeBus, clock: FakeClock | None | object = _DEFAULT_CLOCK) -> None:
        self._bus = bus
        self._clock = FakeClock() if clock is _DEFAULT_CLOCK else clock
        self.states: list = []
        self.appsrc = FakeAppSrc()
        self.sink = FakeSink()

    def get_by_name(self, name: str):
        return {"source": self.appsrc, "sink": self.sink}.get(name)

    def set_state(self, state):
        self.states.append(state)
        return _FakeStateChangeReturn.ASYNC

    def get_clock(self):
        return self._clock

    def get_bus(self):
        return self._bus


def make_service(monkeypatch, pipeline: FakePipeline) -> tuple[SpeechService, RenderTimeline]:
    monkeypatch.setattr(speech_mod, "Gst", make_fake_gst(pipeline))
    timeline = RenderTimeline()
    service = SpeechService()
    service.attach_render_timeline(timeline)
    return service, timeline


def wait_for(condition, timeout: float = 5.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval)
    return condition()


def test_the_pilot_bus_wait_is_a_duration_not_an_absolute_clock_time(monkeypatch) -> None:
    """Step 4: timed_pop_filtered must get a 3-second TIMEOUT, never get_clock().get_time()+3s.

    On rc4's base the argument is the live clock reading (~1.77e18 ns) plus 3 s: the pilot
    waits decades, its pipeline is never set to NULL, and the chirp's sound-server stream
    outlives the conversation.
    """
    bus = FakeBus(deliver_eos=True)
    pipeline = FakePipeline(bus)
    service, _timeline = make_service(monkeypatch, pipeline)
    service.render_pilot()
    assert wait_for(lambda: bus.timeouts), "the pilot never waited on its bus"
    timeout = bus.timeouts[0]
    assert 0 < timeout <= 3 * GST_SECOND, (
        f"timed_pop_filtered got {timeout} ns: that is an absolute clock time "
        "(get_clock().get_time() + 3 s), not a 3-second timeout duration"
    )
    assert wait_for(lambda: pipeline.states and pipeline.states[-1] == _FakeState.NULL), (
        f"the pilot's pipeline was left in {pipeline.states[-1]!r}, never set to NULL"
    )


def test_a_reply_start_cancels_a_pilot_that_never_reached_eos(monkeypatch) -> None:
    """Step 2: a pilot still running when a reply starts must not keep the output.

    The live stuck sink never delivered EOS, so on rc4's base the pilot thread sat in the bus
    wait forever, its pipeline stayed PLAYING with its corked sound-server stream, and the
    reply that followed had no clean output to start on. speak() calls stop() first: after it,
    the pilot's pipeline must be NULL and its render generation must not stay open on "pilot".
    """
    bus = FakeBus(deliver_eos=False)
    pipeline = FakePipeline(bus)
    service, timeline = make_service(monkeypatch, pipeline)
    service.render_pilot()
    pilot_generation = service._generation
    assert pilot_generation is not None, "the pilot opened no render generation"
    assert timeline.generation(pilot_generation).state == "open"
    try:
        service.stop()  # what speak() does the moment a reply starts
        assert pipeline.states[-1] == _FakeState.NULL, (
            f"the pilot's pipeline is still {pipeline.states[-1]!r}: a reply starting over a "
            "stuck pilot leaves the reply's pipeline unable to take the output"
        )
        assert timeline.generation(pilot_generation).state != "open", (
            "the render generation is stuck on the pilot"
        )
        assert service._generation is None
    finally:
        bus.release()


def test_the_pilot_does_not_need_a_pipeline_clock(monkeypatch) -> None:
    """rc4 also read ``pipeline.get_clock()`` before the pipeline was PLAYING: it can be None.

    The fixed pilot needs no clock at all; on any base the pilot must still end NULL instead of
    dying on an AttributeError the chirp then never plays.
    """
    bus = FakeBus(deliver_eos=True)
    pipeline = FakePipeline(bus, clock=None)
    service, _timeline = make_service(monkeypatch, pipeline)
    service.render_pilot()
    assert wait_for(lambda: bus.timeouts), "the pilot never waited on its bus"
    assert wait_for(lambda: pipeline.states and pipeline.states[-1] == _FakeState.NULL)


def test_the_pilot_thread_survives_a_failed_push(monkeypatch) -> None:
    """The chirp's error path must not kill the pilot thread.

    rc4's ``render_pilot`` logged through ``log``, a name speech.py does not define (the module
    logger is ``LOGGER``): when the push or the pipeline failed, the handler itself raised
    NameError and the pilot thread died - the base run of this very test shows it. A failed
    chirp is logged and the pipeline torn down; the thread lives.
    """
    import threading

    deaths: list[BaseException] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: deaths.append(args.exc_value))
    bus = FakeBus(deliver_eos=True)
    pipeline = FakePipeline(bus)
    pipeline.appsrc.fail_with = RuntimeError("the sound server rejected the chirp")
    service, _timeline = make_service(monkeypatch, pipeline)
    service.render_pilot()
    assert wait_for(lambda: pipeline.states and pipeline.states[-1] == _FakeState.NULL), (
        "the failed pilot's pipeline was never torn down"
    )
    assert not deaths, f"the pilot thread died instead of logging: {deaths!r}"