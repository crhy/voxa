"""Long recordings streamed, cancelled and saved safely (crhy/voxa#195).

A two-hour fixture is decoded by the real ffmpeg in bounded chunks; the model is
a stub. Every test below failed on the old handler: it buffered the whole decode,
clobbered an existing notes file, abandoned the decoder at the registry's 15 s and
announced success for a truncated decode.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from voxa.agent.intents import ToolCall, route_spoken
from voxa.agent.tools import transcribe_file as tf
from voxa.agent.transcribe_file import CHUNK_BYTES

FIXTURES = Path(__file__).resolve().parent.parent / "build" / "vc195-test"


def _recording(path: Path, seconds: int) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", str(seconds), str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def two_hour_wav() -> Path:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / "rehearsal.wav"
    if not path.exists():
        _recording(path, 7200)
    yield path
    shutil.rmtree(FIXTURES, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_jobs():
    yield
    tf._ACTIVE.clear()
    tf._PARTIAL = None


def _stub_sizes(seen: list[int], text: str = "word "):
    def stub(pcm: bytes) -> str:
        seen.append(len(pcm))
        return text

    return stub


def test_a_two_hour_recording_buffers_no_more_than_a_ten_minute_one(two_hour_wav: Path, tmp_path: Path, monkeypatch) -> None:
    ten_minute = _recording(tmp_path / "short.wav", 600)
    monkeypatch.setattr(tf, "transcriber", _stub_sizes([]))

    def peak_of(source: Path) -> tuple[int, int]:
        sizes: list[int] = []
        monkeypatch.setattr(tf, "transcriber", _stub_sizes(sizes))
        monkeypatch.setattr(tf, "_locate", lambda name, folder: str(source))
        tracemalloc.start()
        result = tf._transcribe_handler({"name": source.stem})
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert result.ok
        return peak, len(sizes)

    short_peak, short_pieces = peak_of(ten_minute)
    long_peak, long_pieces = peak_of(two_hour_wav)

    assert long_pieces == 240, "two hours is 240 pieces of thirty seconds"
    assert short_pieces == 20
    assert long_peak <= short_peak * 3 + CHUNK_BYTES, (
        f"the two-hour run peaked at {long_peak} bytes against the ten-minute "
        f"run's {short_peak}: the decode is not streamed"
    )


def test_an_existing_note_survives_and_a_new_name_is_chosen(tmp_path: Path, monkeypatch) -> None:
    source = _recording(tmp_path / "rehearsal.wav", 60)
    existing = tmp_path / "rehearsal.txt"
    existing.write_bytes(b"ORIGINAL NOTES\n")
    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(source))
    monkeypatch.setattr(tf, "transcriber", _stub_sizes([]))

    result = tf._transcribe_handler({"name": "rehearsal"})

    assert result.ok
    assert existing.read_bytes() == b"ORIGINAL NOTES\n"
    saved = tmp_path / "rehearsal (2).txt"
    assert saved.exists(), f"the text went to {result.speech}"
    assert "rehearsal (2).txt" in result.speech
    assert saved.read_text().startswith("word")


def test_two_recordings_with_one_stem_keep_their_own_text(tmp_path: Path, monkeypatch) -> None:
    first = _recording(tmp_path / "rehearsal.wav", 60)
    second = tmp_path / "rehearsal.mp4"
    shutil.copy(first, second)
    targets = iter([str(first), str(second)])
    monkeypatch.setattr(tf, "_locate", lambda name, folder: next(targets))
    monkeypatch.setattr(tf, "transcriber", _stub_sizes([]))

    one = tf._transcribe_handler({"name": "rehearsal"})
    two = tf._transcribe_handler({"name": "rehearsal"})

    assert one.ok and two.ok
    assert (tmp_path / "rehearsal.txt").exists()
    assert (tmp_path / "rehearsal (2).txt").exists()
    assert "rehearsal.txt" in one.speech and "rehearsal (2).txt" in two.speech


def test_two_transcriptions_finishing_together_take_two_names(tmp_path: Path, monkeypatch) -> None:
    first = _recording(tmp_path / "rehearsal.wav", 60)
    second = tmp_path / "rehearsal.mp4"
    shutil.copy(first, second)
    targets = iter([str(first), str(second)])
    lock = threading.Lock()
    chosen: list[str] = []

    def locate(name: str, folder: str) -> str:
        with lock:
            path = next(targets)
            chosen.append(path)
        return path

    barrier = threading.Barrier(2, timeout=10)

    def together(pcm: bytes) -> str:
        barrier.wait()
        return "word "

    monkeypatch.setattr(tf, "_locate", locate)
    monkeypatch.setattr(tf, "transcriber", together)

    results: list = []
    threads = [
        threading.Thread(target=lambda: results.append(tf._transcribe_handler({"name": "rehearsal"}))),
        threading.Thread(target=lambda: results.append(tf._transcribe_handler({"name": "rehearsal"}))),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert all(result.ok for result in results), [result.speech for result in results]
    names = {path.name for path in (tmp_path / "rehearsal.txt", tmp_path / "rehearsal (2).txt")}
    assert (tmp_path / "rehearsal.txt").exists() and (tmp_path / "rehearsal (2).txt").exists()
    assert names == {"rehearsal.txt", "rehearsal (2).txt"}
    assert len({path for path in chosen}) == 2


def test_a_decoder_that_dies_after_good_sound_is_a_failure_with_a_partial(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "raw.pcm"
    raw.write_bytes(b"\x00" * (3 * CHUNK_BYTES + 50_000))
    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(tmp_path / "rehearsal.wav"))
    monkeypatch.setattr(tf, "transcriber", _stub_sizes([]))
    monkeypatch.setattr(tf, "_decode_command", lambda source: ["sh", "-c", f"cat '{raw}'; exit 3"])

    result = tf._transcribe_handler({"name": "rehearsal"})

    assert not result.ok
    assert "cut off" in result.speech
    assert tf._PARTIAL is not None and len(tf._PARTIAL.texts) == 4
    assert tf._ACTIVE == [], "the decoder must be reaped, not abandoned"
    assert not (tmp_path / "rehearsal.txt").exists(), "a truncated decode is not published"


def test_a_short_final_chunk_is_transcribed_and_published(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "raw.pcm"
    tail = 100_000
    raw.write_bytes(b"\x00" * (3 * CHUNK_BYTES + tail))
    sizes: list[int] = []
    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(tmp_path / "rehearsal.wav"))
    monkeypatch.setattr(tf, "transcriber", _stub_sizes(sizes))
    monkeypatch.setattr(tf, "_decode_command", lambda source: ["sh", "-c", f"cat '{raw}'"])

    result = tf._transcribe_handler({"name": "rehearsal"})

    assert result.ok
    assert sizes == [CHUNK_BYTES, CHUNK_BYTES, CHUNK_BYTES, tail]
    assert (tmp_path / "rehearsal.txt").exists()


def test_a_full_disk_fails_honestly_and_cleans_up(tmp_path: Path, monkeypatch) -> None:
    source = _recording(tmp_path / "rehearsal.wav", 60)
    real_run = tf._run

    def run(command, stdin=None, check=True, timeout=6):
        if command[2].startswith("cat >"):
            raise OSError(28, "No space left on device")
        return real_run(command, stdin=stdin, check=check, timeout=timeout)

    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(source))
    monkeypatch.setattr(tf, "transcriber", _stub_sizes([]))
    monkeypatch.setattr(tf, "_run", run)

    result = tf._transcribe_handler({"name": "rehearsal"})

    assert not result.ok
    assert "space" in result.speech.lower()
    assert list(tmp_path.glob(".transcribe-*")) == []
    assert tf._ACTIVE == []


def test_a_model_that_breaks_keeps_the_partial_and_can_be_asked_for(tmp_path: Path, monkeypatch) -> None:
    source = _recording(tmp_path / "rehearsal.wav", 90)
    calls: list[int] = []

    def flaky(pcm: bytes) -> str:
        calls.append(len(pcm))
        if len(calls) == 2:
            raise RuntimeError("model died")
        return "good "

    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(source))
    monkeypatch.setattr(tf, "transcriber", flaky)

    result = tf._transcribe_handler({"name": "rehearsal"})

    assert not result.ok
    assert "model failed" in result.speech
    assert tf._PARTIAL is not None and tf._PARTIAL.texts == ["good "]

    kept = tf._keep_partial_handler({})
    assert kept.ok
    assert "rehearsal.txt" in kept.speech
    text = (tmp_path / "rehearsal.txt").read_text()
    assert text.startswith("[Incomplete")
    assert "good" in text


def test_cancelling_stops_the_decoder_within_two_seconds(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "raw.pcm"
    raw.write_bytes(b"\x00" * (3 * CHUNK_BYTES))
    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(tmp_path / "rehearsal.wav"))
    monkeypatch.setattr(tf, "_decode_command", lambda src: ["sh", "-c", f"cat '{raw}'"])

    def patient(pcm: bytes) -> str:
        for _ in range(300):
            if any(job.cancel.is_set() for job in tf._ACTIVE):
                return "word "
            time.sleep(0.02)
        return "word "

    monkeypatch.setattr(tf, "transcriber", patient)

    outcome: dict[str, object] = {}

    def run() -> None:
        outcome["result"] = tf._transcribe_handler({"name": "rehearsal"})

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.4)
    assert tf.cancel_active() == 1
    thread.join(timeout=2.0)

    assert not thread.is_alive(), "cancellation must land within two seconds"
    result = outcome["result"]
    assert not result.ok
    assert "stopped" in result.speech.lower()
    assert tf._PARTIAL is not None and tf._PARTIAL.texts
    assert tf._PARTIAL.proc is None, "the decoder must be reaped"
    assert tf._ACTIVE == []


CANCEL_WAYS = [
    "cancel transcription",
    "cancel the transcription",
    "cancel my transcription",
    "stop transcribing",
    "stop the transcription",
    "end the transcription",
    "abort the transcription",
    "stop the recording",
    "cancel the recording",
    "stop transcribing now",
    "stop the recording now",
]

KEEP_WAYS = [
    "keep what you have",
    "keep the partial",
    "keep the partial transcription",
    "keep the partial transcript",
    "save what you have",
    "save the partial",
    "keep the incomplete transcription",
    "keep the incomplete transcript",
    "save the incomplete transcription",
    "save the partial transcript",
]

NOT_A_CANCEL = [
    "stop the music",
    "stop the video",
    "cancel my reminder",
    "cancel my timer",
    "cancel my alarm",
    "stop the radio",
    "cancel the focus session",
    "cancel my dentist appointment",
    "turn off the lights",
    "transcribe the meeting recording",
    "what did we decide",
    "keep the milk list",
]


@pytest.mark.parametrize("said", CANCEL_WAYS)
def test_eleven_ways_of_stopping_it(said: str) -> None:
    assert route_spoken(said)[0] == ToolCall("cancel_transcription", {})


@pytest.mark.parametrize("said", KEEP_WAYS)
def test_ten_ways_of_keeping_the_partial(said: str) -> None:
    assert route_spoken(said)[0] == ToolCall("keep_partial_transcript", {})


@pytest.mark.parametrize("said", NOT_A_CANCEL)
def test_ordinary_speech_does_not_stop_a_transcription(said: str) -> None:
    call = route_spoken(said)[0]
    assert call is None or call.tool not in ("cancel_transcription", "keep_partial_transcript")


def test_the_stop_button_stops_a_running_transcription(tmp_path: Path, monkeypatch) -> None:
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    from gi.repository import GLib, Gtk

    if not Gtk.init_check():
        pytest.skip("no GTK display available")

    from voxa.ui.shell import AssistantShell
    from voxa.ui.state import AssistantModel

    source = _recording(tmp_path / "rehearsal.wav", 600)
    monkeypatch.setattr(tf, "_locate", lambda name, folder: str(source))

    def patient(pcm: bytes) -> str:
        for _ in range(300):
            if any(job.cancel.is_set() for job in tf._ACTIVE):
                return "word "
            time.sleep(0.02)
        return "word "

    monkeypatch.setattr(tf, "transcriber", patient)

    model = AssistantModel()
    shell = AssistantShell(model)
    task = model.add_task("Transcribe file")
    model.start_task(task.id)

    window = Gtk.Window()
    window.set_child(shell)
    window.present()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        while GLib.MainContext.default().iteration(False):
            pass
        time.sleep(0.02)
    ok, panel = shell.task_panel.compute_bounds(shell)
    assert ok and shell.task_panel.get_visible(), "the task rail must be mapped for a running task"
    assert panel.get_width() >= 250

    outcome: dict[str, object] = {}

    def run() -> None:
        outcome["result"] = tf._transcribe_handler({"name": "rehearsal"})

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.3)

    shell._cancel_task(task.id)
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert model.tasks[task.id].state.name == "CANCELLED"
    assert not outcome["result"].ok and "stopped" in outcome["result"].speech.lower()
    window.close()