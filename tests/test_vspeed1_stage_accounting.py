"""Per-turn stage accounting for voice latency (issue #69, task vspeed1).

The window joins VAD end, endpoint, STT done, route/tool/model done, first PCM
delivered, estimated sink playback and reply end under ONE turn ID and files the
result as a ``route="stage"`` action-log record; VoxaTest turns those records into
median/p90 per stage. These tests drive the journal, the VAD-end hook and the
mixin's stage methods with fixed clocks - no GTK window, no audio device.

Every timestamp here is a software mark. The sink probe runs before the sink
synchronizes its clock, so none of these numbers is physical audibility.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from voxa.agent.actionlog import ActionLog, ActionRecord
from voxa.agent.stagejournal import MAX_GAPS, StageJournal
from voxa.dictation import SpeechSegmenter
from voxa.pipeline_mixin import VoicePipelineMixin
from voxatest.latency import format_stage_latency, stage_latency_report

LOUD_CHUNK = b"\x02\x00" * 1600  # 100 ms of int16 samples, level above the test threshold
QUIET_CHUNK = b"\x00\x00" * 1600


# ---------------------------------------------------------------- the journal itself


def test_journal_joins_all_stages_into_intervals() -> None:
    journal = StageJournal()
    journal.begin("turn-1")
    # Binary-exact offsets: the joined milliseconds must not drift with float noise.
    journal.mark("vad_end", 1000.0)
    journal.mark("endpoint", 1000.5)
    journal.mark("stt_done", 1001.0)
    journal.mark("route_done", 1001.25)
    journal.mark("first_pcm", 1001.5)
    journal.mark("sink_playback", 1001.75)
    journal.mark("reply_end", 1003.0)
    record = journal.close()
    assert record is not None
    assert record["turn"] == "turn-1"
    timings = record["timings"]
    assert timings["vad_endpoint_ms"] == 500
    assert timings["endpoint_stt_ms"] == 500
    assert timings["stt_route_ms"] == 250
    assert timings["route_first_pcm_ms"] == 250
    assert timings["first_pcm_sink_ms"] == 250
    assert timings["vad_first_pcm_ms"] == 1500
    assert timings["vad_sink_ms"] == 1750
    assert timings["vad_reply_end_ms"] == 3000


def test_journal_first_mark_of_a_stage_wins() -> None:
    journal = StageJournal()
    journal.begin()
    assert journal.mark("vad_end", 100.0) is True
    assert journal.mark("endpoint", 100.5) is True
    assert journal.mark("vad_end", 300.0) is False  # a late duplicate cannot move the stage
    record = journal.close()
    assert record is not None
    assert record["timings"]["vad_endpoint_ms"] == 500


def test_journal_unknown_stage_raises() -> None:
    journal = StageJournal()
    journal.begin()
    with pytest.raises(ValueError):
        journal.mark("not_a_stage", 100.0)


def test_journal_partial_marks_omit_missing_intervals() -> None:
    journal = StageJournal()
    journal.begin()
    journal.mark("vad_end", 100.0)
    journal.mark("endpoint", 100.5)
    record = journal.close()
    assert record is not None
    assert record["timings"]["vad_endpoint_ms"] == 500
    assert "endpoint_stt_ms" not in record["timings"]
    assert "vad_first_pcm_ms" not in record["timings"]


def test_journal_new_turn_drops_the_old_one() -> None:
    journal = StageJournal()
    first = journal.begin("a")
    journal.mark("vad_end", 100.0)
    second = journal.begin("b")
    assert second > first
    # A mark from the replaced generation is stale: it may not ride the newer turn.
    assert journal.mark("endpoint", 101.0, generation=first) is False
    assert journal.mark("endpoint", 101.0) is True
    assert journal.close(generation=first) is None
    record = journal.close(generation=second)
    assert record is not None
    assert record["turn"] == "b"
    assert "vad_endpoint_ms" not in record["timings"]  # the old turn's vad_end was dropped


def test_journal_counts_silences_against_the_targets() -> None:
    journal = StageJournal()
    journal.begin()
    journal.mark("vad_end", 100.0)
    journal.note_silence(0.2)  # under the report threshold: counted, not flagged
    journal.note_silence(0.35)  # over both the 250 ms report line and the 300 ms target
    journal.note_silence(-1.0)  # ignored
    record = journal.close()
    assert record is not None
    assert record["gaps"] == [0.2, 0.35]
    assert record["timings"]["gaps_over_250ms"] == 1
    assert record["timings"]["gaps_over_300ms"] == 1
    assert record["timings"]["max_gap_ms"] == 350


def test_journal_caps_runaway_gaps() -> None:
    journal = StageJournal()
    journal.begin()
    journal.mark("vad_end", 100.0)
    for _ in range(MAX_GAPS + 5):
        journal.note_silence(0.4)
    record = journal.close()
    assert record is not None
    assert len(record["gaps"]) == MAX_GAPS


# ---------------------------------------------------------------- the VAD-end hook


def test_vad_end_hook_fires_once_per_pause_and_rearms() -> None:
    events: list[int] = []
    seg = SpeechSegmenter(threshold=500, silence_seconds=0.7, max_segment_seconds=10.0,
                          on_vad_end=lambda: events.append(len(events)))
    t = 0.0
    for _ in range(5):  # voiced
        seg.step(LOUD_CHUNK, 600.0, t)
        t += 0.1
    for _ in range(3):  # the pause begins: exactly one report, on the first quiet chunk
        seg.step(QUIET_CHUNK, 100.0, t)
        t += 0.1
    assert events == [0]
    for _ in range(2):  # the user resumes: the hook re-arms
        seg.step(LOUD_CHUNK, 600.0, t)
        t += 0.1
    for _ in range(3):  # the next pause reports again
        seg.step(QUIET_CHUNK, 100.0, t)
        t += 0.1
    assert events == [0, 1]


def test_vad_end_hook_does_not_fire_before_any_voice() -> None:
    events: list[int] = []
    seg = SpeechSegmenter(threshold=500, silence_seconds=0.7, max_segment_seconds=10.0,
                          on_vad_end=lambda: events.append(1))
    t = 0.0
    for _ in range(6):  # silence only: no voice activity ever ended
        seg.step(QUIET_CHUNK, 100.0, t)
        t += 0.1
    assert events == []


def test_vad_end_hook_exception_does_not_break_the_segmenter() -> None:
    def boom() -> None:
        raise RuntimeError("hook failed")

    seg = SpeechSegmenter(threshold=500, silence_seconds=0.7, max_segment_seconds=10.0,
                          on_vad_end=boom)
    t = 0.0
    for _ in range(3):
        seg.step(LOUD_CHUNK, 600.0, t)
        t += 0.1
    out = seg.step(QUIET_CHUNK, 100.0, t)  # must not raise
    assert out is None


# ---------------------------------------------------------------- the mixin's wiring


class _FakeWindow(VoicePipelineMixin):
    """A window stub with only the attributes the stage methods touch."""


def _state(tmp_path) -> _FakeWindow:
    window = _FakeWindow()
    window._stage_journal_obj = None
    window._stage_generation = None
    window._stage_piece_end_at = None
    window._has_gpu = False
    window.action_log = ActionLog(tmp_path / "actions.jsonl")
    window.conversation = SimpleNamespace(last_heard="what is the weather")
    window.speech = SimpleNamespace()
    return window


def test_mixin_writes_one_stage_record_per_reply(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_mark( "endpoint", 100.5)
    state._stage_mark( "stt_done", 100.75)
    state._stage_note_transcription( "small")
    state._stage_reply_start()
    state._stage_first_pcm( 101.5, 101.75)
    state._stage_reply_end()
    records = state.action_log.read()
    assert len(records) == 1
    record = records[0]
    assert record["route"] == "stage"
    assert record["heard"] == "what is the weather"
    timings = record["timings"]
    assert timings["vad_endpoint_ms"] == 500
    assert timings["endpoint_stt_ms"] == 250
    assert timings["vad_first_pcm_ms"] == 1500
    assert timings["first_pcm_sink_ms"] == 250
    assert timings["vad_reply_end_ms"] >= timings["vad_first_pcm_ms"]
    assert record["meta"]["hardware"] == "cpu"
    assert record["meta"]["whisper"] == "small"
    assert record["meta"]["voice_proc"] == "down"  # no supervised voice server in a test build


def test_mixin_reply_start_arms_the_sink_hooks(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_reply_start()
    assert state.speech.on_first_pcm is not None
    assert state.speech.on_delivery_gap is not None
    # What the sink probe calls on its first buffer, then at a stall.
    state.speech.on_first_pcm(101.0, 101.25)
    state.speech.on_delivery_gap(0.5)
    state._stage_reply_end()
    records = state.action_log.read()
    assert len(records) == 1
    timings = records[0]["timings"]
    assert timings["vad_first_pcm_ms"] == 1000
    assert timings["first_pcm_sink_ms"] == 250
    assert records[0]["gaps"] == [0.5]
    assert timings["gaps_over_300ms"] == 1


def test_replaced_reply_pcm_and_gaps_cannot_contaminate_the_new_turn(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_reply_start()
    old_pcm = state.speech.on_first_pcm
    old_gap = state.speech.on_delivery_gap
    state._stage_vad_end(200.0)
    state._stage_reply_start()
    old_pcm(200.5, 200.75)
    old_gap(9.0)
    state.speech.on_first_pcm(201.0, 201.25)
    state.speech.on_delivery_gap(0.4)
    state._stage_reply_end()
    record, = state.action_log.read()
    assert record["timings"]["vad_first_pcm_ms"] == 1000
    assert record["timings"]["vad_sink_ms"] == 1250
    assert record["gaps"] == [0.4]


def test_mixin_drops_a_replaced_turn(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_reply_start()
    state._stage_vad_end( 105.0)  # a barge-in opens a newer turn
    state._stage_reply_end()  # the old reply's late end
    assert state.action_log.read() == []  # filed under nothing: the interrupted turn is dropped
    state._stage_reply_start()  # the new reply captures its own generation
    state._stage_reply_end()
    records = state.action_log.read()
    assert len(records) == 1
    assert records[0]["route"] == "stage"


def test_mixin_no_record_without_a_reply(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_mark( "endpoint", 100.5)
    # A held turn, a dictation pause or an echo: no reply started, so no reply end.
    state._stage_reply_end()
    assert state.action_log.read() == []


def test_mixin_piece_transition_gap_is_recorded(tmp_path) -> None:
    state = _state(tmp_path)
    state._stage_vad_end(100.0)
    state._stage_reply_start()
    state._stage_first_pcm( 101.0, 101.05)
    state._stage_piece_end()
    state._stage_piece_end_at = time.monotonic() - 0.4  # the next piece starts 0.4 s later
    state._stage_piece_transition()
    state._stage_reply_end()
    records = state.action_log.read()
    assert len(records) == 1
    assert records[0]["gaps"][0] >= 0.39
    assert records[0]["timings"]["gaps_over_300ms"] == 1


# ---------------------------------------------------------------- the report


def test_stage_report_median_p90_and_states() -> None:
    records = [
        {"route": "stage", "timings": {"vad_first_pcm_ms": 500, "max_gap_ms": 100},
         "meta": {"hardware": "gpu", "whisper": "small", "voice_proc": "up"}},
        {"route": "stage", "timings": {"vad_first_pcm_ms": 700, "max_gap_ms": 400,
                                      "gaps_over_250ms": 1, "gaps_over_300ms": 1},
         "meta": {"hardware": "gpu", "whisper": "small", "voice_proc": "up"}},
        {"route": "stage", "timings": {"vad_first_pcm_ms": 900},
         "meta": {"hardware": "cpu", "whisper": "tiny", "voice_proc": "down"}},
        {"route": "timing", "timings": {"total_ms": 10}},  # the old report's records: ignored
        {"route": "stage"},  # a stage record with no timings: ignored
    ]
    report = stage_latency_report(records)
    assert report["turns"] == 3
    stats = report["stages"]["vad_first_pcm_ms"]
    assert stats == {"median": 700, "p90": 900, "max": 900, "samples": 3}
    assert report["gaps_over_250ms"] == 1
    assert report["gaps_over_300ms"] == 1
    assert report["states"][0] == (("gpu", "small", "up"), 2)


def test_format_stage_latency_renders_the_table() -> None:
    assert format_stage_latency({"turns": 0}) == "No stage-timed turns yet."
    report = stage_latency_report([
        {"route": "stage", "timings": {"vad_first_pcm_ms": 600},
         "meta": {"hardware": "gpu", "whisper": "small", "voice_proc": "up"}},
    ])
    text = format_stage_latency(report)
    assert "| vad_first_pcm_ms | 600 ms |" in text
    assert "Turns: 1." in text
    assert "gpu / small / up: 1 turns" in text


def test_action_record_serialises_gaps_and_meta() -> None:
    record = ActionRecord(time="t", heard="h", route="stage", detail="turn-1",
                          timings={"vad_first_pcm_ms": 500}, gaps=[0.4],
                          meta={"hardware": "gpu"})
    data = json.loads(record.to_json())
    assert data["gaps"] == [0.4]
    assert data["meta"] == {"hardware": "gpu"}
    plain = ActionRecord(time="t", heard="h", route="tool")
    plain_data = json.loads(plain.to_json())
    assert "gaps" not in plain_data
    assert "meta" not in plain_data
