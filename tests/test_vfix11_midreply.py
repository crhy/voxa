"""Issue #147: the VoxaTest metric counts and attributes mid-reply pauses."""

from __future__ import annotations

from pathlib import Path

from voxatest.midreply import PAUSE_THRESHOLD_S, mid_reply_pauses, summarize

REPO = Path(__file__).resolve().parent.parent
RC10 = REPO / "docs" / "voxatest" / "live-rc10-20261213" / "barge-rc10-run.log"

REQUEST = "00:00:01.000 request heard turn_ms=450 heard='q' text='q'"
REPLY_END = "00:00:09.000 reply-end calls=90 ticks=60 max_level=0.2"


def _piece_start(t: float) -> str:
    return f"00:00:02.000 speak-start path='piece' t={t} conversation=True muted=False"


def _piece_end(t: float, ready: bool, queued: int = 0) -> str:
    return f"00:00:03.000 speak-end t={t} queued={queued} next_ready={ready}"


def test_a_chunk_wait_over_the_threshold_is_attributed_to_the_model_wait() -> None:
    lines = [
        REQUEST,
        _piece_start(100.0),
        _piece_end(101.0, ready=False),
        _piece_start(101.0 + PAUSE_THRESHOLD_S + 0.1),
        _piece_end(102.0, ready=False),
        REPLY_END,
    ]
    replies = mid_reply_pauses(lines)
    pauses = replies[0].pauses
    assert len(pauses) == 1
    assert pauses[0].kind == "chunk-wait"
    assert pauses[0].detail["subcause"] == "model-or-tts-wait"


def test_a_chunk_wait_with_the_next_piece_ready_is_a_pump_delay() -> None:
    lines = [
        REQUEST,
        _piece_start(100.0),
        _piece_end(101.0, ready=True),
        _piece_start(101.0 + PAUSE_THRESHOLD_S + 0.1),
        _piece_end(102.0, ready=True),
        REPLY_END,
    ]
    pauses = mid_reply_pauses(lines)[0].pauses
    assert pauses[0].detail["subcause"] == "pump-delay"


def test_a_gap_under_the_threshold_is_not_a_pause() -> None:
    lines = [
        REQUEST,
        _piece_start(100.0),
        _piece_end(101.0, ready=False),
        _piece_start(101.0 + PAUSE_THRESHOLD_S - 0.1),
        _piece_end(102.0, ready=False),
        REPLY_END,
    ]
    assert mid_reply_pauses(lines)[0].pauses == []


def test_a_yield_is_counted_as_a_mid_sentence_stop() -> None:
    lines = [
        REQUEST,
        _piece_start(100.0),
        "00:00:04.000 yield generation=1 onset_audio_ms=350.5 evidence_ms=350.5 "
        "margin_db=17.29 audible_seconds=9.382",
        REPLY_END,
    ]
    pauses = mid_reply_pauses(lines)[0].pauses
    assert [p.kind for p in pauses] == ["barge-yield"]
    assert pauses[0].detail["margin_db"] == 17.29


def test_an_engine_stall_over_the_threshold_is_counted_and_under_is_not() -> None:
    lines = [
        REQUEST,
        "00:00:05.000 mainloop_stall duration=0.200s stack=File",
        "00:00:06.000 mainloop_stall duration=0.900s stack=File",
        REPLY_END,
    ]
    pauses = mid_reply_pauses(lines)[0].pauses
    assert [p.kind for p in pauses] == ["engine-stall"]
    assert pauses[0].detail["duration_s"] == 0.9


def test_a_yield_before_any_request_is_still_counted() -> None:
    lines = [
        "00:00:00.500 yield generation=2 onset_audio_ms=350.5 evidence_ms=350.5 "
        "margin_db=23.97 audible_seconds=1.006",
        REQUEST,
        REPLY_END,
    ]
    replies = mid_reply_pauses(lines)
    assert any(p.kind == "barge-yield" for r in replies for p in r.pauses)


def test_summarize_breaks_down_by_cause_and_rates_per_reply() -> None:
    lines = [
        REQUEST,
        _piece_start(100.0),
        _piece_end(101.0, ready=False),
        _piece_start(101.5),
        _piece_end(102.0, ready=False),
        REPLY_END,
        REQUEST,
        _piece_start(200.0),
        _piece_end(201.0, ready=True),
        REPLY_END,
    ]
    summary = summarize(mid_reply_pauses(lines))
    assert summary["replies"] == 2
    assert summary["pauses"]["chunk-wait"] == 1
    assert summary["pauses"]["barge-yield"] == 0
    assert summary["total"] == 1
    assert summary["per_reply"] == 0.5


def test_the_rc10_log_has_yields_and_no_chunk_or_stall_pauses() -> None:
    replies = mid_reply_pauses(RC10.read_text(encoding="utf-8", errors="replace").splitlines())
    summary = summarize(replies)
    assert summary["pauses"]["chunk-wait"] == 0
    assert summary["pauses"]["engine-stall"] == 0
    assert summary["pauses"]["barge-yield"] == 12