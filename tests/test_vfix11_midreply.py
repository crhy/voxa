"""Issue #147: the VoxaTest metric counts and attributes mid-reply pauses, and her own echo
does not stop her mid-sentence.

Two halves, both with a fake clock and log lines shaped like the real barge.log (#149 era):

* the controller: a barge-in whose audio matches the reply being spoken (own echo) must not take
  the floor, while a real user interruption must still stop her at once;
* the metric: every yield is attributed to a cause - a genuine interruption (a stop) or her own
  echo (not a stop) - beside the chunk-wait and engine-stall causes.
"""

from __future__ import annotations

from pathlib import Path

from voxa.attribution import SourceEvidence
from voxa.bargectl import YIELD, BargeInController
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
    assert [p.kind for p in pauses] == ["interruption"]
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
    assert any(p.kind == "interruption" for r in replies for p in r.pauses)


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
    assert summary["pauses"]["interruption"] == 0
    assert summary["pauses"]["own-echo"] == 0
    assert summary["total"] == 1
    assert summary["per_reply"] == 0.5


def test_the_rc10_log_has_yields_and_no_chunk_or_stall_pauses() -> None:
    replies = mid_reply_pauses(RC10.read_text(encoding="utf-8", errors="replace").splitlines())
    summary = summarize(replies)
    assert summary["pauses"]["chunk-wait"] == 0
    assert summary["pauses"]["engine-stall"] == 0
    assert summary["pauses"]["interruption"] + summary["pauses"]["own-echo"] == 12


# --- the yield's cause: a genuine interruption stops her, her own echo does not ----------------

GATE_OPEN = ("00:00:03.500 gate-open level=0.715 baseline=0.168 settled=True "
             "ratio=4.250 echo=0.107 gain=0.618")
ONSET = ("00:00:03.730 onset evidence_ms=349.100 margin_db=24.490 onset_audio_ms=349.100 "
         "level=0.043 speaking='You have no reminders.'")
YIELD_LINE = ("00:00:03.730 yield generation=2 onset_audio_ms=349.100 evidence_ms=349.100 "
              "margin_db=24.490 audible_seconds=2.158")


def test_a_yield_below_the_learned_echo_is_her_own_echo_not_a_stop() -> None:
    """The rc10 23:02:59.730 yield: the onset frame's level (0.043) sat below the echo the gate
    had learned (echo=0.107). The microphone was her own reply, so the yield is not a mid-sentence
    stop - it is reported under the own-echo cause and does not count as a pause."""
    lines = [
        REQUEST,
        GATE_OPEN,
        ONSET,
        YIELD_LINE,
        REPLY_END,
    ]
    pauses = mid_reply_pauses(lines)[0].pauses
    assert [p.kind for p in pauses] == ["own-echo"]


def test_a_yield_over_the_learned_echo_is_a_genuine_interruption() -> None:
    """A yield whose frame towers over the learned echo is a real interruption: it stopped her,
    so it counts as a mid-sentence stop under the interruption cause."""
    lines = [
        REQUEST,
        "00:00:03.500 gate-open level=0.215 baseline=0.042 settled=True ratio=5.060 "
        "echo=0.022 gain=0.385",
        "00:00:03.730 onset evidence_ms=350.700 margin_db=35.180 onset_audio_ms=350.700 "
        "level=0.102 speaking='You have 22 notes.'",
        "00:00:03.730 yield generation=1 onset_audio_ms=350.700 evidence_ms=350.700 "
        "margin_db=35.180 audible_seconds=7.102",
        REPLY_END,
    ]
    pauses = mid_reply_pauses(lines)[0].pauses
    assert [p.kind for p in pauses] == ["interruption"]


def test_words_after_a_yield_attribute_it_to_echo_or_user() -> None:
    """When the candidate is judged after the yield, its source is the attribution: source='echo'
    is her own echo (not a stop), source='user' is a genuine interruption."""
    echo_lines = [
        REQUEST,
        YIELD_LINE,
        "00:00:04.200 words heard='buy milk' raw='buy milk' source='echo' confidence=0.290 "
        "degraded=False reasons='fully explained' seconds=0.4 speaking='You have 22 notes.'",
        REPLY_END,
    ]
    assert [p.kind for p in mid_reply_pauses(echo_lines)[0].pauses] == ["own-echo"]
    user_lines = [
        REQUEST,
        YIELD_LINE,
        "00:00:04.200 words heard='what are you doing' raw='what are you doing' source='user' "
        "confidence=0.250 degraded=False reasons='holds beyond' seconds=0.4 "
        "speaking='an AI assistant.'",
        REPLY_END,
    ]
    assert [p.kind for p in mid_reply_pauses(user_lines)[0].pauses] == ["interruption"]


def test_summarize_reports_the_four_causes() -> None:
    lines = [
        REQUEST,
        GATE_OPEN,
        ONSET,
        YIELD_LINE,
        REPLY_END,
        REQUEST,
        _piece_start(200.0),
        _piece_end(201.0, ready=False),
        _piece_start(201.0 + PAUSE_THRESHOLD_S + 0.1),
        _piece_end(202.0, ready=False),
        REPLY_END,
        REQUEST,
        "00:00:10.000 mainloop_stall duration=0.900s stack=File",
        REPLY_END,
    ]
    summary = summarize(mid_reply_pauses(lines))
    assert summary["pauses"]["own-echo"] == 1
    assert summary["pauses"]["chunk-wait"] == 1
    assert summary["pauses"]["engine-stall"] == 1
    assert summary["pauses"]["interruption"] == 0


# --- the controller: her own echo must not take the floor -------------------------------------

class _Clock:
    """A monotonic clock the test advances, shared by the controller."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# The speaker path's level and the microphone's level while it carries only that echo: the first
# frame anchors the onset detector's coupling at 0 dB, after which the microphone's dB can be
# compared with the ceiling the speaker path implies (the pattern of tests/test_bargein_joint_gate).
_REF_DB = -30.0
_ECHOED_MIC_DB = -30.0
_TOWERING_MIC_DB = -10.0  # 20 dB over the speaker path's ceiling: above UNEXPLAINED_DB


def _ev(**fields) -> SourceEvidence:
    base = dict(reference_active=True, alignment_healthy=True, echo_explained_db=-120.0,
                vad_prob=0.2)
    base.update(fields)
    return SourceEvidence(**base)


def _anchor(ctl: BargeInController, evidence: SourceEvidence) -> None:
    ctl.observe(0.05, speaking=True, muted=True, evidence=evidence,
                mic_db=_ECHOED_MIC_DB, reference_db=_REF_DB, delay_ms=200.0, dt_ms=20.0)


def test_an_own_echo_barge_in_does_not_stop_the_reply() -> None:
    """#147: the onset rule confirms (the microphone towers over the speaker path's ceiling in dB
    because the room absorbs more than the path assumes), but the #149 echo chain measures the
    microphone as her own reply - the delayed reference explains all of it (echo_explained_db at
    the floor the echo path leaves), with no learned gain. The fast yield is her echo, not a
    second source: she keeps speaking."""
    clock = _Clock()
    ctl = BargeInController(clock=clock)
    ctl.note_turn("The first sentence is long enough that Voxa will keep speaking.")
    ctl.reply_started("The first sentence is long enough that Voxa will keep speaking.")
    _anchor(ctl, _ev(joint_suspect=True))
    outcomes = [ctl.observe(0.05, speaking=True, muted=True, evidence=_ev(joint_suspect=True),
                            mic_db=_TOWERING_MIC_DB, reference_db=_REF_DB,
                            delay_ms=200.0, dt_ms=20.0) for _ in range(20)]
    assert all(o.action != YIELD for o in outcomes), \
        f"her own echo took the floor: {[o.action for o in outcomes]}"
    assert ctl.stats.get("onset_echo", 0) >= 1, "the own-echo guard never fired"


def test_a_real_user_interruption_stops_her_at_once() -> None:
    """The same onset, with the microphone holding beyond what her reply explains: a real second
    source. The fast yield is unchanged - she stops at once."""
    clock = _Clock()
    ctl = BargeInController(clock=clock)
    ctl.note_turn("The first sentence is long enough that Voxa will keep speaking.")
    ctl.reply_started("The first sentence is long enough that Voxa will keep speaking.")
    _anchor(ctl, _ev(joint_suspect=True, echo_explained_db=-18.1))
    outcomes = [ctl.observe(0.5, speaking=True, muted=True,
                            evidence=_ev(joint_suspect=True, echo_explained_db=-18.1),
                            mic_db=_TOWERING_MIC_DB, reference_db=_REF_DB,
                            delay_ms=200.0, dt_ms=20.0) for _ in range(20)]
    assert any(o.action == YIELD for o in outcomes), "a real interruption did not stop her"
    assert ctl.stats.get("onset_echo", 0) == 0, "the own-echo guard must not count this"