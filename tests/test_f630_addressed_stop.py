"""Task f630: an addressed "Voxa, stop" / "Voxa, cancel" over her reply stops her at once.

``detect_addressed_exit_phrase`` already recognises "Voxa, stop", "Voxa, cancel" and
"Voxa, stop talking" over her reply, but only "goodbye" was a kill switch in
``voxa/bargectl.py``: the rest fell through to the audio attribution, so when the
attribution was degraded - uncertain, or her own echo misheard - she kept speaking over
an explicit, wake-worded stop. The wake word IS the guard against her own echo, so an
addressed stop must interrupt BEFORE the attribution is consulted, while a bare "stop"
without the wake word must never: it stays a decision the audio evidence makes.
"""

from voxa.attribution import SourceEvidence
from voxa.bargectl import HOLD, IGNORED, INTERRUPT, OFFLINE, OWN_VOICE, BargeInController

HER_REPLY = "Edgar Allan Poe was a celebrated American author."
# A reply that says "stop" itself: her own word coming back through the microphone is her echo.
STOP_REPLY = "You can stop the download in the settings."


def drive(heard: str, *, evidence, speaking_text: str = HER_REPLY):
    """One barge-in decision, driven the way tests/test_bargein_worker.py drives candidates:
    her own level until the gate settles, then a loud speaker whose transcript is ``heard``,
    over a reply that is being read out. ``evidence`` is what the capture path measured for
    this moment; ``None`` is the degraded path with no reference at all."""
    control = BargeInController()
    control.reply_started(speaking_text)
    for _ in range(45):  # her own level: the 400 ms speaker-onset window, then the settling
        control.observe(0.05, speaking=True, muted=True, dt_ms=20.0)
    outcome = None
    for _ in range(60):  # then someone else, loud, for longer than the listening window
        outcome = control.observe(0.9, speaking=True, muted=True, dt_ms=20.0,
                                  candidate=lambda: (heard, heard), evidence=evidence)
        if outcome.action != IGNORED:
            break
    return outcome


def uncertain_evidence() -> SourceEvidence:
    """The degraded state while her reply plays and the tap cannot measure: the reference is
    active by definition, so attribution abstains and may only hold the span back."""
    return SourceEvidence(reference_active=False, speaking=True)


def echo_evidence() -> SourceEvidence:
    """Attribution that MEASURED her own echo: the delayed reference explains the microphone,
    no speech in the cleaned signal, no residual above the echo path's baseline."""
    return SourceEvidence(reference_active=True, speaking=True,
                          echo_explained_db=5.0, vad_prob=0.2, residual_margin_db=0.0)


# (a) an addressed stop/cancel over a reply interrupts even when the attribution is degraded.

def test_addressed_stop_interrupts_when_attribution_is_uncertain():
    outcome = drive("Voxa, stop", evidence=uncertain_evidence())
    assert outcome.action == INTERRUPT, outcome.action
    assert outcome.reason == "addressed-stop", outcome.reason
    assert outcome.heard == "Voxa, stop"


def test_addressed_cancel_interrupts_when_attribution_is_uncertain():
    outcome = drive("Voxa, cancel", evidence=uncertain_evidence())
    assert outcome.action == INTERRUPT, outcome.action
    assert outcome.reason == "addressed-stop", outcome.reason


def test_addressed_stop_talking_interrupts_when_attribution_is_uncertain():
    outcome = drive("Voxa, stop talking", evidence=uncertain_evidence())
    assert outcome.action == INTERRUPT, outcome.action
    assert outcome.reason == "addressed-stop", outcome.reason


def test_addressed_stop_interrupts_when_attribution_reads_her_own_echo():
    # The echo-degraded case: her reply says "stop", the microphone held her own voice back,
    # and the wake word in the heard line is the only thing that makes it a command. Today
    # this is OWN_VOICE and she keeps talking over "Voxa, stop".
    outcome = drive("Voxa, stop", evidence=echo_evidence(), speaking_text=STOP_REPLY)
    assert outcome.action == INTERRUPT, outcome.action
    assert outcome.reason == "addressed-stop", outcome.reason


# (b) a bare "stop" with NO wake word is not an addressed exit: it goes through attribution.

def test_bare_stop_without_the_wake_word_is_not_a_self_interrupt():
    outcome = drive("stop", evidence=uncertain_evidence())
    assert outcome.action != INTERRUPT, outcome.action
    assert outcome.reason != "addressed-stop", outcome.reason
    assert outcome.action == HOLD, outcome.action


# (c) the kill switch is unchanged.

def test_go_offline_stays_a_kill_switch():
    outcome = drive("Voxa, go offline", evidence=uncertain_evidence())
    assert outcome.action == OFFLINE, outcome.action


# (d) her own reply containing "stop" is still her own voice, never an interruption.

def test_her_own_stop_word_is_not_an_interruption():
    outcome = drive("stop", evidence=echo_evidence(), speaking_text=STOP_REPLY)
    assert outcome.action in (OWN_VOICE, HOLD), outcome.action
    assert outcome.action != INTERRUPT, outcome.action


def test_the_loud_attributable_case_still_interrupts():
    # No degraded evidence and no echo: the words are a real interruption - this path already
    # worked (tests/test_bargein.py) and the addressed-stop fast path must not change it.
    outcome = drive("Voxa, stop", evidence=None)
    assert outcome.action == INTERRUPT, outcome.action