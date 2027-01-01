"""Her echo tail invents words too: a transcript the canceller still explains never stops her
(issue #72, task vb2).

The fast joint stop already reads the canceller's ERLE - her echo tail rides a canceller that is
still winning (ERLE stays high), a real interruption collapses it. The WORD path did not: on the
smoke suite a backchannel ("yes", "no") and an echo-only clip were stopped by Whisper's invention
on the residue of her own playback ("Yes, sir.", "You can open it.", "No."), because attribution
voted ``user`` on the level tower and the words were not in her turn. The same measured bar now
holds those spans: when the joint gate found no second source and the ERLE says the microphone is
still her echo, the words are the echo's, not a person's.
"""

from voxa.attribution import SourceEvidence
from voxa.bargectl import HOLD, INTERRUPT, BargeInController

DT_MS = 100.0
HERS = "The weather is clear today and the sun is out."

# The smoke suite's own readings at the stop (smoke-0024-short-00: the user said "yes" 0.64 s
# before the stop, and the words came off the tail of her reply).
TAIL_ERLE_DB = 29.1
REAL_ERLE_DB = -0.2


def _drive(candidate, evidence):
    control = BargeInController()
    control.reply_started(HERS)
    for _ in range(2 * int(400.0 / DT_MS)):
        control.observe(0.05, speaking=True, muted=True, dt_ms=DT_MS)
    outcome = None
    for _ in range(60):
        outcome = control.observe(0.9, speaking=True, muted=True, dt_ms=DT_MS,
                                  candidate=candidate, evidence=evidence)
    return outcome


def _tail(words, erle_db):
    """A live reference, a microphone towering over it, and the canceller's verdict on it."""
    return SourceEvidence(reference_active=True, reference_power=0.02, speaking=True,
                          echo_explained_db=-8.5, residual_db=12.0, residual_margin_db=11.3,
                          vad_prob=0.04, mic_level=0.9, own_level=0.24, word_count=words,
                          joint_suspect=None, joint_echo=None, joint_coherence=None,
                          joint_erle_db=erle_db)


def test_an_echo_tail_transcript_holds_instead_of_stopping() -> None:
    outcome = _drive(lambda: ("Yes, sir.", "Yes, sir."), _tail(2, TAIL_ERLE_DB))
    assert outcome.action == HOLD, outcome
    assert outcome.reason == "echo-tail", outcome


def test_a_backchannel_on_the_echo_tail_holds_too() -> None:
    """smoke-0024/0025: the user said "yes"/"no" and let her finish; the stop was the tail's
    invention, so the backchannel must resume her rather than take the floor."""
    outcome = _drive(lambda: ("You can open it.", "You can open it."), _tail(4, 58.6))
    assert outcome.action == HOLD, outcome
    assert outcome.reason == "echo-tail", outcome


def test_a_real_interruption_with_the_erle_collapsed_still_stops() -> None:
    """smoke-0016-dt_first_syllable-01: the same words, the same tower, but the canceller is
    defeated (ERLE -0.2 dB) - that is a second source, and she stops."""
    outcome = _drive(lambda: ("I hope they're correct to read.", "I hope they're correct to read."),
                     _tail(5, REAL_ERLE_DB))
    assert outcome.action == INTERRUPT, outcome


def test_an_unmeasured_erle_degrades_to_the_word_path() -> None:
    """None is "this stage cannot measure it", never a guess of "her echo" (the module's rule)."""
    outcome = _drive(lambda: ("Yes, sir.", "Yes, sir."), _tail(2, None))
    assert outcome.action == INTERRUPT, outcome