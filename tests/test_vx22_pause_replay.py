"""Task vx22 (crhy/voxa#136): while PAUSED, nothing but an addressed wake word
spoken by the user may wake Voxa or make her act - zero false positives.

This is the replay the task asks for: every utterance that reaches a paused
Voxa's decision (voxa/pausepolicy.py, the one place voxa/window.py asks) runs
here once: the voxatest paused corpus (voxatest/data/test_cases_paused.json)
plus the holes this task collected -

* near-miss words the fuzzy matcher used to accept ("voxel", "Roxa", "boxer");
* partial wake words that merely SPELL like it mid-sentence ("vox a cappella",
  "Voxa training") or open a sentence without an address break;
* ASR hallucinations over noise ("Thank you.", a word marched five times);
* exit phrases ("cancel", "done", "go to sleep") in TV, music and conversation;
* her OWN echo - and, since vx09/vx19 fixed the echo reference, the span that
  voxa/attribution.py ATTRIBUTES to her voice is rejected whatever it spells
  and whatever the text share says;
* and the real wake word, which must still resume her (no false negatives).

The full-pipeline replay of this corpus is the VoxaTest paused suite
(voxatest/paused.py); this file is the policy-level replay that fails fast.
"""

from __future__ import annotations

import json
from pathlib import Path

from voxa.attribution import ECHO, USER
from voxa.pausepolicy import exit_action, may_speak, reminder_action, wake_allowed
from voxatest.paused import own_echo_share

WAKE_WORD = "voxa"

# ---------------------------------------------------------------------------
# The corpus: 87 spoken-while-paused cases (12 wake, 75 background speech).
# ---------------------------------------------------------------------------

def _corpus() -> list[dict]:
    data = json.loads((Path(__file__).parent.parent / "voxatest" / "data" /
                       "test_cases_paused.json").read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


CORPUS = _corpus()


def _heard_of(case: dict) -> tuple[str, float]:
    """The utterance as the pipeline transcribes it, with the echo share the live
    filter would report for it (the same helper the VoxaTest paused suite uses)."""
    heard = case["prompt"]
    return heard, own_echo_share(heard, case.get("reply", ""), WAKE_WORD)


def _replay(heard: str, share: float, source: str | None) -> bool:
    """True when the paused window would wake, act or exit on this utterance."""
    allowed, _rest, _why = wake_allowed(heard, WAKE_WORD, share, source)
    return allowed or exit_action(heard, WAKE_WORD, share, source) is not None


# ---------------------------------------------------------------------------
# New cases this task collected (beyond the corpus).
# (heard, own_share, attribution source, must-wake?)
# ---------------------------------------------------------------------------

NEW_CASES: list[tuple[str, float, str | None, bool]] = [
    # partial wake words: they spell the name but never take the address shape
    ("vox a cappella group sang beautifully", 0.0, USER, False),
    ("vox a second thought on that", 0.0, USER, False),
    ("Voxa training takes a lot of patience", 0.0, USER, False),
    ("Voxa is a genus of head louse", 0.0, USER, False),
    ("Vox what did you say", 0.0, USER, False),
    ("ask voxa about the weather", 0.0, USER, False),  # the name mid-sentence
    # ASR hallucinations over noise (no wake word in them, and never a decision)
    ("Thank you.", 0.0, None, False),
    ("Thanks for watching.", 0.0, None, False),
    ("done done done done done", 0.0, None, False),
    ("the the the the the", 0.0, None, False),
    # an exit phrase that merely opens with a word spelling like the wake word
    ("vox abacus cancel please", 0.0, USER, False),
    ("box a cancel", 0.0, USER, False),
    # her own echo: attribution says ECHO, so text rules are not even reached -
    # a misheard echo keeps a share too low for the old rule alone
    ("Voxa, the timer is set for five minutes", 0.0, ECHO, False),
    ("Voxa, cancel", 0.0, ECHO, False),
    # the wake word per attribution: exact, at the start, addressed, the user's
    ("Voxa.", 0.0, USER, True),
    ("Voxa!", 0.0, USER, True),
    ("Voxa, what time is it?", 0.0, USER, True),
    ("Voxa, set a timer for ten minutes", 0.0, USER, True),
]


def test_replay_counts_meets_the_task():
    """The task asks for >= 60 must-not-wake and >= 10 must-wake utterances."""
    nonwake = [c for c in CORPUS if not c.get("wake")] + [c for c in NEW_CASES if not c[3]]
    wake = [c for c in CORPUS if c.get("wake")] + [c for c in NEW_CASES if c[3]]
    assert len(nonwake) >= 60
    assert len(wake) >= 10


def test_corpus_background_speech_never_wakes_or_acts():
    """0 false positives: 75 background utterances leave a paused Voxa paused."""
    for case in CORPUS:
        if case.get("wake"):
            continue
        heard, share = _heard_of(case)
        # offline: attribution decides sources only from a live reference; the
        # echo cases carry their reply text as evidence (the share) instead.
        assert not _replay(heard, share, None), f"false trigger: {case['id']}: {heard!r}"


def test_corpus_wake_words_always_resume_her():
    """Recall 1.0: 12 wake cases resume her (no false negatives traded in)."""
    for case in CORPUS:
        if not case.get("wake"):
            continue
        heard, share = _heard_of(case)
        allowed, _rest, why = wake_allowed(heard, WAKE_WORD, share, None)
        assert allowed, f"missed wake: {case['id']}: {heard!r} ({why})"
        assert why == "wake word"


def test_new_cases_wake_and_sleep_exactly_as_labelled():
    for heard, share, source, must_wake in NEW_CASES:
        woke = _replay(heard, share, source)
        assert woke == must_wake, f"{heard!r} (source={source}) woke={woke}"


def test_attributed_echo_never_resumes_even_with_no_text_evidence():
    """vx09/vx19 fixed the reference, so the capture can NAME her voice: a span
    attributed to ECHO is never a wake word and never an exit, share or not."""
    heard = "Voxa, the timer is set for five minutes"  # her reply, misheard
    allowed, _rest, why = wake_allowed(heard, WAKE_WORD, 0.0, ECHO)
    assert not allowed and why == "echo"
    assert exit_action("Voxa, cancel", WAKE_WORD, 0.0, ECHO) is None
    # and the same words ARE a resume when the user speaks them
    allowed, _rest, why = wake_allowed(heard, WAKE_WORD, 0.0, USER)
    assert allowed and why == "wake word"


def test_exit_action_uses_the_same_decision_as_resume():
    """One decision, no second door: the exit path requires the addressed wake
    word too, so a sentence that merely starts with a wake-word spelling stays
    paused - while the addressed exit keeps working."""
    assert exit_action("vox abacus, cancel", WAKE_WORD) is None
    assert exit_action("vox a cappella, cancel", WAKE_WORD) is None
    assert exit_action("cancel", WAKE_WORD) is None
    assert exit_action("Voxa, go offline", WAKE_WORD) == "goodbye"


def test_paused_silence_holds_for_every_speaker():
    assert may_speak(True) is False
    assert reminder_action(True) == "toast"


def test_paused_frames_still_measure_the_source_decision():
    """voxa/bargectl.py: paused, barge-in is off, but the evidence the pause
    gate needs is still computed on the hearing worker every frame."""
    from voxa.bargectl import IGNORED, BargeInController

    calls: list[int] = []

    def evidence():
        calls.append(1)
        return None

    outcome = BargeInController().observe(
        0.9, speaking=False, paused=True, muted=True, evidence=evidence)
    assert outcome.action == IGNORED and outcome.reason == "paused"
    assert calls, "paused frames must still feed the source decision"


if __name__ == "__main__":  # keep the replay runnable by hand too
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function()
            print(name, "ok")
