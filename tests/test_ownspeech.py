from __future__ import annotations

from voxa.conversation import ConversationController
from voxa.ownspeech import OwnSpeech, normalise

SENTENCE = "The weather in Portland is sunny with a high of seventy two degrees"


def test_normalise():
    assert normalise("The weather in Portland is sunny with a high of seventy two degrees") == [
        "the", "weather", "in", "portland", "is", "sunny", "with", "a", "high", "of", "seventy", "two", "degrees",
    ]
    assert normalise("Hello, world!") == ["hello", "world"]
    assert normalise("72 degrees") == ["72", "degrees"]
    assert normalise("") == []
    assert normalise("...!?") == []


def test_echo_of_full_sentence():
    os = OwnSpeech()
    os.started(SENTENCE)
    assert os.active()
    assert os.is_echo("the weather in portland is sunny")


def test_strip_keeps_command_words():
    os = OwnSpeech()
    os.started(SENTENCE)
    remaining, share = os.strip("weather in Portland is sunny Voxa stop", protect=["voxa"])  # noqa: B005
    assert remaining == "voxa stop"
    assert share > 0.0
    assert not os.is_echo("weather in Portland is sunny Voxa stop", protect=["voxa"])


def test_unrelated_untouched():
    os = OwnSpeech()
    os.started(SENTENCE)
    assert os.strip("what time is it") == ("what time is it", 0.0)  # noqa: B005
    assert not os.is_echo("what time is it")


def test_fuzzy_echo():
    os = OwnSpeech()
    os.started(SENTENCE)
    assert os.is_echo("the whether in portland is sunni")


def test_chance_words_untouched():
    os = OwnSpeech()
    os.started(SENTENCE)
    assert os.strip("is it") == ("is it", 0.0)  # noqa: B005
    assert not os.is_echo("is it")


def test_expires_after_keep_seconds():
    fake = [0.0]
    os = OwnSpeech(keep_seconds=6.0, clock=lambda: fake[0])
    os.started(SENTENCE)
    os.finished()
    fake[0] = 7.0
    assert not os.active()
    assert os.strip("the weather in portland is sunny") == ("the weather in portland is sunny", 0.0)  # noqa: B005
    assert not os.is_echo("the weather in portland is sunny")


def test_three_sentences_in_a_row():
    os = OwnSpeech()
    os.started("The weather in Portland is sunny")
    os.started("It is seventy two degrees today")
    os.started("Have a nice afternoon")
    assert os.is_echo("the weather in portland is sunny")
    assert os.is_echo("it is seventy two degrees")
    assert os.is_echo("have a nice afternoon")


def test_empty_and_punctuation():
    os = OwnSpeech()
    os.started(SENTENCE)
    assert os.strip("") == ("", 0.0)
    assert not os.is_echo("")
    assert os.strip("...!?") == ("...!?", 0.0)  # noqa: B005
    assert not os.is_echo("...!?")


def test_controller_path_drops_echo_and_strips_mixed():
    class _Whisper:
        def transcribe(self, *args, **kwargs):
            return ""

    class _Service:
        def model_name(self):
            return "tiny"

    prompts: list[str] = []
    controller = ConversationController(
        wake_whisper=_Whisper(),
        prompt_whisper=_Whisper(),
        language="en",
        wake_word="voxa",
        threshold=500,
        silence_ms=400,
        max_segment_seconds=8.0,
        on_woken=lambda: None,
        on_prompt=lambda text: prompts.append(text),
        on_status=lambda text: None,
        on_error=lambda text: None,
        on_transcribe_timing=lambda *args: None,
    )
    os = OwnSpeech()
    os.started(SENTENCE)
    controller.own_speech = os

    # A pure echo is dropped: the filter returns None, so no prompt callback runs.
    assert controller._filter_own_speech("the weather in portland is sunny") is None
    assert prompts == []

    # A mixed utterance survives with only her own word runs removed.
    mixed = controller._filter_own_speech("the weather in portland is sunny what time is it")
    assert mixed is not None
    assert "weather" not in mixed
    assert "what time is it" in mixed


def test_a_lone_stop_word_after_her_sentence_is_not_echo():
    from voxa.ownspeech import OwnSpeech

    own = OwnSpeech()
    own.started("and horror novelist. He is best known for his works The Raven and The Tell-Tale Heart.")
    heard = "and horror novelist he is best known stop"
    assert own.is_echo(heard, protect=["voxa"]) is False
    assert own.strip(heard, protect=["voxa"])[0] == "stop"
    assert own.is_echo("and horror novelist he is best known for his works", protect=["voxa"]) is True


# ------------------------------------------------------------------ roadmap task 7: word-timed evidence

def test_word_timeline_matches_only_within_the_window():
    from voxa.ownspeech import OwnSpeech

    own = OwnSpeech()
    own.started("the weather in portland is sunny")
    own.note_played_boundaries(
        [("the", 0.0, 0.3), ("weather", 0.3, 0.4), ("portland", 0.7, 0.4), ("sunny", 1.4, 0.5)],
        generation="reply-1",
    )
    # "weather" heard at 0.35 lands within her audible "weather" onset 0.30 (0.05 s): time-matched.
    # "portland" heard at 2.00 is 1.30 s from her audible "portland" onset 0.70: not matched.
    tight = own.timed_overlap([("weather", 0.35, 0.50), ("portland", 2.0, 2.4)], window_ms=400.0)
    assert tight["matched"] == 1 and tight["words"] == 2 and tight["share"] == 0.5
    # Widening the window to 600 ms reaches the far word too (1.20 - 0.70 = 0.50 s of slack).
    wide = own.timed_overlap([("weather", 0.35, 0.50), ("portland", 1.20, 1.50)], window_ms=600.0)
    assert wide["matched"] == 2 and wide["longest_run"] == 2


def test_word_window_sweep_200_400_600():
    from voxa.ownspeech import OwnSpeech

    own = OwnSpeech()
    own.started("cancel the download")
    own.note_played_boundaries([("cancel", 1.0, 0.4), ("download", 1.5, 0.5)], generation="g")
    heard = [("cancel", 1.15, 1.45), ("download", 1.85, 2.25)]
    # "cancel" onset 1.15 is 0.15 s from hers (every window); "download" onset 1.85 is 0.35 s
    # from hers (1.50), so it reaches at 400/600 but not at 200.
    assert own.timed_overlap(heard, window_ms=200.0)["matched"] == 1
    assert own.timed_overlap(heard, window_ms=400.0)["matched"] == 2
    assert own.timed_overlap(heard, window_ms=600.0)["matched"] == 2


def test_word_timeline_never_deletes_a_confirmed_near_end_utterance():
    from voxa.ownspeech import OwnSpeech

    own = OwnSpeech()
    own.started("the weather in portland is sunny")
    own.note_played_boundaries(
        [("weather", 0.3, 0.4), ("portland", 0.7, 0.4), ("sunny", 1.4, 0.5)], generation="g"
    )
    # A fully time-matched overlap is still only evidence: a CONFIRMED near-end utterance (the A2
    # rule / handoff 5.3) is never rewritten, even when the audio would otherwise say echo.
    heard = "weather portland sunny"
    heard_times = [("weather", 0.30, 0.60), ("portland", 0.70, 1.00), ("sunny", 1.40, 1.70)]
    assert own.timed_overlap(heard_times)["share"] == 1.0
    kept, share = own.strip(heard, evidence="echo", confirmed_user=True)
    assert kept == heard          # nothing removed
    assert share == 0.0           # the bare text overlap is not what decided


def test_item_being_read_resolves_the_anaphor():
    from voxa.ownspeech import OwnSpeech

    own = OwnSpeech()
    own.started("reading the recipe now")
    own.note_played_boundaries(
        [("reading", 0.0, 0.3), ("recipe", 0.4, 0.4), ("now", 0.9, 0.3)], generation="g"
    )
    # "that one" said at 0.5 s resolves to the item on her tongue at that audible moment.
    item = own.item_being_read(0.5)
    assert item is not None and item.word == "recipe"
    assert own.item_being_read(0.35) is None  # between words: nothing was audible then


def test_word_timed_overlap_feeds_attribution_as_one_weighted_feature():
    from voxa.attribution import SourceEvidence, attribute

    def decide(timed):
        ev = SourceEvidence(
            reference_active=True, alignment_healthy=True,
            echo_explained_db=-5.0, residual_over_prediction_db=-2.0, vad_prob=0.2,
            text_overlap=0.7, text_sound=0.7, word_timed_overlap=timed,
        )
        return attribute(ev)

    base = decide(0.0)
    lifted = decide(1.0)
    # Both say echo (the audio already does); the time-matched word only adds confidence, it never
    # flips a user decision on its own.
    assert base.source == lifted.source
    assert lifted.confidence >= base.confidence


# --------------------------------------------------------------------- f175 re-plan: word-timed DROP
# The parked f134 shipped the EVIDENCE; the re-plan ships the narrow deletion on the exact-delay
# chain: a word is dropped ONLY when it time-matches one of her played words within the ±window
# AND the task-5 joint gate was CLOSED at that moment (measured echo, f173). Everything else -
# the same word elsewhere, the gate open or unmeasurable, a confirmed near-end utterance - is
# the user's.

def _own_with_playback():
    own = OwnSpeech()
    own.started("cancel the download of the recipe")
    own.note_played_boundaries(
        [("cancel", 1.0, 0.4), ("the", 1.4, 0.2), ("download", 1.6, 0.5),
         ("of", 2.1, 0.15), ("the", 2.25, 0.15), ("recipe", 2.4, 0.5)],
        generation="reply-1",
    )
    return own


def test_same_word_at_that_instant_drops_elsewhere_in_the_clip_it_is_the_users():
    own = _own_with_playback()
    def closed(at):  # the joint gate measured echo at that moment
        return True
    # "cancel" heard at 1.15 lands inside her audible "cancel" (1.0-1.4): echo, dropped.
    # "recipe" heard at 5.0 is nowhere near her "recipe" (2.4-2.9): the user's, kept.
    text, share = own.strip("cancel the recipe", protect=["voxa"], evidence="echo",  # noqa: B005
                            heard_with_times=[("cancel", 1.15, 1.4), ("the", 1.5, 1.6),
                                              ("recipe", 5.0, 5.4)],
                            joint_closed_at=closed)
    # ("the", 1.5) time-matches her audible "the" too - it goes; "recipe" at 5.0 stays.
    assert text == "recipe" and share > 0.0
    # Same word, gate OPEN the whole time: never deleted (an unexplained word is the user's).
    kept, _ = own.strip("cancel the recipe", protect=["voxa"], evidence="echo",  # noqa: B005
                        heard_with_times=[("cancel", 1.15, 1.4), ("the", 1.5, 1.6),
                                          ("recipe", 5.0, 5.4)],
                        joint_closed_at=lambda at: False)
    assert kept == "cancel the recipe"
    # Gate state MISSING (joint None - the degraded path): unchanged, never deleted.
    kept, _ = own.strip("cancel the recipe", protect=["voxa"], evidence="echo",  # noqa: B005
                        heard_with_times=[("cancel", 1.15, 1.4), ("the", 1.5, 1.6),
                                          ("recipe", 5.0, 5.4)])
    assert kept == "cancel the recipe"


def test_exact_user_repetition_is_never_deleted_by_the_word_timed_rule():
    # handoff 5.2/5.3: she read "cancel", the user says "cancel" at exactly that moment, and
    # the utterance is CONFIRMED near-end (attributed to a second source): kept, period.
    own = _own_with_playback()
    text, _share = own.strip("cancel", protect=["voxa"], evidence="echo",  # noqa: B005
                             confirmed_user=True,
                             heard_with_times=[("cancel", 1.15, 1.4)],
                             joint_closed_at=lambda at: True)
    assert text == "cancel"


def test_protected_command_words_survive_the_barge_in_clip():
    # A "stop"/"cancel" barge-in while she reads DIFFERENT words: no time-match, no drop -
    # and even time-matched words stay when the joint gate never closed on echo.
    own = _own_with_playback()
    text, _ = own.strip("stop cancel", protect=["voxa"], evidence="echo",  # noqa: B005
                        heard_with_times=[("stop", 1.15, 1.4), ("cancel", 1.7, 2.0)],
                        joint_closed_at=lambda at: False)
    assert text == "stop cancel"
    # The rule FIRES around "cancel" (time-match + measured echo): protected or not, it is her
    # echo at that instant - the task's exact wording: kept UNLESS that exact rule fires.
    text, _ = own.strip("stop cancel", protect=["voxa"], evidence="echo",  # noqa: B005
                        heard_with_times=[("stop", 3.5, 3.8), ("cancel", 1.15, 1.4)],
                        joint_closed_at=lambda at: True)
    assert text == "stop"


def test_joint_closed_at_is_consulted_per_word_not_per_utterance():
    # The gate closed only around the FIRST word's moment: only that word is echo.
    own = _own_with_playback()

    def closed_near(at, near=(1.15, 1.4)):
        return near[0] - 0.2 <= at <= near[1] + 0.2

    text, _ = own.strip("cancel the download", protect=["voxa"], evidence="echo",  # noqa: B005
                        heard_with_times=[("cancel", 1.15, 1.4), ("the", 1.45, 1.6),
                                          ("download", 1.8, 2.2)],
                        joint_closed_at=closed_near)
    # Both "the" (1.45, in range) and "cancel" time-match + closed: out. "download" at 1.8
    # time-matches her "download" (1.6) but the gate was NOT closed near 1.8: the user's.
    assert text == "download"


def test_word_times_that_do_not_align_with_the_transcript_delete_nothing():
    own = _own_with_playback()
    text, share = own.strip("cancel the download", protect=["voxa"], evidence="echo",  # noqa: B005
                            heard_with_times=[("cancel", 1.15, 1.4)],  # fewer words than text
                            joint_closed_at=lambda at: True)
    assert text == "cancel the download" and share == 0.0


def test_degraded_text_only_path_is_unchanged():
    # No word times at all: the f-era lexical filter keeps working exactly as before (the
    # degraded path, handoff 6.5), including protected words.
    own = _own_with_playback()
    text, _ = own.strip("cancel the download of the recipe", protect=["voxa"], evidence="echo")  # noqa: B005
    assert text != "cancel the download of the recipe"


def test_followup_after_wake_word_keeps_boilerplate_shared_with_last_reply():
    # A "what is the capital of X" follow-up after her "... is the capital of Y." reply
    # shares her own boilerplate but the user spoke (the wake word proves it): keep it all.
    own = OwnSpeech()
    own.started("Tokyo is the capital of Japan.")
    own.finished()
    heard = "voxa what is the capital of italy"
    assert own.is_echo(heard, protect=["voxa"]) is False
    assert own.strip(heard, protect=["voxa"])[0] == heard


def test_a_short_echo_at_the_start_is_her_own_voice():
    # Under SHORT_HEARD_WORDS heard words, a 2-word run of her own recent speech at the start
    # is echo (SHORT_HEARD_RUN). e3e1a13 left that rule unused, so "still working" leaking
    # from her "Still working on it." reached the turn as if the user had said it.
    os = OwnSpeech()
    os.started("Still working on it.")
    assert os.is_echo("still working")
    assert os.strip("still working stop", protect=["stop"])[0] == "stop"  # noqa: B005
    # Two chance words that are NOT a run of her speech stay the user's.
    assert not os.is_echo("working late")
