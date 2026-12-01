from voxa.bargein import SETTLED_SAMPLES, BargeInGate, is_own_voice, overlap


def test_overlap_table():
    assert overlap("", "hello world") == 0.0
    assert overlap("a b!", "a b") == 0.0
    assert overlap("Hello, World!", "world") == 0.5
    assert overlap("hello world", "HELLO World") == 1.0
    assert overlap("stop talking now", "talking") == 1 / 3
    assert overlap("tomorrow tomorrow", "tomorrow") == 1.0


def test_is_own_voice_own_sentence():
    sentence = "Please continue with the quarterly report"
    assert is_own_voice(sentence, sentence)
    assert is_own_voice("quarterly report", sentence)


def test_is_own_voice_real_interruption():
    sentence = "Please continue with the quarterly report"
    assert is_own_voice("wait what about tomorrow", sentence) is False
    assert is_own_voice("wait what about tomorrow", "the weather today", sentence) is False


def test_is_own_voice_noise():
    sentence = "Please continue with the quarterly report"
    assert is_own_voice("", sentence)
    assert is_own_voice("stop", sentence) is False  # a bare stop word is a real interruption
    assert is_own_voice("hmm", sentence)


def test_gate_opens_after_four_loud_ticks():
    gate = BargeInGate()
    for _ in range(SETTLED_SAMPLES):  # teach the baseline so the gate trusts it
        gate.note_speaking_level(0.0)
    assert gate.baseline == 0.0
    for _ in range(3):
        assert gate.update(0.5, gate.baseline) is False
    assert gate.update(0.5, gate.baseline) is True


def test_gate_tolerates_dips_between_syllables():
    # "Voxa, stop": loud, dip, loud, loud, dip, loud — four loud ticks among the last eight.
    gate = BargeInGate()
    for _ in range(SETTLED_SAMPLES):  # baseline heard her voice first
        gate.note_speaking_level(0.0)
    results = [gate.update(level, gate.baseline) for level in (0.5, 0.01, 0.5, 0.5, 0.01, 0.5)]
    assert results[-1] is True and not any(results[:-1])


def test_gate_closes_again_after_quiet():
    gate = BargeInGate()
    for _ in range(4):
        gate.update(0.5, gate.baseline)
    for _ in range(8):
        last = gate.update(0.01, gate.baseline)
    assert last is False


def test_gate_follows_rising_baseline():
    gate = BargeInGate()
    for _ in range(60):
        gate.note_speaking_level(0.1)
    assert 0.09 < gate.baseline < 0.1
    for _ in range(8):
        assert gate.update(0.15, gate.baseline) is False  # louder than her, but under twice her level
    for _ in range(3):
        assert gate.update(0.5, gate.baseline) is False
    assert gate.update(0.5, gate.baseline) is True


def test_gate_stays_shut_at_baseline_level():
    gate = BargeInGate()
    for _ in range(20):
        gate.note_speaking_level(0.1)
    for _ in range(10):
        assert gate.update(gate.baseline, gate.baseline) is False


def test_gate_reset_clears_streak_only():
    gate = BargeInGate()
    for _ in range(20):
        gate.note_speaking_level(0.1)
    for _ in range(6):
        gate.update(0.5, gate.baseline)
    gate.reset()
    assert gate.update(0.5, gate.baseline) is False
    assert gate.baseline > 0.0


def test_a_single_stop_word_is_a_real_interruption():
    from voxa.bargein import is_own_voice

    speaking = "Larry Silverstein leased the World Trade Center shortly before the attacks."
    assert is_own_voice("stop", speaking) is False
    assert is_own_voice("Voxa", speaking) is False
    assert is_own_voice("uh", speaking) is True
    assert is_own_voice("stop", "Please stop the car now.") is True  # she is saying that word herself


def test_two_stray_words_are_her_own_voice_but_a_stop_word_always_counts():
    from voxa.bargein import is_own_voice

    speaking = "Edgar Allan Poe was a celebrated American author."
    assert is_own_voice("a celibate", speaking) is True
    assert is_own_voice("voxa stop", speaking) is False
    assert is_own_voice("box a stop", speaking) is False
    assert is_own_voice("what about his wife", speaking) is False
    assert is_own_voice("stop", "Say stop dictating when you are done.") is True


def test_wake_word_said_in_one_breath_with_a_soft_first_consonant():
    from voxa.conversation import strip_wake_word

    assert strip_wake_word("Box open Pluma", "voxa") == "open Pluma"
    assert strip_wake_word("Laksa, what's the weather tomorrow?", "voxa") == "what's the weather tomorrow"
    assert strip_wake_word("Locks a open the calculator", "voxa") == "open the calculator"
    assert strip_wake_word("Voxa open Pluma", "voxa") == "open Pluma"
    # Ordinary speech and other names must not wake her.
    for text in ("Lots of people came", "Comment, what time is it?", "Jasper, stop.", "Cosmo, open the calculator.",
                 "Boxing making note", "The box is open", "Open Pluma"):
        assert strip_wake_word(text, "voxa") is None, text


def test_her_own_voice_misheard_into_other_words_is_not_a_person():
    from voxa.bargein import is_own_voice, sounds_like

    # Traced on the real desktop: she said the first, Whisper wrote the second, and she stopped herself.
    assert sounds_like("Bmc, done, themes,", "BLC doesn't seem to be open.") >= 0.5
    assert is_own_voice("Bmc, done, themes,", "BLC doesn't seem to be open.", raw="Bmc, done, themes,") is True
    assert is_own_voice("stop", "Stopping dictation.", raw="Stop indictation.") is True
    # A person still gets through.
    spoken = "Edgar Allan Poe was a celebrated American author."
    assert is_own_voice("voxa stop", spoken, raw="was a celebrated American Voxa stop") is False
    assert is_own_voice("what about his wife", spoken, raw="what about his wife") is False
    assert is_own_voice("stop", spoken, raw="stop") is False


def test_her_own_sentence_with_an_interrupt_word_in_it_is_her():
    # Both traced on 14 October: she stopped herself reading the Ten Commandments.
    speaking = "**Do not commit adultery.**\n2. **Do not murder.**\n3. **Do not steal.**"
    assert is_own_voice("3. Do not stop.", speaking, raw="3. Do not stop.") is True
    speaking = "**Do not lie.**\n5. **Do not falsify accounts or cheat.**\n6. **Do not bear false witness.**"
    raw = "Voxa. Commands or cheat. Voxa. Commands or cheat. Voxa. Do not bear false witness."
    assert is_own_voice("voxa commands or cheat voxa commands or cheat voxa do voxa do", speaking, raw=raw) is True
    # A person interrupting the same sentence still gets through.
    for heard in ("stop", "Voxa, stop.", "Stop, stop.", "Please stop.", "Wait, wait.", "Voxa, what about lying?"):
        assert is_own_voice(heard, speaking, raw=heard) is False, heard


# The three false interrupts traced on 30 November (barge.log, live-2026-11-30): her own reply
# came back through the microphone, Whisper misheard it, and the old word check compared WORDS,
# found none of them, and called it an interruption. The echo keeps the SOUNDS and the timing.

ECHO_MISHEARINGS = [
    ("I am Voxa.", "I am blocked out."),
    ("The Holocaust killed about 6 million Jews.", "The whole talk feels about thickness."),
]


def test_misheard_echoes_are_her_own_voice():
    for speaking, heard in ECHO_MISHEARINGS:
        assert is_own_voice(heard, speaking, raw=heard) is True, heard


def test_misheard_echo_still_needs_a_person_to_be_a_person():
    # The same words said by a person stay interruptions: no timing, no sounds.
    assert is_own_voice("the whole book feels about thickness", "Edgar Allan Poe was a celebrated American author.",
                        raw="the whole book feels about thickness") is False
    assert is_own_voice("I am blocked out", "Please continue with the quarterly report",
                        raw="I am blocked out") is False


def test_the_third_november_echo_never_interrupts_at_its_own_energy():
    # "Ola Kamul S.D.I." misheard as "All in the mail, SDF." is too far away in letters for the
    # text check; the energy cross-check has to catch it. The gate opened 1-4 s into her reply at
    # 0.047-0.131 (~3x the baseline of 0.016-0.044) with rhY silent: the echo reference says this
    # is her own playback, so the gate must not open and the words are never even judged.
    gate = BargeInGate()
    peak, soft = 0.131, 0.03          # her syllable peaks vs the moving average
    ref_peak, ref_soft = 0.40, 0.09   # the same on the echo reference (gain ~ 1/3)
    pattern = [soft, soft, peak, soft, peak, peak, soft, peak]
    ref_pattern = [ref_soft, ref_soft, ref_peak, ref_soft, ref_peak, ref_peak, ref_soft, ref_peak]
    for _ in range(SETTLED_SAMPLES):
        gate.note_speaking_level(soft)
        gate.update(soft, gate.baseline, ref_soft)
    for _ in range(5):
        for level, ref in zip(pattern, ref_pattern, strict=True):
            gate.note_speaking_level(level)
            assert gate.update(level, gate.baseline, ref) is False, "echo tick opened the gate"
    assert gate.echo_gain > 0.2  # the echo path is learned, and it does the rejecting


def test_a_voice_over_her_echo_still_opens_the_gate():
    # The same echo stream, then a person clearly above it (traced real case: rhY's "Boxa, stop"
    # reached 0.99 while her own echo peaked near 0.13).
    gate = BargeInGate()
    peak, soft = 0.131, 0.03
    ref_peak, ref_soft = 0.40, 0.09
    pattern = [soft, soft, peak, soft, peak, peak, soft, peak]
    ref_pattern = [ref_soft, ref_soft, ref_peak, ref_soft, ref_peak, ref_peak, ref_soft, ref_peak]
    for _ in range(SETTLED_SAMPLES):
        gate.note_speaking_level(soft)
        gate.update(soft, gate.baseline, ref_soft)
    opened = [gate.update(level, gate.baseline, ref) for level, ref in zip(pattern, ref_pattern, strict=True)]
    assert not any(opened)
    for _ in range(3):
        assert gate.update(0.40, gate.baseline, ref_peak) is False
    assert gate.update(0.40, gate.baseline, ref_peak) is True  # four loud ticks above her own echo


def _echo_lines():
    # (speaking, heard) lines that must NEVER interrupt: the three November echoes plus the older
    # traced ones in test_bargein above.
    return ECHO_MISHEARINGS + [
        ("BLC doesn't seem to be open.", "Bmc, done, themes,"),
        ("**Do not commit adultery.**\n2. **Do not murder.**\n3. **Do not steal.**", "3. Do not stop."),
        ("Please stop the car now.", "stop"),
        ("Stopping dictation.", "Stop indictation."),
    ]


def _person_lines():
    # (speaking, heard) lines of REAL interruptions (rhY's "stop", "wait", "Voxa stop", requests).
    return [
        ("Please continue with the quarterly report", "wait what about tomorrow"),
        ("Edgar Allan Poe was a celebrated American author.", "what about his wife"),
        ("Edgar Allan Poe was a celebrated American author.", "voxa stop"),
        ("Edgar Allan Poe was a celebrated American author.", "stop"),
        ("his works exploring the depths of human psychology, and famous for his tales of the macabre",
         "Boxa, stop. Boxa, stop. Boxa, stop."),
        ("**Do not lie.**\n5. **Do not falsify accounts or cheat.**\n6. **Do not bear false witness.**",
         "Voxa, what about lying?"),
        ("Opening the calculator.", "wait, wait, what is twenty and four"),
    ]


def test_false_interrupt_and_barge_in_recall_numbers():
    """Gate metric: print false-interrupt and barge-in recall numbers; fail if either drops.

    false_interruptions: echo lines the text check still calls an interruption (must be 0 — it
    was 3 on 30 November). barge_in_recall: fraction of real user interruptions that still pass.
    """
    false_interruptions = sum(1 for speaking, heard in _echo_lines()
                              if is_own_voice(heard, speaking, raw=heard) is False)
    total = len(_person_lines())
    kept = sum(1 for speaking, heard in _person_lines()
               if is_own_voice(heard, speaking, raw=heard) is False)
    recall = kept / total
    print(f"false_interruptions: {false_interruptions} of {len(_echo_lines())} echo lines")
    print(f"barge_in_recall: {recall:.4f} ({kept}/{total} user lines)")
    assert false_interruptions == 0
    assert recall >= 1.0
