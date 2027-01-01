"""What the bundled Kokoro voice can speak, and when each word of it is heard.

Kokoro takes phonemes, not letters, so one model speaks every language whose sounds are in
its alphabet. SPOKEN lists the languages that were measured (2027-01-01: three everyday
sentences each, transcribed back by Whisper large-v3-turbo with at most 7 % wrong letters).
Japanese and Chinese need their own reading rules and Korean and Arabic have sounds Kokoro
lacks; those are spoken by eSpeak NG until they have a better local voice.

The word times drive the lip sync and the echo evidence. They come from the phoneme lengths
the model itself used (tools/kokoro_durations.py makes the graph report them); a graph that
does not report them gives an even spread instead.

The voices are the ones Whisper understood best without being told the language.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator

# language id -> (eSpeak NG language of its phonemes, female voice, male voice)
SPOKEN: dict[str, tuple[str, str, str]] = {
    "spanish": ("es", "ef_dora", "em_alex"),
    "french": ("fr-fr", "ff_siwis", "bm_daniel"),
    "german": ("de", "bf_emma", "bm_george"),
    "italian": ("it", "if_sara", "im_nicola"),
    "portuguese": ("pt-br", "pf_dora", "pm_alex"),
    "hindi": ("hi", "hf_alpha", "hm_omega"),
    "russian": ("ru", "bf_isabella", "am_michael"),
}


def language_meta(name: str) -> dict:
    """The design of a language voice such as "german-female"; {} for any other name."""
    language, _, gender = name.partition("-")
    if language not in SPOKEN or gender not in ("female", "male"):
        return {}
    lang, female, male = SPOKEN[language]
    return {"voice": name, "engine": "kokoro", "blend": {female if gender == "female" else male: 1.0}, "lang": lang}


_BREAK = re.compile(r"[.,;:!?…]+[\"'”’)]*$")


def _word_ends(words: list[str], groups: list[str]) -> list[float]:
    """Where each word ends, counted in phonemes over ``groups`` (the phonemes between spaces).

    One group per word is the usual case. eSpeak joins some words ("of the") and spells numbers
    out, and there the phonemes are shared out by the length of the words.
    """
    if len(words) == len(groups):
        sizes: list[float] = [len(group) for group in groups]
    else:
        weights = [sum(4 if ch.isdigit() else 1 for ch in word) for word in words]
        scale = sum(map(len, groups)) / max(1, sum(weights))
        sizes = [weight * scale for weight in weights]
    ends, total = [], 0.0
    for size in sizes:
        total += size
        ends.append(total)
    return ends


def word_ends(text: str, phonemes: str) -> tuple[list[str], list[float]]:
    """The words of ``text`` and where each ends in ``phonemes`` (spaces not counted).

    Sentences and clauses are matched first, so one joined word never shifts the next clause.
    """
    words = [word for word in text.split() if any(ch.isalnum() for ch in word)]
    groups = phonemes.split()

    def clauses(items: list[str]) -> list[list[str]]:
        found: list[list[str]] = [[]]
        for item in items:
            found[-1].append(item)
            if _BREAK.search(item):
                found.append([])
        return [clause for clause in found if clause]

    word_clauses, group_clauses = clauses(words), clauses(groups)
    if len(word_clauses) != len(group_clauses):
        return words, _word_ends(words, groups)
    ends: list[float] = []
    offset = 0.0
    for some_words, some_groups in zip(word_clauses, group_clauses, strict=True):
        ends += [offset + end for end in _word_ends(some_words, some_groups)]
        offset += sum(map(len, some_groups))
    return words, ends


def speak(kokoro, text: str, style, speed: float, lang: str) -> Iterator[tuple[object, int, list]]:
    """Yield ``(audio, sample rate, [(word, start_s, duration_s), ...])`` batch by batch.

    The batches, their trimming and the pause between them are the ones of
    ``Kokoro.create_stream``; the word times count from the start of the first batch.
    """
    import numpy as np
    from kokoro_onnx.chunker import pause_after, split_phonemes
    from kokoro_onnx.config import MAX_PHONEME_LENGTH

    phonemes = " ".join(kokoro.tokenizer.phonemize(text, lang).split())
    batches = split_phonemes(phonemes, MAX_PHONEME_LENGTH)
    if not batches:
        raise ValueError("nothing to speak")
    words, ends = word_ends(text, phonemes)
    spoken = 0  # phonemes heard so far
    clock = 0.0  # seconds of audio so far
    start = 0.0  # where the next word begins
    done = 0  # words already timed
    for index, batch in enumerate(batches):
        audio, rate, timings = kokoro.create_timed(
            batch, voice=style, speed=speed, lang=lang, is_phonemes=True, sentence_pause=0.0, clause_pause=0.0
        )
        if index + 1 < len(batches):
            audio = np.concatenate([audio, np.zeros(int(pause_after(batch, 0.25, 0.1) * rate), dtype=audio.dtype)])
        seconds = len(audio) / rate
        marks = [(clock + t.start, clock + t.end) for t in timings if t.phoneme != " "]
        if not marks:
            count = max(1, len(batch.replace(" ", "")))
            marks = [(clock + seconds * i / count, clock + seconds * (i + 1) / count) for i in range(count)]
        timed = []
        last = index + 1 == len(batches)
        while done < len(words) and (ends[done] <= spoken + len(marks) + 1e-6 or last):
            position = min(max(ends[done] - spoken, 0.0), float(len(marks)))
            inside = max(0, math.ceil(position - 1e-6) - 1)  # the phoneme the word ends in
            begin, end = marks[inside]
            stop = begin + (end - begin) * (position - inside)
            first = ends[done - 1] - spoken if done else 0.0
            if 0 <= first < len(marks) and abs(first - round(first)) < 1e-6:
                start = max(start, marks[round(first)][0])  # the gap before a word is not part of it
            timed.append((words[done], start, max(0.0, stop - start)))
            start = max(start, stop)
            done += 1
        spoken += len(marks)
        clock += seconds
        yield audio, rate, timed
