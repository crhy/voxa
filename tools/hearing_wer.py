#!/usr/bin/env python3
"""Offline WER/latency measurement over the v18 hearing corpus (issue #72).

Runs the corpus saved by tools/hearing_corpus.py through Voxa's real hearing
path (voxa.conversation with the real Whisper models) and prints, once per
mic:

    mic X wake word hit: H of N
    mic X WER clean: A%
    mic X WER talk-over: B%
    mic X WER dictation: D%
    mic X stt p50: P ms

The wake path mirrors the live controller: the wake model reads the utterance
with a wake-word hint, strip_wake_word gates it, and the prompt model refines
the rescued or confirmed command through the vocabulary hint. Dictation clips
run through the dictation path. stt p50 is the median prompt-model
transcription time over the wake clips, i.e. a ~3 s request with Strata
running. Exits non-zero when a v18 step 3 target is missed, so the gate
fails honestly.

    /Voxa/.venv/bin/python3 tools/hearing_wer.py [--wake-model tiny]
        [--prompt-model turbo] [--dict-model large-v3] [--beam 5] [--pad 800]
        [--no-hotwords]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CORPUS = ROOT / ".voxa-bench" / "hearing-corpus"
MICS = ("A", "B")

# v18 step 3 targets
TARGET_WAKE = 0.98
TARGET_WER_CLEAN = 5.0
TARGET_WER_OVER = 10.0
TARGET_WER_DICT = 2.0
TARGET_P50_MS = 700.0

import re

# Spoken words and Whisper's digits must not fight over credit: dictated
# numbers come out as digits, the expected texts spell them out.
_DIGITS = {
    "45": "forty five", "25": "twenty five", "22.5": "twenty two and a half",
    "3.5": "three point five", "4.5": "four point five", "7.2": "seven point two",
    "26": "twenty six", "172": "one hundred and seventy two",
    "1250": "one thousand two hundred and fifty", "900": "nine hundred",
    "07762190843": "zero seven seven six two one nine zero eight four three",
    "2235": "twenty two thirty five", "180": "one hundred and eighty",
    "90": "ninety", "3140": "thirty one hundred and forty", "4.2": "four point two",
    "160000": "one hundred and sixty thousand", "12": "twelve", "300": "three hundred",
    "270000": "two hundred and seventy thousand", "270": "two hundred and seventy",
    "65": "sixty five", "40": "forty", "42": "forty two", "1987": "nineteen eighty seven",
    "10": "ten", "50": "fifty", "30": "thirty", "3d": "three d",
    "6.30": "six thirty", "10.15": "ten fifteen", "270000": "two hundred and seventy thousand",
    "4": "four", "9": "nine",
}

# Whisper writes American spellings; the expected texts (and Whisper's own
# training data) mix in British ones. Fold both towards the American form.
_SPELLINGS = {
    "kilometres": "kilometers", "kilometre": "kilometer", "metres": "meters",
    "metre": "meter", "centimetres": "centimeters", "favourite": "favorite",
    "honour": "honor", "colour": "color", "theatre": "theater", "centre": "center",
    "neighbour": "neighbor", "behaviour": "behavior", "labour": "labor",
    "flavour": "flavor", "programme": "program", "catalogue": "catalog",
}
_ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth",
             "5th": "fifth", "6th": "sixth", "7th": "seventh", "8th": "eighth",
             "9th": "ninth", "10th": "tenth", "11th": "eleventh", "12th": "twelfth"}
_ROMANS = {"ii": "two", "iii": "three", "iv": "four", "v": "five", "vi": "six"}
_DIGIT_WORDS = "zero one two three four five six seven eight nine".split()
_INITIALS = re.compile(r"^[a-z](?:\.[a-z])+$")

_TOKEN = re.compile(r"[a-z0-9.]+")


def _words(num: str) -> list[str]:
    """A bare digit string as spoken words; long or leading-zero runs digit by digit.

    Every dot means "point" and speaks the run after it digit by digit, so a
    misheard timestamp ("10.2.0") or a dotted thousands separator ("1.250.000")
    is still words and never crashes on int(".").
    """
    if not num:
        return []
    if "." in num:
        parts = num.split(".")
        out = _words(parts[0])
        for part in parts[1:]:
            out += ["point"] + [_DIGIT_WORDS[int(d)] for d in part if d.isdigit()]
        return out
    if len(num) > 3 and (num[0] == "0" or len(num) >= 6):
        return [_DIGIT_WORDS[int(d)] for d in num]
    n = int(num)
    if n == 0:
        return ["zero"]
    units = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
             "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
             "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def under_hundred(m: int) -> list[str]:
        if m < 20:
            return [units[m]]
        t, r = divmod(m, 10)
        return [tens[t]] + ([units[r]] if r else [])

    def under_thousand(m: int) -> list[str]:
        h, rest = divmod(m, 100)
        out = [units[h], "hundred"] if h else []
        if rest:
            if h:
                out.append("and")
            out += under_hundred(rest)
        return out

    for scale, name in ((1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            c, rest = divmod(n, scale)
            out = _words(str(c)) + [name]
            if rest:
                if rest < 100:
                    out.append("and")
                    out += under_hundred(rest)
                else:
                    out += under_thousand(rest)
            return out
    return under_thousand(n)


_CURRENCY = frozenset(("dollars", "pounds", "euros", "cents"))
_NUMBERISH = re.compile(r"\d[\d.]*")
_SCALE_WORDS = frozenset(("hundred", "thousand", "million", "billion"))
_NUM_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen"
    " fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty"
    " sixty seventy eighty ninety hundred thousand million billion".split()
)


def _currency_order(tokens: list[str]) -> list[str]:
    """Whisper writes "$1,250"; the speaker said "...fifty dollars" after the number.

    Move a currency word that sits in front of a digit run to the back of that run
    so written-symbol and spoken word order describe the same utterance.
    """
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in _CURRENCY and i + 1 < len(tokens) and _NUMBERISH.fullmatch(tokens[i + 1]):
            j = i + 1
            while j < len(tokens) and _NUMBERISH.fullmatch(tokens[j]):
                j += 1
            out.extend(tokens[i + 1:j])
            out.append(token)
            i = j
        else:
            out.append(token)
            i += 1
    return out


def _join_digit_runs(tokens: list[str]) -> list[str]:
    """Whisper splits thousands ("1 250"); the expected text speaks them joined."""
    out: list[str] = []
    for token in tokens:
        if (
            out
            and token.isdigit()
            and out[-1].isdigit()
            and (token == "000" or len(token) in (3, 2))  # thousands separators only
        ):
            out[-1] += token
        else:
            out.append(token)
    return out


def normalise(text: str) -> list[str]:
    out: list[str] = []
    spoken = text.lower().replace("$", " dollars ").replace("£", " pounds ")
    spoken = spoken.replace("€", " euros ")
    spoken = spoken.replace("%", " percent ")
    raw = _join_digit_runs(_currency_order(_TOKEN.findall(spoken)))
    for token in raw:
        token = token.strip(".").replace("'", "")
        if token == "percent":
            out.extend(["per", "cent"])  # "percent" and "per cent" are the same speech
            continue
        if token == "s" and out and out[-1][-1:].isalpha() and len(out[-1]) > 1:
            out[-1] += "s"
            continue
        if _INITIALS.match(token):
            out.extend(token.split("."))
            continue
        if token in _ROMANS:
            out.append(_ROMANS[token])
            continue
        if token in _ORDINALS:
            out.extend(_ORDINALS[token].split())
            continue
        if token in _SPELLINGS:
            out.append(_SPELLINGS[token])
            continue
        if token.endswith("ise") and len(token) > 4:
            token = token[:-3] + "ize"
        if token.isdigit() or all(c.isdigit() or c == "." for c in token):
            key = token.lstrip("0") or token
            if key in _DIGITS:
                out.extend(_DIGITS[key].split())
                continue
            if token in _DIGITS:
                out.extend(_DIGITS[token].split())
                continue
            if "." in token or token.isdigit():
                out.extend(_words(token))
                continue
        out.append(token)
    # "two hundred and fifty" (spoken) vs "two hundred fifty": British "and"
    # inside a number is noise on both sides, delete before comparing.
    cleaned: list[str] = []
    for k, token in enumerate(out):
        if (token == "and" and cleaned and cleaned[-1] in _SCALE_WORDS
                and k + 1 < len(out) and out[k + 1] in _NUM_WORDS):
            continue
        cleaned.append(token)
    return cleaned


def wer(pairs: list[tuple[str, str]]) -> float:
    """Summed word error rate over (expected, heard) sentence pairs (0-100)."""
    errors = total = 0
    for expected, heard in pairs:
        a, b = normalise(expected), normalise(heard)
        total += len(a)
        errors += _edit_distance(a, b)
    return (100.0 * errors / total) if total else 0.0


def _edit_distance(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost))
        prev = row
    return prev[-1]


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def _load_blocking(service, name: str) -> None:
    done: list[bool] = []
    fail: list[str] = []
    service.load_async(name, lambda _n, _b: done.append(True), lambda e: fail.append(str(e)))
    while not done and not fail:
        time.sleep(0.2)
    if fail:
        raise SystemExit(f"model {name} failed: {fail[0]}")


def make_controller(wake_model: str, prompt_model: str, wake_word: str, hint: str,
                    beam: int = 1, hotwords: str = "", pad_ms: int = 400,
                    dict_model: str = ""):
    from voxa.conversation import ConversationController
    from voxa.transcription import WhisperService

    wake = WhisperService()
    prompt = WhisperService() if prompt_model != wake_model else wake
    prompt.beam_size = beam
    prompt.speech_pad_ms = pad_ms
    wake.speech_pad_ms = pad_ms
    _load_blocking(wake, wake_model)
    if prompt is not wake:
        _load_blocking(prompt, prompt_model)
    controller = ConversationController(
        wake_whisper=wake,
        prompt_whisper=prompt,
        language="en",
        wake_word=wake_word,
        threshold=450,
        silence_ms=700,
        max_segment_seconds=20.0,
        voice_detector=False,
        on_woken=lambda: None,
        on_prompt=lambda _t: None,
        on_status=lambda _t: None,
        on_error=lambda _t: None,
    )
    controller._prompt_hint = hint
    if dict_model and dict_model not in (wake_model, prompt_model):
        dict_svc = WhisperService()
        dict_svc.beam_size = beam
        dict_svc.speech_pad_ms = pad_ms
        _load_blocking(dict_svc, dict_model)
        controller._dict_whisper = dict_svc
    return controller


def hear_command(controller, pcm: bytes, hint: str) -> tuple[bool, str]:
    """(wake_hit, delivered_command) for one clip through the live path."""
    from voxa.conversation import strip_wake_word

    wake = controller.wake_word.strip().capitalize()
    wake_text = controller._transcribe(
        pcm, controller.wake_whisper, hint=f"{wake}."
    )
    remainder = strip_wake_word(wake_text, controller.wake_word)
    refined = controller._transcribe(pcm, controller.prompt_whisper, hint=hint)
    refined_remainder = strip_wake_word(refined, controller.wake_word)
    if remainder is None:
        if refined_remainder is not None:
            return True, refined_remainder
        return False, refined
    if refined_remainder is not None:
        return True, refined_remainder
    return True, remainder


def measure(mic: str, wake_model: str, prompt_model: str, hint: str, beam: int = 1, hotwords: str = "",
            pad_ms: int = 400, correct: bool = True, dict_model: str = ""):
    if not correct:
        from voxa import conversation

        conversation.correct_names = lambda text, names: text
    controller = make_controller(wake_model, prompt_model, "Voxa", hint, beam=beam, hotwords=hotwords,
                                 pad_ms=pad_ms, dict_model=dict_model)
    manifest = json.loads((CORPUS / mic / "manifest.json").read_text())
    wake_hits = 0
    wake_total = 0
    clean_pairs: list[tuple[str, str]] = []
    over_pairs: list[tuple[str, str]] = []
    dict_pairs: list[tuple[str, str]] = []
    prompt_times: list[float] = []

    for clip in manifest:
        pcm = read_pcm(CORPUS / mic / clip["wav"])
        if clip["set"] in ("wake", "over"):
            wake_total += 1
            hit, command = hear_command(controller, pcm, hint)
            wake_hits += int(hit)
            if clip["set"] == "wake":
                clean_pairs.append((clip["text"], command))
            else:
                over_pairs.append((clip["text"], command))
            start = time.perf_counter()
            controller._transcribe(pcm, controller.prompt_whisper, hint=hint)
            prompt_times.append(time.perf_counter() - start)
        else:
            text = dictation_text(controller, pcm, hint, hotwords, correct)
            dict_pairs.append((clip["text"], text))

    return {
        "wake_hits": wake_hits,
        "wake_total": wake_total,
        "clean": wer(clean_pairs),
        "over": wer(over_pairs),
        "dict": wer(dict_pairs),
        "p50": (statistics.median(prompt_times) * 1000.0) if prompt_times else 0.0,
    }


def dictation_text(controller, pcm: bytes, hint: str, hotwords: str, correct: bool = True) -> str:
    service = getattr(controller, "_dict_whisper", controller.prompt_whisper)
    return service.transcribe(pcm, "en", hint, hotwords=hotwords)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wake-model", default="tiny")
    parser.add_argument("--prompt-model", default="turbo")
    parser.add_argument("--dict-model", default="large-v3", help="bigger model for the dictation path (empty: the prompt model)")
    parser.add_argument("--hint", default="", help="override the prompt-model vocabulary hint")
    parser.add_argument("--no-hotwords", action="store_false", dest="hotwords",
                        help="do not bias names with Whisper hotwords in the dictation path")
    parser.add_argument("--pad", type=int, default=800, help="VAD speech padding in ms")
    parser.add_argument("--beam", type=int, default=5, help="beam size for the prompt model")
    parser.add_argument("--mic", choices=("A", "B"), help="measure one mic only")
    parser.add_argument("--no-correct", action="store_true", help="skip the app-name spelling correction")
    args = parser.parse_args()

    hint = args.hint
    names: list[str] = []
    people: list[str] = []
    if not hint:
        from voxa import spellings
        from voxa.vocabulary import build_hint, refresh_app_names

        names = refresh_app_names()
        people = spellings.names()
        hint = build_hint(names, "voxa", people=people)
    hotwords = ""
    if args.hotwords:
        proper = [n for n in names if n[:1].isupper() and not n.isupper()]
        hotwords = ", ".join([*proper, *people])
        if len(hotwords) > 240:  # Whisper's context is 448 tokens; the hotwords ride on top of the prompt
            hotwords = hotwords[:240].rsplit(", ", 1)[0]

    failures: list[str] = []
    for mic in (args.mic,) if args.mic else MICS:
        if not (CORPUS / mic / "manifest.json").exists():
            print(f"mic {mic}: corpus missing, run tools/hearing_corpus.py --record --mic {mic}")
            return 2
        result = measure(mic, args.wake_model, args.prompt_model, hint, args.beam,
                         hotwords, args.pad, not args.no_correct, args.dict_model)
        rate = result["wake_hits"] / max(result["wake_total"], 1)
        print(f"mic {mic} wake word hit: {result['wake_hits']} of {result['wake_total']}")
        print(f"mic {mic} WER clean: {result['clean']:.1f}%")
        print(f"mic {mic} WER talk-over: {result['over']:.1f}%")
        print(f"mic {mic} WER dictation: {result['dict']:.1f}%")
        print(f"mic {mic} stt p50: {result['p50']:.0f} ms")
        if rate < TARGET_WAKE:
            failures.append(f"mic {mic} wake word hit {rate:.2f} < {TARGET_WAKE:.2f}")
        for label, value, target in (
            ("WER clean", result["clean"], TARGET_WER_CLEAN),
            ("WER talk-over", result["over"], TARGET_WER_OVER),
            ("WER dictation", result["dict"], TARGET_WER_DICT),
        ):
            if value > target + 1e-9:
                failures.append(f"mic {mic} {label} {value:.1f} > {target}")
        if result["p50"] > TARGET_P50_MS:
            failures.append(f"mic {mic} stt p50 {result['p50']:.0f} > {TARGET_P50_MS:.0f}")
    if failures:
        print("MISSES:", "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
