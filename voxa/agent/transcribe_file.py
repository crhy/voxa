from __future__ import annotations

import os

AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm")

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

#: One piece handed to the model at a time: thirty seconds of mono 16 kHz PCM (#195).
CHUNK_SECONDS = 30
CHUNK_BYTES = CHUNK_SECONDS * SAMPLE_RATE * BYTES_PER_SAMPLE


def pieces(pcm: bytes, seconds: int = 30) -> list[bytes]:
    size = seconds * SAMPLE_RATE * BYTES_PER_SAMPLE
    return [pcm[i : i + size] for i in range(0, len(pcm), size)]


def _stem(source: str) -> str:
    stem = os.path.basename(source)
    dot = stem.rfind(".")
    if dot > 0:
        stem = stem[:dot]
    return stem


def output_path(source: str) -> str:
    folder = os.path.dirname(source)
    name = _stem(source) + ".txt"
    return os.path.join(folder, name) if folder else name


def seconds_of(byte_count: int) -> float:
    """How much audio a number of PCM bytes holds."""
    return byte_count / (SAMPLE_RATE * BYTES_PER_SAMPLE)


def elapsed_phrase(seconds: float) -> str:
    """How much audio has gone by, the way it is said: "6 minutes", "2 hours"."""
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} minute" + ("s" if minutes != 1 else "")
    hours, minutes = divmod(minutes, 60)
    text = f"{hours} hour" + ("s" if hours != 1 else "")
    if minutes:
        text += f" {minutes} minute" + ("s" if minutes != 1 else "")
    return text


def tidy(texts: list[str]) -> str:
    return " ".join(" ".join(texts).split())


def spoken_done(source: str, words: int, saved: str) -> str:
    word = "word" if words == 1 else "words"
    return f"I transcribed {_stem(source)}: {words} {word}, saved as {saved}."