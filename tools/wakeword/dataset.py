"""Training-set construction for the Voxa wake model.

Positives: Piper-synthesised "Voxa" forms (several speakers, speeds, pitches), placed at a random
offset inside a 1.0 s window. Negatives: Piper-synthesised adversarial near-misses ("vodka",
"Roxa", "boxer", "box of", "vox", "Voxel", "toxic" and the misheard forms of voxa/pausewords.py),
ordinary sentences without her name, and 1.0 s cuts of the bench's non-addressed mic audio.
Augmentation: synthetic room impulse responses, the bench's own noise and music generators, gain
jitter and tape-varispeed. Deterministic for a fixed seed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voxa.bench.render import music_signal, noise_signal  # noqa: E402

from .features import N_FRAMES, N_MELS, SR, WINDOW_SAMPLES, log_mel  # noqa: E402
from .synthesize import TRAIN_VOICES, espeak_clip, read_wav, synth_clip, varispeed  # noqa: E402

# Wake forms: the bare name, the polite form, and the name opening a sentence.
WAKE_FORMS = (
    "Voxa",
    "Voxa.",
    "Hey Voxa",
    "Hey Voxa.",
    "Voxa, pause",
    "Voxa, stop",
    "Voxa, what time is it",
    "Voxa, turn on the lights",
    "Voxa, play some music",
    "Voxa, set a timer",
    "Voxa, open the browser",
    "Voxa, how are you",
    "Voxa, come here",
    "Voxa, volume down",
    "Hey Voxa, are you there",
    "Voxa, stop the music",
    "Voxa, what is the weather",
    "Voxa, read my messages",
    "Voxa, take a break",
    "Voxa, good morning",
)

# Adversarial negatives: the near-misses the text path actually produced, plus the misheard
# shapes of voxa/pausewords.py (box/fox/vox/voks + pause/paws/pours/paused/pass, connectors of/a).
ADVERSARIAL_TEXTS = (
    "vodka",
    "Vodka",
    "Roxa",
    "roxa",
    "boxer",
    "Boxer",
    "box of",
    "Box of",
    "vox",
    "Vox",
    "Voxel",
    "toxic",
    "Toxic",
    "box",
    "fox",
    "voks",
    "paws",
    "pours",
    "paused",
    "pass",
    "vaxa",
    "voxo",
    "boxa",
    "box of paws",
    "box paws",
    "fox pours",
    "voks paused",
    "vox pass",
    "box of a pause",
    "voksa",
    "voxer",
    "boxer pause",
    "box of pauses",
    "I drank vodka",
    "That boxer bit me",
    "The toxic fumes rose",
    "A vox of light",
    "Roxa called me",
    "open the box of files",
    "box of paws again",
    "the boxer paused",
)

# General speech negatives: ordinary sentences without her name.
GENERAL_TEXTS = (
    "What time is it",
    "Turn on the lights",
    "The weather in San Diego is sunny with a high of seventy two degrees",
    "Open the browser",
    "Play some music",
    "Set a timer for ten minutes",
    "How are you doing today",
    "Read my messages",
    "Stop the music",
    "Volume down",
    "Take a break",
    "Good morning",
    "I am offline right now",
    "Say stop to end this reply",
    "Cancel the timer",
    "You can say Voxa to get my attention",  # contains the name: kept out of positives only
    "The quick brown fox jumps over the lazy dog",
    "She sells seashells by the seashore",
    "How much is the gasoline",
    "What is the temperature outside",
    "Remind me to call the plumber",
    "Add milk to the shopping list",
    "Turn the volume up a little",
    "Open the file in the dictionary",
    "Who won the game last night",
    "It is raining in Seattle",
    "Book a table for two",
    "Send a message to Sam",
    "What is on the calendar",
    "Lock the doors",
)

# "You can say Voxa..." contains the name: strip it from the general pool.
GENERAL_TEXTS = tuple(t for t in GENERAL_TEXTS if "voxa" not in t.casefold())

SPEEDS = (0.85, 1.0, 1.15)

# The rhymes with "Voxa, pause" that the text path actually produced: trained double-weight,
# because the model keeps resolving them to the positive side of the rhyme.
HARD_CONFUSABLES = (
    "box of a pause",
    "box paws",
    "fox pours",
    "voks paused",
    "vox pass",
    "box of paws",
    "the boxer paused",
    "box of pauses",
    "voksa",
    "voxer",
)

# eSpeak NG (the bench engine) renders the wake forms too: anchors recall across engines, so the
# model does not overfit to Piper's spectrum (v3 measured espeak recall falling 1.0 -> 0.6).
ESPEAK_FORMS = WAKE_FORMS[:10]
ESPEAK_VOICES = ("en-us", "en-gb+f3")
ESPEAK_RATES = (150, 175, 200)  # the bench renders Voxa's echo at her own rate; vary around it

# The phonetic neighbourhood of "Voxa" that a continuous stream actually contains: windows cut
# from these joined with a gap and a neighbour are the exact distribution the false-wake stream
# measures, and the single-word negatives never covered it (v4: roxa/voxo/boxer fired at p>0.9
# in the stream while reading 0.000 alone).
CONFUSABLE_STREAM_TEXTS = (
    "roxa", "Roxa", "voxo", "voksa", "voxer", "vox", "Vox", "boxer", "Boxer", "box of",
    "box of a pause", "box paws", "fox pours", "voks paused", "vox pass", "box of paws",
    "the boxer paused", "box of pauses", "vodka", "Voxel", "toxic",
)


def make_rir(rng: np.random.Generator, rt60: float) -> np.ndarray:
    """Synthetic room impulse response: direct spike plus an exponentially decaying noise tail."""
    tail_n = int(rt60 * SR)
    tail = rng.standard_normal(tail_n).astype(np.float32)
    decay = np.exp(-np.arange(tail_n, dtype=np.float32) * 6.9 / max(rt60 * SR, 1))
    rir = np.zeros(tail_n + 64, dtype=np.float32)
    rir[0] = 1.0
    rir[1:1 + tail_n] += tail * decay * 0.35
    peak = float(np.max(np.abs(rir)))
    return rir / peak if peak > 0 else rir


def _add_interference(rng: np.random.Generator, x: np.ndarray, kind: str, snr_db: float) -> np.ndarray:
    n = len(x)
    if kind == "noise":
        src = noise_signal(rng, n)
    elif kind == "music":
        src = music_signal(rng, n)
    else:
        return x
    sig_rms = float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    target = sig_rms / (10.0 ** (snr_db / 20.0))
    src_rms = float(np.sqrt(np.mean(np.square(src)))) + 1e-9
    return x + src * (target / src_rms)


def augment(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """One augmentation pass: RIR (50 %), bench noise (40 %), bench music (15 %), gain, varispeed."""
    if rng.random() < 0.5:
        rir = make_rir(rng, rng.uniform(0.15, 0.7))
        x = np.convolve(x, rir)[:WINDOW_SAMPLES]
        if len(x) < WINDOW_SAMPLES:
            x = np.pad(x, (0, WINDOW_SAMPLES - len(x)))
    if rng.random() < 0.4:
        x = _add_interference(rng, x, "noise", rng.uniform(8.0, 25.0))
    if rng.random() < 0.15:
        x = _add_interference(rng, x, "music", rng.uniform(15.0, 30.0))
    x = x * rng.uniform(0.5, 1.4)
    if rng.random() < 0.3:
        x = varispeed(x, rng.uniform(0.82, 1.22))
        if len(x) > WINDOW_SAMPLES:
            x = x[:WINDOW_SAMPLES]
    rms = float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    return (x * (0.3 / rms)).astype(np.float32)


# The bare name is what a live stream actually delivers right after a pause: v6 measured the
# bare "Voxa" as the worst heldout form (joe 0.0 at every speed, kathleen 0.48/0.0/0.0) while
# sentence forms scored 1.0 - the model learned the name mostly in command context. Bare forms
# get their own pool and placement at the window start (the wake position).
BARE_FORMS = ("Voxa", "Voxa.", "Hey Voxa", "Voxa!", "Oh Voxa")


def place(rng: np.random.Generator, clip: np.ndarray, label: int) -> np.ndarray:
    """Place a clip at a random offset inside a 1.0 s window (label 1) or anywhere (label 0).

    Positives start exactly at the window start 40 % of the time - the position a wake word takes
    in a live stream right after a pause. Negatives do the same 30 % of the time.
    """
    win = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    if len(clip) == 0:
        return win
    if label == 1:
        if rng.random() < 0.4:
            off = 0
        else:
            room = max(WINDOW_SAMPLES - len(clip), 0)
            off = int(rng.integers(0, room + 1)) if room > 0 else 0
    elif rng.random() < 0.3:
        off = 0
    else:
        off = int(rng.integers(-len(clip) // 2, WINDOW_SAMPLES))
    start = max(0, off)
    end = min(WINDOW_SAMPLES, off + len(clip))
    if end > start:
        win[start:end] = clip[: end - start]
    return win


def _bench_nonaddressed(bench_root: Path) -> list[Path]:
    """mic.wav of every bench clip whose user and playback text carry no wake alias."""
    aliases = ("voxa", "vox a", "vaxa", "voxo", "boxa")
    full = bench_root / "full"
    out: list[Path] = []
    for d in sorted(full.iterdir()):
        truth_path = d / "truth.json"
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text())
        user = (truth.get("user") or {}).get("text") or ""
        playback = (truth.get("playback") or {}).get("text") or ""
        text = f"{user} {playback}".casefold()
        if any(a in text for a in aliases):
            continue
        mic = d / "mic.wav"
        if mic.exists():
            out.append(mic)
    return out


def _bench_texts(bench_root: Path) -> list[str]:
    """User + playback text of every bench clip: the exact sentences the false-wake stream speaks."""
    full = bench_root / "full"
    out: list[str] = []
    if not full.exists():
        return out
    for d in sorted(full.iterdir()):
        truth_path = d / "truth.json"
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text())
        for key in ("user", "playback"):
            text = (truth.get(key) or {}).get("text") or ""
            if text.strip():
                out.append(text.strip())
    return out


def build_dataset(
    out_dir: Path,
    seed: int = 0,
    bench_root: Path = Path("/home/rhy/voxa-bench-data"),
    voice_dir: Path | None = None,
    n_aug: int = 5,
    forms: tuple[str, ...] = WAKE_FORMS,
    adversarial: tuple[str, ...] = ADVERSARIAL_TEXTS,
    hard_confusables: tuple[str, ...] = HARD_CONFUSABLES,
    general: tuple[str, ...] = GENERAL_TEXTS,
    voices: tuple[str, ...] = TRAIN_VOICES,
) -> dict:
    """Synthesise and cut the training set; writes X.npy (N, 32, 97) and y.npy, returns a manifest."""
    from .synthesize import download_voice

    rng = np.random.default_rng(seed)
    voice_dir = voice_dir or out_dir.parent / "piper-voices"
    voice_paths = {name: download_voice(name, voice_dir) for name in voices}

    pos_clips: list[np.ndarray] = []
    for name in voices:
        for form in forms:
            for speed in SPEEDS:
                pos_clips.append(synth_clip(form, voice_paths[name], length_scale=speed))
        for form in BARE_FORMS:
            for speed in SPEEDS:
                pos_clips.append(synth_clip(form, voice_paths[name], length_scale=speed))
    for form in ESPEAK_FORMS:
        for evoice in ESPEAK_VOICES:
            for rate in ESPEAK_RATES:
                pos_clips.append(espeak_clip(form, voice=evoice, rate=rate))
    for form in BARE_FORMS:
        for evoice in ESPEAK_VOICES:
            pos_clips.append(espeak_clip(form, voice=evoice))

    neg_clips: list[np.ndarray] = []
    for name in voices:
        for text in adversarial:
            for speed in SPEEDS:
                neg_clips.append(synth_clip(text, voice_paths[name], length_scale=speed))
        for text in hard_confusables:
            for speed in SPEEDS:
                neg_clips.append(synth_clip(text, voice_paths[name], length_scale=speed))
        for text in general:
            neg_clips.append(synth_clip(text, voice_paths[name], length_scale=1.0))

    # eSpeak negatives (bench texts in the echo voice) were tried in v8/v9: they cut the
    # adversarial stream (88 -> 57/hr) but diluted the eSpeak positive anchor, dropping heldout
    # recall 0.89 -> 0.76 and raising bench fwhr 10.5 -> 19/hr. v7's no-eSpeak-negative dataset
    # is the best overall and is what ships.

    bench_paths = _bench_nonaddressed(bench_root) if bench_root.exists() else []
    bench_clips = [read_wav(p) for p in bench_paths]

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for clip in pos_clips:
        for k in range(n_aug):
            w = place(rng, augment(rng, clip) if k else clip, 1)
            xs.append(log_mel(w))
            ys.append(1)
    for clip in neg_clips:
        for k in range(n_aug):
            w = place(rng, augment(rng, clip) if k else clip, 0)
            xs.append(log_mel(w))
            ys.append(0)
    for clip in bench_clips:
        for k in range(6):
            w = place(rng, augment(rng, clip) if k else clip, 0)
            xs.append(log_mel(w))
            ys.append(0)
    # Stream-context negatives: windows cut from pairs of adversarial clips joined by a short
    # gap, the way they appear in a continuous stream (word, pause, next word). Half take a
    # confusable from the phonetic neighbourhood of "Voxa" as the first word.
    conf_clips = [
        synth_clip(text, voice_paths[name], length_scale=1.0)
        for name in voices
        for text in CONFUSABLE_STREAM_TEXTS
    ]
    for _ in range(4000):
        a = conf_clips[int(rng.integers(len(conf_clips)))]
        b = conf_clips[int(rng.integers(len(conf_clips)))] if rng.random() < 0.5 \
            else neg_clips[int(rng.integers(len(neg_clips)))]
        gap = np.zeros(int(rng.uniform(0.2, 0.6) * SR), dtype=np.float32)
        joined = np.concatenate([a, gap, b])
        off = int(rng.integers(0, max(len(joined) - WINDOW_SAMPLES, 1)))
        w = joined[off : off + WINDOW_SAMPLES]
        w = augment(rng, w) if rng.random() < 0.5 else w
        xs.append(log_mel(w))
        ys.append(0)
    for _ in range(2000):
        a, b = rng.choice(len(neg_clips), size=2, replace=False)
        gap = np.zeros(int(rng.uniform(0.2, 0.6) * SR), dtype=np.float32)
        joined = np.concatenate([neg_clips[int(a)], gap, neg_clips[int(b)]])
        off = int(rng.integers(0, max(len(joined) - WINDOW_SAMPLES, 1)))
        w = joined[off : off + WINDOW_SAMPLES]
        w = augment(rng, w) if rng.random() < 0.5 else w
        xs.append(log_mel(w))
        ys.append(0)
    # Bench stream-context negatives: consecutive non-addressed bench clips joined by the bench's
    # own gap, exactly the distribution the false-wake stream measures (Voxa's own echo wakes the
    # model when trained on isolated words only: 225 fwhr on the bench stream in v5).
    if bench_clips:
        for i in range(3000):
            a = bench_clips[i % len(bench_clips)]
            b = bench_clips[(i + 1) % len(bench_clips)]
            gap = np.zeros(int(rng.uniform(0.2, 0.6) * SR), dtype=np.float32)
            joined = np.concatenate([a, gap, b])
            off = int(rng.integers(0, max(len(joined) - WINDOW_SAMPLES, 1)))
            w = joined[off : off + WINDOW_SAMPLES]
            w = augment(rng, w) if rng.random() < 0.5 else w
            xs.append(log_mel(w))
            ys.append(0)

    X = np.stack(xs).astype(np.float32)  # (N, N_FRAMES, N_MELS)
    y = np.array(ys, dtype=np.int8)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X.transpose(0, 2, 1))  # (N, N_MELS, N_FRAMES) for torch
    np.save(out_dir / "y.npy", y)
    n_pos = int(y.sum())
    manifest = {
        "seed": seed,
        "n_windows": int(len(y)),
        "n_positives": n_pos,
        "n_negatives": int(len(y)) - n_pos,
        "n_pos_clips": len(pos_clips),
        "n_neg_clips": len(neg_clips),
        "n_bench_clips": len(bench_clips),
        "train_voices": list(voices),
        "holdout_voices": ["kathleen", "joe"],
        "feature_shape": [N_MELS, N_FRAMES],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest