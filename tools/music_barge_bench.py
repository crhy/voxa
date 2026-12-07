#!/usr/bin/env python3
"""Can Voxa hear a command over loud music? - measured, with a regression set (task vx31, crhy/voxa#72).

#72: anything the computer plays (music, video, her own voice) must be removed from what
Voxa hears; "stop music" failed over loud music. This bench builds the failure on purpose and
counts what survives.

It runs the SAME deterministic offline pipeline the B2 bench uses (:class:`voxa.bench.runner
.ClipRunner`) - real echo canceller, real Silero VAD, real Whisper - over a clip built here:

  * a synthetic multi-instrument music bed (no copyrighted audio), played at -20 / -10 / -3 dBFS;
  * ten fixed short commands ("stop music", "pause", ...) generated offline with espeak-ng;
  * a microphone path that is the music attenuated + room-delayed (the echo) PLUS the scheduled
    commands, and a reference path that is the clean music bed.

Cancellation is run OFF and ON; the tool reports how many of the ten commands the pipeline
delivered as a request under each. The BEFORE column is cancellation OFF, the AFTER column is
cancellation ON with the monitor-reference fix from this task.

No sound device is touched: the clip is built in memory and fed to the runner frame by frame on
the runner's simulated clock, so the numbers are reproducible and the regression test can drive
the very same path with a fake ASR (tests/test_vx31_music_barge.py).

    /Voxa/.venv/bin/python3 tools/music_barge_bench.py [--model base] [--out REPORT.json]
        [--levels -20,-10,-3] [--keep-wavs DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.bench.render import SR, write_wav  # noqa: E402
from voxa.bench.runner import CHUNK_SAMPLES, ClipRunner, PinnedASR  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "tests" / "data" / "vx31"

# The ten fixed commands. Short, unambiguous, the kind a person actually says over music.
COMMANDS = [
    "stop music",
    "pause",
    "resume",
    "next track",
    "previous track",
    "volume up",
    "volume down",
    "mute",
    "unmute",
    "what time is it",
]

MUSIC_SECONDS = 12.0
# A fixed silence between two commands, so the speech-pause rules see separate turns: it has to
# be LONGER than the product's own segment-close silence (Settings.silence_ms = 700 ms), or the
# segmenter merges neighbours into one utterance and Whisper garbles the short commands. The clip
# is as long as the ten espeak-rendered commands need (they vary: 0.7-1.3 s at -s 165).
COMMAND_GAP_SECONDS = 0.9
ROOM_DELAY_MS = 18.0  # the "room" travel time between the speakers and the microphone
# The person's voice sits this far ABOVE the music at the microphone: saying "stop music" at the
# music's own level leaves it 12 dB under an espeak command's natural level and nothing survives.
VOICE_OVER_MUSIC_DB = 6.0
# The B2 renderer's uniform-gain guard (voxa/bench/render.py MIX_PEAK): espeak's crest factor is
# ~9, so the loudest command would wrap int16 on its own. One gain on the whole mix keeps the
# voice-over-music ratio EXACT while staying inside int16; the reference keeps the nominal level.
MIX_PEAK = 0.98


def _clip_seconds(commands: list[np.ndarray]) -> float:
    """How long the clip must be: the lead-in, the commands with their gaps, and a tail."""
    speech = sum(len(command) for command in commands) / SR
    return 0.5 + speech + (len(commands) - 1) * COMMAND_GAP_SECONDS + 1.5


def _music_bed(seconds: float, seed: int = 7) -> np.ndarray:
    """A synthetic multi-instrument bed: bass + lead + hi-hat-ish noise, deterministic per seed.

    Nothing here is copyrighted - it is additive synthesis, the same idea as a chiptune. The point
    is a broadband, always-on signal that actually exercises the echo path, not a pretty tune.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    bed = np.zeros_like(t)
    # Bass: a moving low root so the spectrum is never static.
    root = 55.0 * (1.0 + 0.5 * np.sin(2.0 * np.pi * 0.1 * t))
    bed += 0.5 * np.sign(np.sin(2.0 * np.pi * np.cumsum(root) / SR))
    # Lead: a few detuned squares wandering a pentatonic-ish set of frequencies.
    for f in (220.0, 277.0, 330.0, 415.0):
        vib = f * (1.0 + 0.01 * np.sin(2.0 * np.pi * (0.2 + rng.random() * 0.3) * t))
        bed += 0.25 * np.sign(np.sin(2.0 * np.pi * np.cumsum(vib) / SR))
    # Percussion: broadband noise bursts, the hi-hat/shaker that makes echo cancellation hard.
    for _ in range(int(seconds * 8)):
        start = rng.integers(0, len(t) - 400)
        env = np.exp(-np.linspace(0, 6, 400))
        bed[start:start + 400] += 0.4 * env * rng.standard_normal(400)
    bed /= max(float(np.max(np.abs(bed))), 1e-9)
    return bed.astype(np.float32)


def _espeak(text: str, path: Path) -> None:
    """Render one command to a WAV file with espeak-ng (offline, no network).

    ``-w`` makes espeak-ng write a proper RIFF WAV (16-bit mono, 22050 Hz); ``_read_wav16k``
    resamples it to the bench's 16 kHz. The raw ``--stdout`` form is avoided: it writes a bare
    headerless stream whose rate has to be guessed.
    """
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", "165", "-w", str(path), text],
        check=True, stderr=subprocess.DEVNULL,
    )


def _read_wav16k(path: Path) -> np.ndarray:
    """Read any WAV as float32 mono at 16 kHz, resampling with a simple linear interpolation."""
    import wave

    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit WAVs are supported")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SR:
        keep = int(round(len(samples) * SR / rate))
        idx = np.linspace(0.0, len(samples) - 1.0, keep)
        samples = np.interp(idx, np.arange(len(samples)), samples)
    return samples


def _gain_db(samples: np.ndarray, target_db: float) -> np.ndarray:
    """Scale ``samples`` so its RMS sits at ``target_db`` dBFS."""
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms < 1e-9:
        return samples.astype(np.float32)
    current_db = 20.0 * np.log10(rms)
    return (samples * (10.0 ** ((target_db - current_db) / 20.0))).astype(np.float32)


def _delay(samples: np.ndarray, delay_ms: float) -> np.ndarray:
    """Push ``samples`` ``delay_ms`` later, zero-padding the front (a room's travel time)."""
    shift = int(round(delay_ms / 1000.0 * SR))
    if shift <= 0:
        return samples.astype(np.float32)
    return np.concatenate([np.zeros(shift, dtype=np.float32), samples])[: len(samples)]


def build_clip(level_db: float, commands: list[np.ndarray], music: np.ndarray) -> dict:
    """The clip the bench runs: microphone = echoed music + scheduled commands, reference = music.

    Returns ``{"mic", "ref", "truth"}``. ``truth`` carries the scheduled command texts so the
    scorer can tell a delivered request from a hallucination, and the playback bookkeeping the
    runner expects (there is no TTS reply here, only the music bed). The bed is generated long
    enough for every command (:func:`_clip_seconds`), so nothing is ever truncated.
    """
    # The bed is levelled BEFORE the pad: a zero tail must not make the active music louder than
    # the nominal level once the whole (mostly silent) array is levelled as one. The room loss is
    # then a fixed gain, so the mic hears the bed at level_db - 3 dB everywhere it actually plays.
    music = _gain_db(music, level_db)
    # The bed is as long as the ten commands need (run_bench generates it that way; the pad keeps
    # build_clip honest if a caller hands it a shorter bed).
    needed = int(_clip_seconds(commands) * SR)
    if len(music) < needed:
        music = np.pad(music, (0, needed - len(music)))
    # Frame-aligned: the runner consumes the clip in 20 ms chunks, and a ragged tail would leave
    # one partial frame for the echo stages (the guard in erle_removed_db keeps that honest, but
    # the bench measures a clip with no partial frames, exactly like the B2 renderer's clips).
    total = (len(music) // CHUNK_SAMPLES) * CHUNK_SAMPLES
    music = music[:total]
    # The reference is the clean music bed at the level the "speakers" play it.
    ref = music
    # The microphone hears that same bed attenuated and smeared by the room, then the commands.
    mic = _delay(ref, ROOM_DELAY_MS) * (10.0 ** (-3.0 / 20.0))  # a touch of room loss
    mic = mic + 0.15 * _gain_db(rng_noise(total), level_db)  # a little noise floor
    scheduled: list[dict] = []
    cursor = int(0.5 * SR)  # commands start half a second in, once the bed is established
    for index, command in enumerate(commands):
        start = cursor
        # The voice is levelled ABOVE the music, the way a person actually speaks over it.
        mic[start:start + len(command)] += _gain_db(command, level_db + VOICE_OVER_MUSIC_DB)
        scheduled.append({"index": index, "text": COMMANDS[index], "start_s": start / SR})
        cursor = start + len(command) + int(COMMAND_GAP_SECONDS * SR)
    peak = float(np.max(np.abs(mic)))
    if peak > MIX_PEAK:
        mic = mic * (MIX_PEAK / peak)  # one uniform gain: the ratios stay exact (render.py MIX_PEAK)
    truth = {
        "id": f"vx31-music-{int(abs(level_db))}db",
        "scenario": "music",
        "expect": "keep",
        "seconds": round(total / SR, 3),
        "sr": SR,
        "playback": None,
        "levels": {"music_db": level_db},
        # The reference is continuous music, not Voxa's reply: the runner must NOT mute the
        # microphone for it (the live app mutes only for her own playback - issue #72).
        "reference_is_media": True,
        "scheduled": scheduled,
    }
    return {"mic": mic.astype(np.float32), "ref": ref, "truth": truth}


def rng_noise(total: int, seed: int = 11) -> np.ndarray:
    """A deterministic noise floor so the clip is reproducible across runs."""
    return np.random.default_rng(seed).standard_normal(total).astype(np.float32) * 0.02


def generate_command_wavs(directory: Path) -> list[np.ndarray]:
    """Render the ten fixed commands to WAVs and return them as float arrays.

    The WAVs are kept under ``tests/data/vx31`` as the regression set the task asks for; this
    function is idempotent - it reuses a WAV that is already there so repeated runs do not
    re-synthesise (and so the regression test can ship the WAVs and stay offline). The voice is
    Kokoro/Maggie from the installed Voxa voice-server bundle - the task's "Kokoro/edge TTS WAVs
    you generate" - which Whisper hears far more cleanly than the espeak-ng fallback used on a
    bare checkout where the bundle is not installed.
    """
    directory.mkdir(parents=True, exist_ok=True)
    slugs = [(text.replace(" ", "_"), text) for text in COMMANDS]
    missing = [(slug, text) for slug, text in slugs if not (directory / f"cmd_{slug}.wav").exists()]
    if missing:
        _render_commands_kokoro(directory, missing)
        for slug, text in missing:  # espeak-ng fills whatever the bundle could not render
            if (directory / f"cmd_{slug}.wav").exists():
                continue
            raw = directory / f".{slug}.espeak.wav"
            _espeak(text, raw)
            write_wav(directory / f"cmd_{slug}.wav", _read_wav16k(raw))  # re-encode at 16 kHz
            raw.unlink(missing_ok=True)
    return [_read_wav16k(directory / f"cmd_{slug}.wav") for slug, _ in slugs]


def _render_commands_kokoro(directory: Path, missing: list[tuple[str, str]]) -> bool:
    """Render the missing commands with the installed Kokoro/Maggie voice. True if all rendered.

    The voice-server bundle carries its own runtime (kokoro_onnx), so this subprocesses its venv -
    the repo's own venv has no Kokoro. Returns False when the bundle, its model or the runtime is
    not installed here, and the caller falls back to espeak-ng. One subprocess renders the whole
    batch, so the ONNX session is loaded once.
    """
    root = Path.home() / ".local" / "share" / "voxa" / "voice-server"
    py = root / "venv-runtime" / "bin" / "python3"
    if not (py.is_file() and (root / "voice_server.py").is_file()
            and (root / "voices" / "maggie.json").is_file()):
        return False
    script = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "root=Path(sys.argv[1]); sys.path.insert(0,str(root))\n"
        "import voice_server as vs\n"
        "meta=json.loads((root/'voices'/'maggie.json').read_text())\n"
        "eng=vs.KokoroEngine(root/'voices','maggie',meta,device='cpu')\n"
        "out=Path(sys.argv[2])\n"
        "for slug,text in json.loads(sys.argv[3]):\n"
        "    (out/(slug+'.wav')).write_bytes(eng.synthesize(text,'maggie'))\n"
    )
    tmp = directory / ".kokoro_tmp"
    tmp.mkdir(exist_ok=True)
    try:
        subprocess.run([str(py), "-c", script, str(root), str(tmp), json.dumps(missing)],
                       check=True, capture_output=True, timeout=600)
    except (subprocess.SubprocessError, OSError):
        return False
    ok = True
    for slug, _ in missing:
        raw = tmp / f"{slug}.wav"
        if raw.is_file():
            write_wav(directory / f"cmd_{slug}.wav", _read_wav16k(raw))  # re-encode at 16 kHz
        else:
            ok = False
    shutil.rmtree(tmp, ignore_errors=True)
    return ok


def run_clip(mic: np.ndarray, ref: np.ndarray, truth: dict, *, asr, echo_mode: str) -> dict:
    """One clip through the real pipeline with ``echo_mode`` ("off" or "voxa"); the summary.

    The runner re-encodes the microphone to int16 itself (a float round-trip would shift samples
    by a unit - runner.read_wav_int16), so the mic is quantised here exactly as a WAV would be,
    and the reference is handed over as the float -1..1 stream the live reference ring holds.
    """
    runner = ClipRunner(asr=asr, echo_mode=echo_mode, wake_word="voxa")
    mic_i16 = np.clip(np.rint(mic.astype(np.float64) * 32767.0), -32768, 32767).astype("<i2")
    return runner.run(mic_i16, ref.astype(np.float32), truth)


def score(summary: dict, truth: dict) -> dict:
    """How many scheduled commands the pipeline delivered, by matching delivered text to them."""
    delivered = [str(item).strip().lower() for item in summary.get("requests", [])]
    heard_joined = " ".join(delivered)
    correct = 0
    matched: list[dict] = []
    for entry in truth.get("scheduled", []):
        text = entry["text"].lower()
        hit = text in heard_joined
        correct += int(hit)
        matched.append({"text": entry["text"], "heard": hit})
    return {
        "scheduled": len(truth.get("scheduled", [])),
        "correct": correct,
        "delivered": delivered,
        "matched": matched,
    }


def run_bench(*, model: str = "base", levels: list[float] | None = None,
              keep_wavs: Path | None = None) -> dict:
    """The whole bench: build the clip at each level, run it with cancellation off and on, score."""
    levels = levels if levels is not None else [-20.0, -10.0, -3.0]
    wav_dir = keep_wavs or DATA_DIR
    commands = generate_command_wavs(wav_dir)
    music = _music_bed(max(MUSIC_SECONDS, _clip_seconds(commands)))
    asr = PinnedASR(model_name=model, device="cpu", compute_type="int8")
    report: dict = {"model": model, "levels": [], "commands": COMMANDS}
    for level_db in levels:
        clip = build_clip(level_db, commands, music)
        off = run_clip(clip["mic"], clip["ref"], clip["truth"], asr=asr, echo_mode="off")
        on = run_clip(clip["mic"], clip["ref"], clip["truth"], asr=asr, echo_mode="voxa")
        report["levels"].append({
            "level_db": level_db,
            "before": score(off, clip["truth"]),
            "after": score(on, clip["truth"]),
            "before_erle_median_db": off.get("erle_median_db"),
            "after_erle_median_db": on.get("erle_median_db"),
            "after_delay_estimated_samples": on.get("delay_estimated_samples"),
        })
    return report


def _format(report: dict) -> str:
    lines = [f"model={report['model']}"]
    for row in report["levels"]:
        before, after = row["before"], row["after"]
        lines.append(
            f"music {row['level_db']:+.0f} dBFS: "
            f"BEFORE(cancel off) {before['correct']}/{before['scheduled']}  "
            f"AFTER(cancel on) {after['correct']}/{after['scheduled']}  "
            f"ERLE off={row['before_erle_median_db']} on={row['after_erle_median_db']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="base", help="faster-whisper model (cached: base)")
    parser.add_argument("--levels", default="-20,-10,-3", help="comma-separated music dBFS levels")
    parser.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    parser.add_argument("--keep-wavs", type=Path, default=DATA_DIR,
                      help="where the command WAVs live / are written (default tests/data/vx31)")
    args = parser.parse_args(argv)
    levels = [float(item) for item in args.levels.split(",") if item.strip()]
    started = time.perf_counter()
    report = run_bench(model=args.model, levels=levels, keep_wavs=args.keep_wavs)
    report["wall_seconds"] = round(time.perf_counter() - started, 2)
    print(_format(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())