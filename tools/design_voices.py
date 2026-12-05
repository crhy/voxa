#!/usr/bin/env python3
"""vx17: design a local voice for every Voxa character from Kokoro-82M voice blends.

Same house rules as vx16 (docs/notes/vx16-maggie.md, vx16b-maggie-screen.md):

* A voice is DESIGNED, never cloned: candidate voices are weighted blends of
  Kokoro-82M style embeddings (or Qwen3-TTS voice-design instructs), so no real
  person's audio is ever model input and no commercial TTS voice is used.
* Every candidate is the SAME 3 test sentences (tools/maggie_samples.py), screened
  by tools/voice_screen.py GENDER-AWARE: adult female F0 165-255 Hz, adult male
  85-155 Hz, plus WER / English / loudness / silence bars.
* Each WAV carries a provenance JSON beside it: the design description (prompt),
  seed, blend, model + revision and the screening report, so any candidate can be
  regenerated identically (Kokoro on ONNX is deterministic for a fixed blend).

Per character (CHARACTERS below, one entry per voxa/ui/avatars.py roster character
except Maggie, who stays as vx16 shipped): 2-3 candidates become
/media/rhy/data/voxa-voice/samples/<id>-<n>.wav for rhY to pick from; candidate 1 is
installed as voice-server/voices/<id>.wav + <id>.json (the voice the local voice
server serves as "local:<id>") until rhY chooses another.

Run with the runtime venv, CPU only (Strata holds the GPUs):
    /media/rhy/data/voxa-voice/venv-runtime/bin/python tools/design_voices.py \
        --character koda            # or --character all
Screening wants the screen venv's extras (faster-whisper, parselmouth, pyloudnorm);
pass --no-screen only for a dry render. Tests drive write_candidate with fake audio.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from dataclasses import dataclass
from pathlib import Path

try:  # package import (tests) or script import (sys.path[0] == tools/)
    from tools.maggie_samples import TEST_SENTENCES
except ImportError:  # pragma: no cover
    from maggie_samples import TEST_SENTENCES

MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
MODEL_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
LICENCES = "Kokoro-82M model+code: Apache-2.0 (hexgrad/Kokoro-82M); ONNX export: Apache-2.0 (onnx-community)"
QWEN_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
QWEN_LICENCES = "Qwen3-TTS model+weights: Apache-2.0 (model card); qwen-tts code: Apache-2.0"
DEFAULT_SAMPLES = "/media/rhy/data/voxa-voice/samples"
DEFAULT_VOICES = Path(__file__).resolve().parent.parent / "voice-server" / "voices"
SNAPSHOT = (f"/media/rhy/data/voxa-voice/cache/hf/hub/models--onnx-community--Kokoro-82M-v1.0-ONNX"
            f"/snapshots/{MODEL_REVISION}")
DEFAULT_MODEL = f"{SNAPSHOT}/onnx/model.onnx"
DEFAULT_EMBEDS = f"{SNAPSHOT}/voices"
GAP_S = 0.35
SETTINGS = {"speed": 1.0, "lang": "en-us", "sentence_pause": 0.25, "clause_pause": 0.1}


@dataclass(frozen=True)
class Candidate:
    """One designed voice: a Kokoro blend (engine "kokoro") or a Qwen3-TTS design."""

    tag: str
    engine: str  # "kokoro" | "qwen"
    blend: dict[str, float]  # Kokoro style embeddings and weights (sums to ~1)
    instruct: str = ""  # Qwen voice-design text (unused for kokoro blends)
    seed: int = 0


@dataclass(frozen=True)
class Character:
    id: str
    display: str
    gender: str  # "female" | "male"
    culture: str
    description: str
    candidates: tuple[Candidate, ...]
    chosen_by_rhy: bool = False  # rhY already picked this voice (grace, maggie): never overwrite


def _c(tag: str, blend: dict[str, float], seed: int) -> Candidate:
    return Candidate(tag=tag, engine="kokoro", blend=blend, seed=seed)


# One entry per character (voxa/ui/avatars.py roster; Maggie/Aoife stay as vx16 shipped).
# Descriptions match voice-server/voices/DESCRIPTIONS.md: every one names "adult", an
# age 21-26, the character's English accent, warm and friendly, and the word "sexy".
# Candidate 1 is the SHIPPED voice (voices/<id>.wav); the matrix in
# tools/voice_distances.py proves every shipped pair is as distinct as Maggie vs Grace.
CHARACTERS: dict[str, Character] = {
    "aiyana": Character(
        "aiyana", "Aiyana", "female", "Native America",
        "A warm, friendly, sexy adult Native American woman of 21-26, General American "
        "English accent, medium pitch, bright and welcoming, close microphone, quiet room.",
        (
            _c("nicole-bella-60-40", {"af_nicole": 0.6, "af_bella": 0.4}, 101),
            _c("nicole-bella-70-30", {"af_nicole": 0.7, "af_bella": 0.3}, 102),
            _c("nicole-bella-sarah", {"af_nicole": 0.5, "af_bella": 0.3, "af_sarah": 0.2}, 103),
        ),
    ),
    "amara": Character(
        "amara", "Amara", "female", "Nigeria",
        "A warm, friendly, sexy adult Nigerian woman of 21-26, English with a Nigerian "
        "English accent, medium pitch, warm and expressive, close microphone, quiet room.",
        (
            _c("sarah", {"af_sarah": 1.0}, 111),
            _c("sarah-nicole", {"af_sarah": 0.6, "af_nicole": 0.4}, 112),
            _c("sarah-sky", {"af_sarah": 0.6, "af_sky": 0.4}, 113),
        ),
    ),
    "arjun": Character(
        "arjun", "Arjun", "male", "India",
        "A warm, friendly, sexy adult Indian man of 21-26, English with a clear Indian "
        "English accent, medium pitch, quick and good-humoured, close microphone, quiet room.",
        (
            _c("psi-adam-50-50", {"hm_psi": 0.5, "am_adam": 0.5}, 121),
            _c("psi-adam-65-35", {"hm_psi": 0.65, "am_adam": 0.35}, 122),
            _c("omega-eric", {"hm_omega": 0.5, "am_eric": 0.5}, 123),
        ),
    ),
    "camille": Character(
        "camille", "Camille", "female", "France",
        "A warm, friendly, sexy adult French woman of 21-26, English with a Parisian French "
        "accent, medium-high pitch, quick and playful, close microphone, quiet room.",
        (
            _c("siwis", {"ff_siwis": 1.0}, 131),
            _c("siwis-alice", {"ff_siwis": 0.6, "bf_alice": 0.4}, 132),
            _c("siwis-dora", {"ff_siwis": 0.5, "ef_dora": 0.5}, 133),
        ),
    ),
    "charlotte": Character(
        "charlotte", "Charlotte", "female", "Britain",
        "A warm, friendly, sexy adult British woman of 21-26, English with Received "
        "Pronunciation, medium pitch, polite and quick, close microphone, quiet room.",
        (
            # Kokoro cannot make a distinct RP woman: its female pool is one tight
            # cluster (every two-voice blend stays within Maggie/Grace distance of
            # the shipped bf/af voices; tools/voice_distances.py). Charlotte is
            # therefore DESIGNED with Qwen3-TTS VoiceDesign instead (the documented
            # fallback), and the Kokoro blends below stay for listening only.
            Candidate(tag="qwen-rp-woman", engine="qwen", blend={},
                      instruct="A warm, friendly, sexy adult British woman of 21-26, English "
                               "with Received Pronunciation, medium pitch, polite and quick.",
                      seed=140),
            _c("alice-sky", {"bf_alice": 0.6, "af_sky": 0.4}, 142),
            _c("nova-sky-alpha", {"af_nova": 0.4, "af_sky": 0.3, "hf_alpha": 0.3}, 144),
        ),
    ),
    "chidi": Character(
        "chidi", "Chidi", "male", "Nigeria",
        "A warm, friendly, sexy adult Nigerian man of 21-26, English with a Nigerian "
        "English accent, medium-low pitch, confident and easy, close microphone, quiet room.",
        (
            _c("liam", {"am_liam": 1.0}, 151),
            _c("liam-michael", {"am_liam": 0.6, "am_michael": 0.4}, 152),
            _c("liam-echo", {"am_liam": 0.5, "am_echo": 0.5}, 153),
        ),
    ),
    # Grace ships as chosen by rhY 2026-12-04 ("kokoro 5 heart emma"); candidates 2-3
    # are only for listening. design_voices never overwrites voices/grace.* (rhY's pick).
    "grace": Character(
        "grace", "Grace", "female", "United States",
        "A warm, friendly, sexy adult American woman of 21-26, General American accent, "
        "medium pitch, calm and articulate, close microphone, quiet room.",
        (
            _c("heart-emma", {"af_heart": 0.7, "bf_emma": 0.3}, 161),
            _c("heart-sarah", {"af_heart": 0.6, "af_sarah": 0.4}, 162),
            _c("heart-emma-sky", {"af_heart": 0.5, "bf_emma": 0.3, "af_sky": 0.2}, 163),
        ),
        chosen_by_rhy=True,
    ),
    "greta": Character(
        "greta", "Greta", "female", "Germany",
        "A warm, friendly, sexy adult German woman of 21-26, English with a clear German "
        "accent, medium pitch, brisk and kind, close microphone, quiet room.",
        (
            _c("sara", {"if_sara": 1.0}, 171),
            _c("sara-siwis", {"if_sara": 0.6, "ff_siwis": 0.4}, 172),
            _c("sara-alpha", {"if_sara": 0.5, "hf_alpha": 0.5}, 173),
        ),
    ),
    "hiroshi": Character(
        "hiroshi", "Hiroshi", "male", "Japan",
        "A warm, friendly, sexy adult Japanese man of 21-26, English with a standard "
        "Tokyo Japanese accent, medium-low pitch, calm and precise, close microphone, quiet room.",
        (
            _c("kumo", {"jm_kumo": 1.0}, 181),
            _c("kumo-michael", {"jm_kumo": 0.6, "am_michael": 0.4}, 182),
            _c("kumo-eric", {"jm_kumo": 0.5, "am_eric": 0.5}, 183),
        ),
    ),
    "jack": Character(
        "jack", "Jack", "male", "United States",
        "A warm, friendly, sexy adult American man of 21-26, General American accent, "
        "medium-low pitch, relaxed and easy-going, close microphone, quiet room.",
        (
            _c("echo", {"am_echo": 1.0}, 191),
            _c("echo-liam", {"am_echo": 0.6, "am_liam": 0.4}, 192),
            _c("echo-eric", {"am_echo": 0.5, "am_eric": 0.5}, 193),
        ),
    ),
    "juan": Character(
        "juan", "Juan", "male", "Mexico",
        "A warm, friendly, sexy adult Mexican man of 21-26, English with a Mexican "
        "Spanish accent, medium-low pitch, easy laughter, close microphone, quiet room.",
        (
            _c("alex-es", {"em_alex": 1.0}, 201),
            _c("alex-eric", {"em_alex": 0.6, "am_eric": 0.4}, 202),
            _c("santa-es", {"em_santa": 0.7, "em_alex": 0.3}, 203),
        ),
    ),
    "klaus": Character(
        "klaus", "Klaus", "male", "Germany",
        "A warm, friendly, sexy adult German man of 21-26, English with a clear German "
        "accent, medium-low pitch, direct and steady, close microphone, quiet room.",
        (
            _c("eric-lewis", {"am_eric": 0.6, "bm_lewis": 0.4}, 212),
            _c("eric-daniel", {"am_eric": 0.4, "bm_daniel": 0.3, "am_echo": 0.3}, 213),
            _c("eric", {"am_eric": 1.0}, 211),
        ),
    ),
    "koda": Character(
        "koda", "Koda", "male", "Native America",
        "A warm, friendly, sexy adult Native American man of 21-26, General American "
        "accent, low pitch, patient and steady, close microphone, quiet room.",
        (
            _c("michael", {"am_michael": 1.0}, 221),
            _c("michael-onyx", {"am_michael": 0.6, "am_onyx": 0.4}, 222),
            _c("michael-puck", {"am_michael": 0.5, "am_liam": 0.3, "am_puck": 0.2}, 223),
        ),
    ),
    "layla": Character(
        "layla", "Layla", "female", "Arabia",
        "A warm, friendly, sexy adult Arabic-speaking woman of 21-26, English with a "
        "Levantine Arabic lilt, medium pitch, melodic and friendly, close microphone, quiet room.",
        (
            _c("alpha-nova-nezumi", {"hf_alpha": 0.4, "af_nova": 0.3, "jf_nezumi": 0.3}, 234),
            _c("dora-pt-alpha", {"pf_dora": 0.6, "hf_alpha": 0.4}, 232),
            _c("dora-pt", {"pf_dora": 1.0}, 231),
        ),
    ),
    "oliver": Character(
        "oliver", "Oliver", "male", "Britain",
        "A warm, friendly, sexy adult British man of 21-26, English with Received "
        "Pronunciation, medium-low pitch, dry wit, measured delivery, close microphone, quiet room.",
        (
            _c("daniel", {"bm_daniel": 1.0}, 241),
            _c("daniel-lewis", {"bm_daniel": 0.6, "bm_lewis": 0.4}, 242),
            _c("daniel-george-eric", {"bm_daniel": 0.4, "bm_george": 0.3, "am_eric": 0.3}, 243),
        ),
    ),
    "omar": Character(
        "omar", "Omar", "male", "Arabia",
        "A warm, friendly, sexy adult Arabic-speaking man of 21-26, English with a "
        "Levantine Arabic lilt, medium-low pitch, gracious and warm, close microphone, quiet room.",
        (
            _c("santa-pt", {"pm_santa": 1.0}, 251),
            _c("santa-alex-pt", {"pm_santa": 0.6, "pm_alex": 0.4}, 252),
            _c("santa-onyx", {"pm_santa": 0.5, "am_onyx": 0.5}, 253),
        ),
    ),
    "priya": Character(
        "priya", "Priya", "female", "India",
        "A warm, friendly, sexy adult Indian woman of 21-26, English with a clear Indian "
        "English accent, medium-high pitch, warm and articulate, close microphone, quiet room.",
        (
            _c("beta", {"hf_beta": 1.0}, 261),
            _c("beta-alpha", {"hf_beta": 0.6, "hf_alpha": 0.4}, 262),
            _c("beta-sarah", {"hf_beta": 0.6, "af_sarah": 0.3, "af_sky": 0.1}, 263),
        ),
    ),
    "sakura": Character(
        "sakura", "Sakura", "female", "Japan",
        "A warm, friendly, sexy adult Japanese woman of 21-26, English with a standard "
        "Tokyo Japanese accent, medium-high pitch, gentle and bright, close microphone, quiet room.",
        (
            _c("nezumi", {"jf_nezumi": 1.0}, 271),
            _c("nezumi-bella", {"jf_nezumi": 0.6, "af_bella": 0.4}, 272),
            _c("nezumi-gongitsune", {"jf_nezumi": 0.6, "jf_gongitsune": 0.4}, 273),
        ),
    ),
    "seamus": Character(
        "seamus", "Seamus", "male", "Ireland",
        "A warm, friendly, sexy adult Irish man of 21-26, English with an easy Dublin "
        "accent, low-medium pitch, dry and amiable, close microphone, quiet room.",
        (
            _c("lewis", {"bm_lewis": 1.0}, 281),
            _c("lewis-daniel", {"bm_lewis": 0.6, "bm_daniel": 0.4}, 282),
            _c("lewis-michael", {"bm_lewis": 0.5, "am_michael": 0.3, "am_puck": 0.2}, 283),
        ),
    ),
    "valentina": Character(
        "valentina", "Valentina", "female", "Mexico",
        "A warm, friendly, sexy adult Mexican woman of 21-26, English with a Mexican "
        "Spanish accent, medium pitch, bright and open, close microphone, quiet room.",
        (
            _c("dora-alpha", {"ef_dora": 0.7, "hf_alpha": 0.3}, 295),
            _c("dora-beta", {"ef_dora": 0.7, "hf_beta": 0.3}, 296),
            _c("dora-sky", {"ef_dora": 0.7, "af_sky": 0.3}, 297),
        ),
    ),
    "etienne": Character(
        "etienne", "Étienne", "male", "France",
        "A warm, friendly, sexy adult French man of 21-26, English with a Parisian French "
        "accent, medium-low pitch, soft and amused, close microphone, quiet room.",
        (
            _c("omega-fable", {"hm_omega": 0.7, "bm_fable": 0.3}, 305),
            _c("omega-puck", {"hm_omega": 0.6, "am_puck": 0.4}, 306),
            _c("omega-echo", {"hm_omega": 0.7, "am_echo": 0.3}, 307),
        ),
    ),
}


def used_embeddings() -> set[str]:
    """Every Kokoro embedding every candidate reads, for the merged voices npz."""
    return {name for ch in CHARACTERS.values() for cand in ch.candidates for name in cand.blend}


def load_embeddings(voices_dir: Path) -> dict:
    """One Kokoro style embedding per name: 510 rows x 256 float32 (ONNX .bin layout)."""
    import numpy as np

    return {path.stem: np.frombuffer(path.read_bytes(), dtype=np.float32).reshape(510, 1, 256)
            for path in Path(voices_dir).glob("*.bin")}


def blend_style(embeddings: dict, weights: dict[str, float]):
    """Weighted mean of style embeddings of ONE gender - a new voice nobody owns."""
    total = sum(weights.values())
    parts = [embeddings[name] * (weight / total) for name, weight in weights.items()]
    style = parts[0].copy()
    for part in parts[1:]:
        style += part
    return style


def trim_silence(audio, sr: int, dbfs: float = -50.0):
    """Drop leading/trailing silence (10 ms RMS frames below dbfs) from one sentence.

    Some Kokoro voices end a sentence with a long pause; concatenated with the gap
    that lands inside voice_screen's 0.7 s internal-silence bar. Only the edges move.
    """
    import numpy as np

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame = max(1, int(sr * 0.01))
    n = x.size // frame
    if n == 0:
        return x
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    loud = np.nonzero(db > dbfs)[0]
    if loud.size == 0:
        return x
    return x[loud[0] * frame: (loud[-1] + 1) * frame]


def compress_silence(audio, sr: int, dbfs: float = -50.0, max_run: float = 0.5, keep: float = 0.4):
    """Cut quiet stretches (RMS below dbfs) longer than max_run inside one sentence to
    keep seconds. af_nicole and friends take half-second breaths mid-sentence; clipped
    to GAP-scale pauses the voice still screens under the 0.7 s internal-silence bar.
    """
    import numpy as np

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame = max(1, int(sr * 0.01))
    n = x.size // frame
    if n == 0:
        return x
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    quiet = db < dbfs
    keep_frames = max(1, int(keep * sr / frame))
    max_frames = max(1, int(max_run * sr / frame))
    parts, i = [], 0
    while i < n:
        j = i
        is_quiet = bool(quiet[i])
        while j < n and bool(quiet[j]) == is_quiet:
            j += 1
        if is_quiet and j - i > max_frames:
            parts.append(x[i * frame: i * frame + keep_frames * frame])
        else:
            parts.append(x[i * frame: j * frame])
        i = j
    if x.size > n * frame and not quiet[-1]:
        parts.append(x[n * frame:])
    return np.concatenate(parts) if parts else x


def render_sentences(kokoro, style, sentences=TEST_SENTENCES, settings=SETTINGS):
    """The test sentences in one float32 stream at the model's rate (24 kHz mono)."""
    import numpy as np

    parts, sr = [], 24_000
    for sentence in sentences:
        audio, sr = kokoro.create(sentence, voice=style, speed=settings["speed"], lang=settings["lang"])
        parts.append(compress_silence(trim_silence(np.asarray(audio, dtype=np.float32), sr), sr))
        parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
    return np.concatenate(parts[:-1]), sr


def write_wav(path: Path, audio, sr: int) -> float:
    """24 kHz mono PCM16 with a steady peak; returns the seconds written."""
    import wave

    import numpy as np

    clip = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(clip))) or 1.0
    clip = clip * (0.9 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes((clip * 32767).astype(np.int16).tobytes())
    return len(clip) / sr


def write_candidate(samples_dir: Path, character: Character, index: int, cand: Candidate,
                    wav_path: Path, screen_report: dict | None) -> Path:
    """Provenance JSON beside the WAV: prompt (the design description), seed, blend and
    model, plus the screening report, so the candidate regenerates identically."""
    provenance = {
        "voice": character.id,
        "candidate": index,
        "method": f"{cand.engine}-blend" if cand.engine == "kokoro" else "qwen3-tts-voicedesign",
        "blend": dict(cand.blend),
        "instruct": cand.instruct or character.description,
        "prompt": character.description,
        "seed": cand.seed,
        "gender": character.gender,
        "model": MODEL_ID if cand.engine == "kokoro" else QWEN_MODEL_ID,
        "model_revision": MODEL_REVISION if cand.engine == "kokoro" else None,
        "licences": LICENCES if cand.engine == "kokoro" else QWEN_LICENCES,
        "settings": SETTINGS,
        "sentences": list(TEST_SENTENCES),
        "text": " ".join(TEST_SENTENCES),
        "sampling_rate": 24_000,
        "channels": 1,
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "designed_not_cloned": True,
        "note": ("Kokoro-82M weighted voice blend; a designed voice from embeddings only, "
                 "no real person's audio was ever model input."
                 if cand.engine == "kokoro" else
                 "Voice designed by text instruct with Qwen3-TTS VoiceDesign (Apache-2.0)."),
    }
    if screen_report is not None:
        provenance["screen"] = screen_report
    wav_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return wav_path


SCREEN_VENV = "/media/rhy/data/voxa-voice/venv-screen/bin/python"


def screen_report_for(wav_path: Path, gender: str) -> dict | None:
    """Run tools/voice_screen.py over one candidate; None when neither venv is here.

    Screening is the screen venv's job (it has faster-whisper, parselmouth and
    pyloudnorm); design_voices runs on the runtime venv, so it asks for the report
    over voice_screen.py's own CLI.
    """
    import subprocess

    script = Path(__file__).resolve().parent / "voice_screen.py"
    report_path = wav_path.with_suffix(".screen.json")
    if Path(SCREEN_VENV).is_file():
        done = subprocess.run(  # noqa: S603 - fixed paths, our own script
            [SCREEN_VENV, str(script), str(wav_path), "--text", " ".join(TEST_SENTENCES),
             "--gender", gender, "--json", str(report_path)],
            capture_output=True, text=True, check=False,
        )
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            report_path.unlink(missing_ok=True)
            return report
        print(f"voice_screen failed: {done.stderr.strip()[:200]}", file=sys.stderr)
        return None
    try:  # the screening venv is already running this: call it in-process
        try:
            from tools import voice_screen
        except ImportError:  # pragma: no cover
            import voice_screen
    except ImportError:  # pragma: no cover - neither venv: render only
        return None
    return voice_screen.screen(wav_path, " ".join(TEST_SENTENCES), gender=gender)


def voice_json(character: Character, cand: Candidate, wav_path: Path, screen_report: dict | None) -> dict:
    """The provenance JSON the voice server reads for "local:<id>" (format from vx16b)."""
    import wave

    with wave.open(str(wav_path)) as handle:
        seconds = handle.getnframes() / handle.getframerate()
    doc = {
        "voice": character.id,
        "engine": "kokoro",
        "blend": dict(cand.blend),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "licences": LICENCES,
        "description": character.description,
        "lang": SETTINGS["lang"],
        "speed": SETTINGS["speed"],
        "sampling_rate": 24_000,
        "channels": 1,
        "seconds": round(seconds, 3),
        "sample_text": " ".join(TEST_SENTENCES),
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "designed_not_cloned": True,
        "note": (f"Kokoro-82M voice blend ({', '.join(f'{k} {v}' for k, v in cand.blend.items())}) "
                 f"designed by tools/design_voices.py for the {character.display} character; "
                 f"{wav_path.name} is a sample render, not a model input."),
    }
    if screen_report is not None:
        doc["screen"] = screen_report
    return doc


def generate_character(character: Character, samples_dir: Path, kokoro=None, embeds: dict | None = None,
                       screen_fn=screen_report_for, only: list[int] | None = None) -> list[Path]:
    """Render + screen + save every candidate of one character; returns the WAVs made."""
    made: list[Path] = []
    for index, cand in enumerate(character.candidates, start=1):
        if only and index not in only:
            continue
        if cand.engine == "kokoro":
            if kokoro is None:  # lazy: a --only qwen render needs no kokoro at all
                from kokoro_onnx import Kokoro

                merge = Path(samples_dir) / "merged_vx17.npz"
                import numpy as np

                embeddings = embeds or load_embeddings(Path(DEFAULT_EMBEDS))
                np.savez(merge, **{name: embeddings[name] for name in used_embeddings()})
                kokoro = Kokoro(DEFAULT_MODEL, str(merge))
                embeds = embeddings
            audio, sr = render_sentences(kokoro, blend_style(embeds, cand.blend))
        else:  # qwen voice design: the design model is the runtime (CPU only)
            audio, sr = render_qwen(cand)
        wav_path = Path(samples_dir) / f"{character.id}-{index}.wav"
        seconds = write_wav(wav_path, audio, sr)
        report = screen_fn(wav_path, character.gender) if screen_fn else None
        write_candidate(Path(samples_dir), character, index, cand, wav_path, report)
        status = report.get("pass") if report else "not screened"
        print(f"{character.id}-{index} ({cand.tag}): {seconds:.1f} s  screen={status}", flush=True)
        made.append(wav_path)
    return made


def render_qwen(cand: Candidate):
    """Qwen3-TTS VoiceDesign on CPU: allowed where Kokoro cannot make a distinct voice.

    The same 3 test sentences, one generation each with the design instruct, so the
    screening (WER/F0/loudness/silence) runs unchanged over the stream.
    """
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel  # noqa: PLC0415 - only on the qwen path

    model = Qwen3TTSModel.from_pretrained(QWEN_MODEL_ID)
    parts, sr = [], 24_000
    for sentence in TEST_SENTENCES:
        torch.manual_seed(cand.seed)
        (wav,), sr = model.generate_voice_design(text=sentence, instruct=cand.instruct,
                                                 language="English", do_sample=True)
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        parts.append(compress_silence(trim_silence(audio, sr), sr))
        parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
    return np.concatenate(parts[:-1]), int(sr)


def install_voice(character: Character, samples_dir: Path, voices_dir: Path) -> Path | None:
    """Candidate 1 becomes voice-server/voices/<id>.wav + <id>.json, unless rhY already
    chose this voice (grace, maggie: never overwritten)."""
    cand = character.candidates[0]
    wav = Path(samples_dir) / f"{character.id}-1.wav"
    if not wav.is_file():
        return None
    if getattr(character, "chosen_by_rhy", False) and (voices_dir / f"{character.id}.json").is_file():
        return None
    report = json.loads(wav.with_suffix(".json").read_text()).get("screen")
    voices_dir.mkdir(parents=True, exist_ok=True)
    target = voices_dir / f"{character.id}.wav"
    target.write_bytes(wav.read_bytes())
    (voices_dir / f"{character.id}.json").write_text(
        json.dumps(voice_json(character, cand, target, report), indent=2) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--character", default="all",
                        help=f"one id from {', '.join(CHARACTERS)} (or 'all')")
    parser.add_argument("--samples", default=DEFAULT_SAMPLES)
    parser.add_argument("--voices", default=str(DEFAULT_VOICES))
    parser.add_argument("--only", type=int, nargs="*", default=None, help="candidate numbers")
    parser.add_argument("--no-screen", action="store_true", help="skip voice_screen (dry render)")
    parser.add_argument("--no-install", action="store_true", help="samples only, no voices/<id>.wav")
    parser.add_argument("--merge-voices", default=None,
                        help="also merge every embedding into this runtime voices.bin npz")
    args = parser.parse_args(argv)

    ids = list(CHARACTERS) if args.character == "all" else [args.character]
    unknown = [cid for cid in ids if cid not in CHARACTERS]
    if unknown:
        parser.error(f"unknown character(s): {', '.join(unknown)}")
    samples_dir = Path(args.samples)
    embeds = None
    kokoro = None
    picked = {cid: [cand for i, cand in enumerate(CHARACTERS[cid].candidates, 1)
                    if not args.only or i in args.only]
              for cid in ids}
    if any(cand.engine == "kokoro" for cid in ids for cand in picked[cid]):
        import numpy as np
        from kokoro_onnx import Kokoro

        embeds = load_embeddings(Path(DEFAULT_EMBEDS))
        need = {name for cid in ids for cand in CHARACTERS[cid].candidates for name in cand.blend}
        missing = need - embeds.keys()
        if missing:
            print(f"missing embeddings: {', '.join(sorted(missing))} (download them first)", file=sys.stderr)
            return 2
        merge = samples_dir / "merged_vx17.npz"
        np.savez(merge, **{name: embeds[name] for name in sorted(need)})
        kokoro = Kokoro(DEFAULT_MODEL, str(merge))
    for cid in ids:
        generate_character(CHARACTERS[cid], samples_dir, kokoro=kokoro, embeds=embeds,
                           screen_fn=None if args.no_screen else screen_report_for,
                           only=args.only)
        if not args.no_install:
            install_voice(CHARACTERS[cid], samples_dir, Path(args.voices))
    if args.merge_voices:
        import numpy as np

        merged = dict(np.load(args.merge_voices)) if Path(args.merge_voices).is_file() else {}
        embeds = embeds or load_embeddings(Path(DEFAULT_EMBEDS))
        for name in used_embeddings():
            merged[name] = embeds[name]
        Path(args.merge_voices).parent.mkdir(parents=True, exist_ok=True)
        np.savez(Path(args.merge_voices), **merged)
        print(f"merged {len(merged)} embeddings into {args.merge_voices}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
