"""The one-button end-user setup check (task vrep2r): ``voxatest check`` with no report.

Everything acoustic in here is plain math over recorded samples, so the whole
check is testable without a microphone: :func:`run_setup_check` takes a hardware
object with the six measurement calls it needs, and :class:`FixtureHardware`
plays those calls back from a fixture directory. The live hardware
(:class:`LiveHardware`) wires the same calls to Voxa's own capture, speech and
action-log machinery.

The report it produces reuses vrep1's machinery byte for byte: the same
anonymiser, the same preview/zip/write path, the same Send button - only the
description and the measured content differ.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The phrase the user is asked to say twice for the wake-word step.
WAKE_PHRASE = "Voxa, what time is it?"

#: A test voice counts as audible when it is at least this far over the room floor.
MIN_AUDIBLE_GAP_DB = 6.0

#: Samples at or above this level (dBFS) count as clipping.
CLIP_THRESHOLD_DBFS = -0.5

#: The fraction of clipped samples above which the microphone step fails.
CLIP_RATIO_LIMIT = 0.002

#: A microphone peak this close to the room floor means the gain is too low.
MIC_MIN_GAP_DB = 8.0

#: Echo cancellation this strong (dB) counts as working in the current mode.
ECHO_GOOD_ERLE_DB = 10.0

#: How many of the wide case file the speed step speaks, spread across it.
SPEED_CASE_COUNT = 10

#: Per-step speed ceilings; over them the check names the slow half.
SPEED_STT_SLOW_MS = 3000.0
SPEED_REPLY_SLOW_MS = 8000.0

#: The floor the level math reports for pure digital silence, so reports stay JSON-safe.
SILENCE_DBFS = -120.0

GOOD = "good"
NEEDS_ATTENTION = "needs_attention"
SKIPPED = "skipped"
ERROR = "error"
CANCELLED = "cancelled"

STEP_MIC = "microphone"
STEP_SPEAKERS = "speakers"
STEP_ECHO = "echo cancellation"
STEP_WAKE = "wake word"
STEP_SPEED = "speed"
STEP_SYSTEM = "system summary"

STEP_ORDER = (STEP_MIC, STEP_SPEAKERS, STEP_ECHO, STEP_WAKE, STEP_SPEED, STEP_SYSTEM)


# --------------------------------------------------------------------------- level math


def _normalised(samples: Any) -> list[float]:
    """Samples as floats in [-1, 1], whatever the caller brought: a list, a numpy
    array, 16-bit integers or floats. Raw 16-bit ranges are scaled down."""
    if samples is None:
        return []
    if hasattr(samples, "tolist"):
        samples = samples.tolist()
    values = [float(s) for s in samples]
    if not values:
        return []
    if max(abs(v) for v in values) > 1.0:
        values = [v / 32768.0 for v in values]
    return [max(-1.0, min(1.0, v)) for v in values]


def peak_dbfs(samples: Any) -> float | None:
    """The loudest sample in dBFS, or None when nothing was recorded at all."""
    values = _normalised(samples)
    if not values:
        return None
    loudest = max(abs(v) for v in values)
    if loudest <= 0.0:
        return None
    return max(SILENCE_DBFS, 20.0 * math.log10(loudest))


def rms_dbfs(samples: Any) -> float | None:
    """The RMS level in dBFS; pure digital silence reads as :data:`SILENCE_DBFS`,
    an empty recording as None."""
    values = _normalised(samples)
    if not values:
        return None
    mean_sq = sum(v * v for v in values) / len(values)
    if mean_sq <= 0.0:
        return SILENCE_DBFS
    return max(SILENCE_DBFS, 10.0 * math.log10(mean_sq))


def clipping_ratio(samples: Any, threshold_dbfs: float = CLIP_THRESHOLD_DBFS) -> float:
    """The fraction of samples at or above the clipping threshold."""
    values = _normalised(samples)
    if not values:
        return 0.0
    ceiling = 10.0 ** (threshold_dbfs / 20.0)
    return sum(1 for v in values if abs(v) >= ceiling) / len(values)


def audibility_gap_db(voice_dbfs: float | None, floor_dbfs: float | None) -> float | None:
    """How far the test voice sits over the room floor, in dB."""
    if voice_dbfs is None or floor_dbfs is None:
        return None
    return voice_dbfs - floor_dbfs


def is_audible(gap_db: float | None, min_gap_db: float = MIN_AUDIBLE_GAP_DB) -> bool:
    return gap_db is not None and gap_db >= min_gap_db


# --------------------------------------------------------------------------- verdicts


def mic_verdict(
    peak: float | None, floor: float | None, clip: float
) -> tuple[str, str, str]:
    """The microphone step's verdict from its three measurements."""
    if peak is None:
        return NEEDS_ATTENTION, "The microphone heard nothing.", (
            "Check that a microphone is selected in the system sound settings and its input gain is up."
        )
    if clip > CLIP_RATIO_LIMIT or peak >= CLIP_THRESHOLD_DBFS:
        return NEEDS_ATTENTION, "The microphone is clipping (your voice is distorting).", (
            "Turn the microphone gain down, or move a little further from the microphone."
        )
    gap = audibility_gap_db(peak, floor)
    if gap is not None and gap < MIC_MIN_GAP_DB:
        return NEEDS_ATTENTION, "The microphone is very quiet compared to the room noise.", (
            "Turn the microphone gain up, or speak a little louder."
        )
    return GOOD, "The microphone hears you clearly.", ""


def speaker_verdict(
    voice_dbfs: float | None, floor_dbfs: float | None, volume: int | None, muted: bool | None
) -> tuple[str, str, str]:
    """The speakers step's verdict: audible over the floor, never below the current volume."""
    if muted:
        return NEEDS_ATTENTION, "The speakers are muted.", (
            "Unmute the speakers, then run the check again. VoxaTest never changes the volume by itself."
        )
    gap = audibility_gap_db(voice_dbfs, floor_dbfs)
    if not is_audible(gap):
        return NEEDS_ATTENTION, "The test voice was not clearly audible over the room noise.", (
            "Raise the output volume (VoxaTest will ask before it touches anything), then run the check again."
        )
    level = f" (volume {volume}%)" if volume is not None else ""
    return GOOD, f"The test voice was clearly audible over the room noise{level}.", ""


def echo_verdict(erle: float | None, mode: str | None) -> tuple[str, str, str]:
    """The echo step's verdict from the canceller's ERLE in the current mode."""
    if erle is None:
        return SKIPPED, "Echo cancellation could not be measured on this setup.", (
            "Voxa needs a loopback reference for echo cancellation; check the sound settings."
        )
    mode_name = mode or "the current"
    if erle >= ECHO_GOOD_ERLE_DB:
        return GOOD, f"Echo cancellation is working ({erle:.1f} dB quieter echo in {mode_name} mode).", ""
    return NEEDS_ATTENTION, (
        f"Echo cancellation is weak ({erle:.1f} dB in {mode_name} mode); Voxa may hear her own voice."
    ), "Try a different echo cancellation mode (DTLN or AEC3) in Voxa's preferences, then run the check again."


def wake_verdict(heard: int, attempts: int) -> tuple[str, str, str]:
    """The wake-word step's verdict from how many of the attempts Voxa heard."""
    if heard >= attempts and attempts > 0:
        return GOOD, f"Voxa heard the wake phrase all {attempts} times.", ""
    if heard > 0:
        return NEEDS_ATTENTION, f"Voxa heard the wake phrase {heard} of {attempts} times.", (
            "Speak the wake phrase a little louder and closer to the microphone."
        )
    return NEEDS_ATTENTION, "Voxa did not hear the wake phrase.", (
        f"Say “{WAKE_PHRASE}” clearly, and check the microphone step above."
    )


def speed_verdict(rows: list[dict]) -> tuple[str, str, str]:
    """The speed step's verdict: per-case pass/fail plus which half is slow, if any."""
    if not rows:
        return SKIPPED, "No speed cases were measured.", "Start Voxa and run the check again."
    failed = [row for row in rows if not row.get("passed")]
    stt_slow = [row for row in rows if float(row.get("stt_ms") or 0) > SPEED_STT_SLOW_MS]
    reply_slow = [row for row in rows if float(row.get("reply_start_ms") or 0) > SPEED_REPLY_SLOW_MS]
    if not failed and not stt_slow and not reply_slow:
        return GOOD, f"Voxa answered all {len(rows)} test prompts quickly.", ""
    problems: list[str] = []
    if failed:
        problems.append(f"{len(failed)} of {len(rows)} prompts did not get a full answer")
    if stt_slow:
        problems.append("speech recognition is slow (the model may be running on the CPU)")
    if reply_slow:
        problems.append("the brain is slow to start replying (check the model and the GPU)")
    return NEEDS_ATTENTION, "; ".join(problems) + ".", (
        "Check that the brain model and Whisper are running on the GPU in Voxa's settings."
    )


def overall_verdict(steps: list[StepResult]) -> str:
    """The one line the report's Send summary carries."""
    for step in steps:
        if step.status == NEEDS_ATTENTION:
            return NEEDS_ATTENTION
    if any(step.status == ERROR for step in steps):
        return NEEDS_ATTENTION
    return GOOD


# --------------------------------------------------------------------------- results


@dataclass
class StepResult:
    """One step of the check: what was measured, the plain verdict, and the advice."""

    name: str
    status: str = SKIPPED
    detail: str = ""
    advice: str = ""
    measurements: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "advice": self.advice,
            "measurements": self.measurements,
        }


@dataclass
class CheckResult:
    """The whole check: every step's result, what was heard, and the verdict."""

    status: str = GOOD
    steps: list[StepResult] = field(default_factory=list)
    transcripts: list[str] = field(default_factory=list)

    def step(self, name: str) -> StepResult | None:
        for item in self.steps:
            if item.name == name:
                return item
        return None

    def verdict_summary(self) -> str:
        """The verdict line: what is wrong, in plain words, or that everything is fine."""
        problems = [f"{step.name}: {step.detail}" for step in self.steps if step.status == NEEDS_ATTENTION]
        if not problems:
            return "everything checks out"
        return "; ".join(problems)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "verdict": self.verdict_summary(),
            "steps": [step.as_dict() for step in self.steps],
            "transcripts": list(self.transcripts),
        }


# --------------------------------------------------------------------------- case selection


def _case_field(case: Any, name: str, default: Any = "") -> Any:
    if isinstance(case, dict):
        return case.get(name, default)
    return getattr(case, name, default)


def select_speed_cases(cases: list[Any], count: int = SPEED_CASE_COUNT) -> list[Any]:
    """``count`` cases spread evenly across the whole file, deterministic: the same
    file always picks the same cases, so two runs of the check compare."""
    ordered = sorted(cases, key=lambda case: (str(_case_field(case, "category")), str(_case_field(case, "id"))))
    if len(ordered) <= count:
        return ordered
    indices = sorted({round(i * (len(ordered) - 1) / (count - 1)) for i in range(count)})
    return [ordered[i] for i in indices]


def load_speed_cases(path: Path) -> list[Any]:
    """The wide case file as a list of cases; a missing or broken file is an empty list."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(payload, dict):
        payload = payload.get("cases", [])
    return [case for case in payload if isinstance(case, dict)] if isinstance(payload, list) else []


def default_cases_wide_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "cases-wide.json"


# --------------------------------------------------------------------------- volume plan


def volume_raise_plan(current: int | None, target: int = 100, step: int = 5) -> list[int]:
    """The volume levels to walk through when raising: never below ``current``,
    never above ``target``. An empty plan means "nothing to raise to"."""
    if current is None:
        return []
    current = max(0, min(100, int(current)))
    target = max(0, min(100, int(target)))
    if current >= target:
        return []
    levels = []
    value = current + step
    while value < target:
        levels.append(value)
        value += step
    levels.append(target)
    return levels


def set_volume_checked(runner: Callable[..., Any], sink: str, percent: int, current: int | None) -> None:
    """Raise (or unmute-then-raise) the output volume, refusing anything that would
    lower it: the check never makes the room quieter without being asked."""
    if current is not None and percent < current:
        raise ValueError(f"refusing to lower the volume from {current}% to {percent}%")
    runner("set-sink-volume", sink, f"{percent}%")


# --------------------------------------------------------------------------- the check


class Cancelled(Exception):
    """Raised inside the check when the user cancels; the CLI exits 130 with it."""


def run_setup_check(
    hardware: Any,
    *,
    cases: list[Any] | None = None,
    wake_phrase: str = WAKE_PHRASE,
    include_transcripts: bool = False,
    confirm: Callable[[str], bool] | None = None,
    cancel: Callable[[], bool] | None = None,
    log: Callable[[str], None] = print,
    on_step: Callable[[StepResult], None] | None = None,
    system_facts: dict | None = None,
) -> CheckResult:
    """The whole check, step by step, through ``hardware``.

    ``confirm`` asks the user before anything plays or changes (None means "already
    consented", which is what --yes and the GUI's consent dialog pass). ``cancel``
    is polled between steps. Every step's verdict is plain language; nothing here
    lowers the volume, and nothing touches the system settings without ``confirm``.
    """
    result = CheckResult()
    if cases is None:
        cases = []

    def note(step: StepResult) -> None:
        result.steps.append(step)
        if on_step is not None:
            on_step(step)

    def cancelled() -> bool:
        return bool(cancel and cancel())

    def ask(message: str) -> bool:
        if confirm is None:
            return True
        return bool(confirm(message))

    try:
        _step_microphone(hardware, log=log, cancel=cancelled, note=note)
        if cancelled():
            raise Cancelled()
        _step_speakers(
            hardware,
            log=log,
            cancel=cancelled,
            ask=ask,
            note=note,
            transcripts=result.transcripts,
            include_transcripts=include_transcripts,
        )
        if cancelled():
            raise Cancelled()
        _step_echo(hardware, log=log, cancel=cancelled, ask=ask, note=note)
        if cancelled():
            raise Cancelled()
        _step_wake(
            hardware,
            wake_phrase=wake_phrase,
            log=log,
            cancel=cancelled,
            note=note,
            transcripts=result.transcripts,
            include_transcripts=include_transcripts,
        )
        if cancelled():
            raise Cancelled()
        _step_speed(hardware, cases=cases, log=log, cancel=cancelled, note=note)
        _step_system(system_facts=system_facts, note=note)
    except Cancelled:
        result.status = CANCELLED
        return result

    result.status = overall_verdict(result.steps)
    return result


def _finish(step: StepResult, status: str, detail: str, advice: str = "", **measurements: Any) -> StepResult:
    step.status = status
    step.detail = detail
    step.advice = advice
    for key, value in measurements.items():
        if value is not None:
            step.measurements[key] = value
    return step


def _step_microphone(hardware: Any, *, log: Callable[[str], None], cancel: Callable[[], bool], note) -> None:
    step = StepResult(name=STEP_MIC)
    log("Step 1 of 6: microphone")
    try:
        floor = hardware.record(3.0, label="room noise")
        log("  Now speak naturally for a few seconds - the level meter is watching.")
        speech = hardware.record(5.0, label="your voice")
        peak = peak_dbfs(speech)
        floor_level = rms_dbfs(floor)
        clip = clipping_ratio(speech)
        status, detail, advice = mic_verdict(peak, floor_level, clip)
        _finish(
            step,
            status,
            detail,
            advice,
            peak_dbfs=peak,
            noise_floor_dbfs=floor_level,
            clipping_ratio=clip,
            sample_rate=getattr(hardware, "sample_rate", None),
        )
    except Exception as exc:  # noqa: BLE001 - a broken mic is a verdict, not a crash
        _finish(step, ERROR, f"The microphone check could not run: {exc}")
    note(step)
    log(f"  {step.detail}" + (f" - {step.advice}" if step.advice else ""))


def _step_speakers(
    hardware: Any,
    *,
    log: Callable[[str], None],
    cancel: Callable[[], bool],
    ask: Callable[[str], bool],
    note,
    transcripts: list[str],
    include_transcripts: bool,
) -> None:
    step = StepResult(name=STEP_SPEAKERS)
    log("Step 2 of 6: speakers")
    try:
        volume, muted = hardware.output_state()
        step.measurements["output_volume_percent"] = volume
        step.measurements["output_muted"] = muted
        if muted and ask("The speakers are muted. Unmute them so the test voice can play?"):
            hardware.unmute()
            volume, muted = hardware.output_state()
            step.measurements["output_volume_percent"] = volume
            step.measurements["output_muted"] = muted
        if not ask("This plays a short test voice at your current volume. Continue?"):
            _finish(step, SKIPPED, "Skipped: you declined the test voice.")
            note(step)
            return
        floor = hardware.record(2.0, label="room noise")
        voice = hardware.play_and_record("Voxa test voice, one two three.", seconds=3.0)
        voice_level = rms_dbfs(voice)
        floor_level = rms_dbfs(floor)
        gap = audibility_gap_db(voice_level, floor_level)
        status, detail, advice = speaker_verdict(voice_level, floor_level, volume, muted)
        _finish(
            step,
            status,
            detail,
            advice,
            voice_dbfs=voice_level,
            noise_floor_dbfs=floor_level,
            gap_db=gap,
        )
        if status == NEEDS_ATTENTION and volume is not None and volume < 100 and ask(
            "Raise the output volume to help the test voice be heard?"
        ):
            for level in volume_raise_plan(volume):
                set_volume_checked(hardware.pactl, hardware.sink_name(), level, volume)
                volume = level
            step.measurements["output_volume_percent"] = volume
            status, detail, advice = speaker_verdict(
                rms_dbfs(hardware.play_and_record("Voxa test voice, one two three.", seconds=3.0)),
                floor_level,
                volume,
                False,
            )
            _finish(step, status, detail, advice, output_volume_percent=volume)
    except Exception as exc:  # noqa: BLE001
        _finish(step, ERROR, f"The speaker check could not run: {exc}")
    note(step)
    log(f"  {step.detail}" + (f" - {step.advice}" if step.advice else ""))


def _step_echo(hardware: Any, *, log: Callable[[str], None], cancel: Callable[[], bool], ask, note) -> None:
    step = StepResult(name=STEP_ECHO)
    log("Step 3 of 6: echo cancellation")
    try:
        if not ask("This plays a short test voice while recording, to measure echo cancellation. Continue?"):
            _finish(step, SKIPPED, "Skipped: you declined the echo measurement.")
            note(step)
            return
        erle, mode = hardware.echo_measure("Voxa echo test, one two three.")
        status, detail, advice = echo_verdict(erle, mode)
        _finish(step, status, detail, advice, erle_db=erle, echo_mode=mode)
    except Exception as exc:  # noqa: BLE001
        _finish(step, ERROR, f"The echo check could not run: {exc}")
    note(step)
    log(f"  {step.detail}" + (f" - {step.advice}" if step.advice else ""))


def _step_wake(
    hardware: Any,
    *,
    wake_phrase: str,
    log: Callable[[str], None],
    cancel: Callable[[], bool],
    note,
    transcripts: list[str],
    include_transcripts: bool,
) -> None:
    step = StepResult(name=STEP_WAKE)
    log("Step 4 of 6: wake word")
    try:
        heard = 0
        attempts = 2
        for attempt in range(1, attempts + 1):
            log(f"  Say “{wake_phrase}” (attempt {attempt} of {attempts}).")
            outcome = hardware.listen_for_wake(wake_phrase, seconds=6.0)
            transcript = str(outcome.get("transcript", "") or "")
            if transcript and include_transcripts:
                transcripts.append(f"wake attempt {attempt}: {transcript}")
            if outcome.get("heard"):
                heard += 1
        status, detail, advice = wake_verdict(heard, attempts)
        _finish(step, status, detail, advice, heard=heard, attempts=attempts)
    except Exception as exc:  # noqa: BLE001
        _finish(step, ERROR, f"The wake-word check could not run: {exc}")
    note(step)
    log(f"  {step.detail}" + (f" - {step.advice}" if step.advice else ""))


def _step_speed(hardware: Any, *, cases: list[Any], log: Callable[[str], None], cancel: Callable[[], bool], note) -> None:
    step = StepResult(name=STEP_SPEED)
    log("Step 5 of 6: speed")
    try:
        chosen = select_speed_cases(cases)
        if not chosen:
            _finish(step, SKIPPED, "No test cases were available to speak.", "Point --cases-wide at a case file.")
            note(step)
            return
        rows: list[dict] = []
        for index, case in enumerate(chosen, start=1):
            if cancel():
                raise Cancelled()
            case_id = str(_case_field(case, "id", f"case-{index}"))
            prompt = str(_case_field(case, "prompt", ""))
            log(f"  {index}/{len(chosen)}: {prompt}")
            row = hardware.speed_case(prompt)
            row.setdefault("id", case_id)
            rows.append(row)
        status, detail, advice = speed_verdict(rows)
        _finish(step, status, detail, advice, cases=rows)
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        _finish(step, ERROR, f"The speed check could not run: {exc}")
    note(step)
    log(f"  {step.detail}" + (f" - {step.advice}" if step.advice else ""))


def _step_system(*, system_facts: dict | None, note) -> None:
    step = StepResult(name=STEP_SYSTEM)
    facts = system_facts or {}
    gpus = facts.get("gpus") or []
    gpu = gpus[0] if gpus else {}
    brain = facts.get("brain") or {}
    stt = facts.get("stt") or {}
    parts = []
    if gpu.get("name"):
        parts.append(f"GPU {gpu['name']}" + (f" ({gpu.get('vram_gb')} GB VRAM)" if gpu.get("vram_gb") else ""))
    if brain.get("model"):
        parts.append(f"brain model {brain['model']}")
    if stt.get("model"):
        parts.append(f"STT model {stt['model']} on {stt.get('device') or 'an unknown device'}")
    step.status = GOOD
    step.detail = "System: " + "; ".join(parts) if parts else "System summary unavailable."
    step.measurements["system"] = facts
    note(step)


# --------------------------------------------------------------------------- the report


def build_check_report_files(
    *,
    code: str,
    result: CheckResult,
    system_facts: dict | None = None,
    anonymizer: Any = None,
    include_transcripts: bool = False,
) -> dict[str, bytes]:
    """The check's report files, through vrep1's own builder: the same preview, the
    same zip, the same Send. Transcripts ride along only with the opt-in."""
    from voxa import report as voxa_report

    logs = {"setup-check.log": format_check_log(result, include_transcripts=include_transcripts)}
    performance: dict[str, Any] = {"setup_check": result.as_dict()}
    if anonymizer is not None:
        performance = anonymizer.deep(performance)
    facts = dict(system_facts or {})
    return voxa_report.build_report_files(
        code=code,
        description=f"VoxaTest setup check: {result.verdict_summary()}",
        system_facts=facts,
        performance=performance,
        logs=logs,
    )


def format_check_log(result: CheckResult, *, include_transcripts: bool = False) -> str:
    """The human-readable setup-check log the report carries."""
    lines = [f"VoxaTest setup check - {result.status}"]
    for step in result.steps:
        lines.append(f"[{step.status}] {step.name}: {step.detail}")
        if step.advice:
            lines.append(f"    advice: {step.advice}")
    if include_transcripts and result.transcripts:
        lines.append("Transcripts:")
        lines.extend(f"  {line}" for line in result.transcripts)
    return "\n".join(lines) + "\n"


def send_summary(result: CheckResult) -> str:
    """The Send button's summary line, fixed by the task: the verdict in one line."""
    return f"VoxaTest setup check: {result.verdict_summary()}"


# --------------------------------------------------------------------------- fixtures


class FixtureHardware:
    """The check's hardware, played back from a fixture directory: the same six
    measurement calls, answered from recorded WAVs and a manifest, so the whole
    check runs headless in the tests and on any machine without a microphone."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        manifest_path = self.directory / "manifest.json"
        self.manifest: dict = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.sample_rate = int(self.manifest.get("sample_rate", 16000))
        self.spoken: list[str] = []
        self.volume_changes: list[int] = []

    def _wav(self, name: str | None) -> list[float] | None:
        if not name:
            return None
        path = self.directory / name
        if not path.exists():
            return None
        import wave

        with wave.open(str(path), "rb") as handle:
            frames = handle.readframes(handle.getnframes())
        import array

        samples = array.array("h")
        samples.frombytes(frames)
        return [s / 32768.0 for s in samples]

    def record(self, seconds: float, label: str = "") -> list[float] | None:
        key = {"room noise": "floor_recording", "your voice": "mic_recording"}.get(label)
        if key is None:
            return None
        return self._wav(self.manifest.get(key))

    def output_state(self) -> tuple[int | None, bool | None]:
        volume = self.manifest.get("output_volume_percent")
        muted = self.manifest.get("output_muted")
        return (int(volume) if volume is not None else None, bool(muted) if muted is not None else None)

    def sink_name(self) -> str:
        return str(self.manifest.get("sink", "@DEFAULT_SINK@"))

    def pactl(self, *args: str) -> tuple[int, str]:
        return (0, "")

    def unmute(self) -> None:
        self.manifest["output_muted"] = False

    def play_and_record(self, text: str, seconds: float = 3.0) -> list[float] | None:
        self.spoken.append(text)
        return self._wav(self.manifest.get("voice_recording"))

    def echo_measure(self, text: str) -> tuple[float | None, str | None]:
        self.spoken.append(text)
        erle = self.manifest.get("erle_db")
        mode = self.manifest.get("echo_mode")
        return (float(erle) if erle is not None else None, str(mode) if mode else None)

    def listen_for_wake(self, phrase: str, seconds: float = 6.0) -> dict:
        transcript = str(self.manifest.get("wake_transcript", "") or "")
        heard = bool(self.manifest.get("wake_heard", False))
        return {"heard": heard, "transcript": transcript}

    def speed_case(self, prompt: str) -> dict:
        rows = self.manifest.get("speed_timings") or []
        self.spoken.append(prompt)
        if not rows:
            return {"id": "", "passed": False, "error": "no speed fixture"}
        row = dict(rows.pop(0) if len(rows) > 1 else rows[0])
        return row


# --------------------------------------------------------------------------- live hardware


class LiveHardware:
    """The check's hardware on a real machine: Voxa's own capture and speech, the
    system volume through pactl, and the action log for the speed timings. Every
    call degrades to a plain verdict when the hardware is missing."""

    def __init__(self) -> None:
        self.sample_rate = 16000
        self._capture: Any = None
        self._speech: Any = None
        self._whisper: Any = None
        self._settings: Any = None

    def _load_settings(self) -> Any:
        if self._settings is None:
            from .config import load_settings

            self._settings = load_settings()
        return self._settings

    def _capture_object(self) -> Any:
        if self._capture is None:
            from voxa.audio import AudioCapture

            self._capture = AudioCapture()
        return self._capture

    def record(self, seconds: float, label: str = "") -> list[float] | None:
        import numpy as np

        settings = self._load_settings()
        capture = self._capture_object()
        chunks: list = []
        done_done = False

        def on_audio(pcm: bytes, _level: float) -> None:
            chunks.append(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)

        def on_error(_message: str) -> None:
            nonlocal done_done
            done_done = True

        try:
            capture.start(settings.input_device or "", on_audio, lambda _level: None, on_error)
        except Exception:  # noqa: BLE001 - no microphone at all
            return None
        deadline = time.monotonic() + seconds
        try:
            while time.monotonic() < deadline and not done_done:
                time.sleep(0.05)
        finally:
            try:
                capture.stop()
            except Exception:  # noqa: BLE001
                pass
        if not chunks:
            return None
        return np.concatenate(chunks).tolist()

    def output_state(self) -> tuple[int | None, bool | None]:
        from voxa.echo import _pactl

        code, out = _pactl("get-sink-volume", "@DEFAULT_SINK@")
        volume = None
        if code == 0 and "%" in out:
            try:
                volume = int(out.split("%")[0].split()[-1])
            except (IndexError, ValueError):
                volume = None
        code, out = _pactl("get-sink-mute", "@DEFAULT_SINK@")
        muted = out.strip().lower().endswith("yes") if code == 0 else None
        return volume, muted

    def sink_name(self) -> str:
        return "@DEFAULT_SINK@"

    def pactl(self, *args: str) -> tuple[int, str]:
        from voxa.echo import _pactl

        return _pactl(*args)

    def unmute(self) -> None:
        self.pactl("set-sink-mute", "@DEFAULT_SINK@", "0")

    def _speak(self, text: str) -> None:
        import threading

        from voxa.speech import SpeechService

        if self._speech is None:
            self._speech = SpeechService(stream_tag="VoxaTest")
        settings = self._load_settings()
        done = threading.Event()
        self._speech.speak(
            text,
            getattr(settings, "tts_rate", 1.0),
            getattr(settings, "tts_voice", ""),
            on_started=lambda: None,
            on_done=done.set,
            on_error=lambda _message: done.set(),
        )
        done.wait(getattr(settings, "speak_timeout_seconds", 30.0))

    def play_and_record(self, text: str, seconds: float = 3.0) -> list[float] | None:
        import threading

        recorded: list = []

        def worker() -> None:
            recorded.append(self.record(seconds, label="voice"))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self._speak(text)
        thread.join(timeout=seconds + 5.0)
        return recorded[0] if recorded else None

    def echo_measure(self, text: str) -> tuple[float | None, str | None]:
        """Play the test voice while the canceller runs: ERLE is what the canceller
        removed from the microphone, measured the same way the app measures it."""
        import numpy as np

        from voxa import anc, reference
        from voxa import echo as echo_module
        from voxa.audio import AudioCapture

        settings = self._load_settings()
        mode = getattr(settings, "echo_mode", None) or "voxa"
        capture = AudioCapture()
        raw: list = []
        cleaned: list = []

        def on_audio(pcm: bytes, _level: float) -> None:
            cleaned.append(np.frombuffer(pcm, dtype="<i2"))

        try:
            monitor = echo_module.default_monitor_source()
            decision = reference.choose_reference_source(monitor, reference.sink_input_rows())
            capture.set_echo_mode(mode, decision.source)
        except Exception:  # noqa: BLE001 - no monitor to reference against
            capture.set_echo_mode(mode, None)
        try:
            capture.start(settings.input_device or "", on_audio, lambda _level: None, lambda _message: None)
        except Exception:  # noqa: BLE001
            return None, mode
        try:
            self._speak(text)
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                time.sleep(0.1)
                for frame in capture.drain_joint_frames():
                    raw.append(np.frombuffer(frame[1], dtype="<i2"))
            for frame in capture.drain_joint_frames():
                raw.append(np.frombuffer(frame[1], dtype="<i2"))
        finally:
            try:
                capture.stop()
            except Exception:  # noqa: BLE001
                pass
        if not raw or not cleaned:
            return None, mode
        mic = np.concatenate(raw).astype(np.float64) / 32768.0
        out = np.concatenate(cleaned).astype(np.float64) / 32768.0
        try:
            return float(anc.erle_db(mic, out)), mode
        except Exception:  # noqa: BLE001
            return None, mode

    def _whisper_model(self) -> Any:
        if self._whisper is None:
            settings = self._load_settings()
            import whisper  # the same model the harness loads

            self._whisper = whisper.load_model(getattr(settings, "whisper_model", "base"))
        return self._whisper

    def listen_for_wake(self, phrase: str, seconds: float = 6.0) -> dict:
        from . import listening

        command = listening.action_command("start-listening")
        if command is not None:
            try:
                listening._run_simple(command)
            except Exception:  # noqa: BLE001
                pass
        samples = self.record(seconds, label="wake")
        if samples is None:
            return {"heard": False, "transcript": ""}
        try:
            import numpy as np

            model = self._whisper_model()
            audio = np.asarray(samples, dtype=np.float32)
            result = model.transcribe(audio, fp16=False)
            transcript = str(result.get("text", "")).strip()
        except Exception:  # noqa: BLE001
            return {"heard": False, "transcript": ""}
        heard = "voxa" in transcript.lower()
        return {"heard": heard, "transcript": transcript}

    def speed_case(self, prompt: str) -> dict:
        """Speak one prompt and read the turn's timings from Voxa's action log."""
        from voxa.agent.actionlog import default_path

        settings = self._load_settings()
        wake = getattr(settings, "wake_word", "Voxa")
        path = default_path()
        before = path.stat().st_size if path.exists() else 0
        self._speak(f"{wake}. {prompt}")
        row = {"id": "", "passed": False}
        deadline = time.monotonic() + getattr(settings, "case_timeout_seconds", 45.0)
        while time.monotonic() < deadline:
            row = _timings_after(path, before)
            if row is not None:
                row["passed"] = True
                return row
            time.sleep(0.25)
        return row


def _timings_after(path: Path, start_size: int) -> dict | None:
    """The first stage record the action log gained past ``start_size`` bytes."""
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if len(text) <= start_size:
        return None
    for line in text[start_size:].splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        timings = record.get("timings")
        if record.get("route") == "stage" and timings:
            return {
                "stt_ms": float(timings.get("endpoint_stt_ms") or 0),
                "route_ms": float(timings.get("stt_route_ms") or 0),
                "reply_start_ms": float(timings.get("vad_first_pcm_ms") or 0),
                "total_ms": float(timings.get("vad_sink_ms") or timings.get("vad_reply_end_ms") or 0),
            }
    return None