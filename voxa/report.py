"""Build the problem report the user previews and (maybe) sends.

A voice assistant's logs hold what people say at home, so the report is OPT-IN:
it is built only when the user asks for it (Help menu or the "send a problem
report" voice command), anonymised, previewed file by file, and nothing leaves
the machine unless the user presses Send (voxa/reportsend.py does that part).

Pure Python: no GTK, no network. Every host probe is a parameter with a live
default, so the report dialog passes the real ones from the running app and the
tests pass fakes. The report folder lives in the app's own data dir
(~/.var/app/io.github.crhy.voxa/data/voxa/reports/<timestamp>/ inside the
Flatpak), the same place the rest of the app's data goes.
"""

from __future__ import annotations

import json
import os
import platform
import re
import secrets as _secrets
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_WINDOW_MINUTES",
    "PERFORMANCE_SAMPLE_SECONDS",
    "PERFORMANCE_TURNS",
    "REPORT_SIZE_CAP_BYTES",
    "REPORT_TIME_WINDOWS_MINUTES",
    "Anonymizer",
    "build_performance",
    "build_report_files",
    "build_system_facts",
    "collect_logs",
    "default_anonymizer",
    "default_system_facts",
    "fit_report_to_cap",
    "generate_report_code",
    "redact_transcript",
    "reports_root",
    "sample_idle_usage",
    "tail_actions_log",
    "tail_barge_log",
    "write_report",
    "zip_report_files",
]

#: The log windows the dialog offers, in minutes (task vrep1: configurable 10/30/120).
REPORT_TIME_WINDOWS_MINUTES = (10, 30, 120)
DEFAULT_WINDOW_MINUTES = 30

#: The zip cap the task sets: trim the logs oldest-first until the zip fits.
REPORT_SIZE_CAP_BYTES = 5 * 1024 * 1024

#: How many measured turns go into performance.json, and how long the idle sample runs.
PERFORMANCE_TURNS = 10
PERFORMANCE_SAMPLE_SECONDS = 10

#: The report code's alphabet: Crockford base32 without the look-alikes (I L O U).
_CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

_MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b")
# The long forms (2001:db8:0:0:0:0:0:1) AND the ::-compressed ones logs actually carry
# (fe80::1, 2001:db8::1, ::1): a compressed address is still an address, and leaking it
# would defeat the anonymiser. Clock times (12:00:00.000) never match: they have too few
# colon-separated groups and no trailing-colon or :: form.
_IPV6_RE = re.compile(
    r"(?<![0-9A-Fa-f:.])"
    r"(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){3,7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,7}:(?:[0-9A-Fa-f]{1,4})?"
    r"|::(?:[0-9A-Fa-f]{1,4})?"
    r"|:(?::[0-9A-Fa-f]{1,4}){1,7}"
    r")"
    r"(?![0-9A-Fa-f:])"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# "api_key: sk-...", "token=...", "secret: ...", "password=..." and friends: the NAME stays,
# the VALUE goes. Over-matching is safe here: a report is better too quiet than one leak.
_SECRET_ASSIGN_RE = re.compile(
    r"((?:api[_-]?)?(?:key|token|secret|passw(?:or)?d|credential|auth)(?:[_-]?\w+)?)\s*[:=]\s*"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)


def reports_root() -> Path:
    """Where problem reports are kept.

    Inside the Flatpak the app's data dir is ``~/.var/app/io.github.crhy.voxa/data``
    (XDG_DATA_HOME), so this is the task's ``.../data/voxa/reports``; outside the
    sandbox it is the usual ``~/.local/share/voxa/reports``.
    """
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "voxa" / "reports"


def generate_report_code() -> str:
    """A short, human-readable report code: ``VXR-7K3P-QM``.

    Random per report, so two reports never collide in practice and the code is
    the only thing the user has to quote when they write to the maintainers.
    """
    letters = "".join(_CODE_ALPHABET[b % len(_CODE_ALPHABET)] for b in _secrets.token_bytes(6))
    return f"VXR-{letters[:4]}-{letters[4:]}"


def redact_transcript(text: str) -> str:
    """The DEFAULT for what was said: a word count, never the words themselves."""
    words = len((text or "").split())
    return f"<speech: {words} words>"


class Anonymizer:
    """Replaces the identifying parts of report text before it is written down.

    Home path, user name, hostname, IP/MAC addresses, e-mail addresses, anything
    that looks like a key/token/secret assignment, and every value the secrets
    store ever held. Built once per report; ``text`` for a string, ``deep`` for
    a whole JSON-able structure.
    """

    def __init__(self, *, home: str = "", user: str = "", host: str = "", secret_values: tuple[str, ...] = ()) -> None:
        self._home = home or ""
        self._user = user or ""
        self._host = host or ""
        # Only values long enough to be a real secret: a 1-2 character "secret"
        # would otherwise shred ordinary words out of the logs.
        self._secrets = sorted({v for v in secret_values if v and len(v) >= 4}, key=len, reverse=True)

    def text(self, value: str) -> str:
        if not value:
            return value
        if self._home:
            value = value.replace(self._home, "~")
        if self._user:
            value = value.replace(self._user, "<user>")
        if self._host:
            value = value.replace(self._host, "<host>")
        value = _MAC_RE.sub("<mac>", value)
        value = _IPV6_RE.sub("<ip>", value)
        value = _IPV4_RE.sub("<ip>", value)
        value = _EMAIL_RE.sub("<email>", value)
        value = _SECRET_ASSIGN_RE.sub(r"\1=<redacted>", value)
        for secret in self._secrets:
            value = value.replace(secret, "<redacted>")
        return value

    def deep(self, obj: Any) -> Any:
        """Anonymise every string inside a dict/list structure (keys included)."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {self.text(str(k)): self.deep(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.deep(v) for v in obj]
        return obj


def default_anonymizer() -> Anonymizer:
    """The anonymiser for the live app: this machine's home/user/host plus every
    secret value the action log ever masked and the two API keys the keyring holds."""
    from .agent import actionlog

    home = str(Path.home())
    try:
        import getpass

        user = getpass.getuser()
    except (KeyError, ImportError):
        user = Path(home).name
    host = platform.node() or ""
    values = list(actionlog.registered_secret_values())
    values.extend(_keyring_secret_values())
    return Anonymizer(home=home, user=user, host=host, secret_values=tuple(values))


def _keyring_secret_values() -> list[str]:
    """The two API keys Voxa keeps in the keyring, for masking if they leaked into a log."""
    from .agent.secrets import default_store

    store = default_store()
    found = []
    for name in ("openai api key", "anthropic api key"):
        try:
            value = store.lookup(name)
        except Exception:  # noqa: BLE001 - a missing keyring must never break the report
            value = ""
        if value:
            found.append(value)
    return found


def _parse_log_time(text: str) -> datetime | None:
    """The timestamp of one log line, or None when the line carries no usable time."""
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def tail_actions_log(
    path: Path,
    minutes: int,
    *,
    now: datetime | None = None,
    include_transcripts: bool = False,
    anonymizer: Anonymizer | None = None,
) -> str | None:
    """The actions.jsonl lines from the last ``minutes`` minutes, or None when the
    log does not exist.

    By default what was heard and what Voxa said are replaced by their word
    counts (``redact_transcript``); ``include_transcripts`` keeps the words for
    hearing-problem reports. Everything else goes through the anonymiser.
    """
    if not path.exists():
        return None
    cutoff = (now or datetime.now()) - timedelta(minutes=minutes)
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        stamp = _parse_log_time(str(record.get("time", "")))
        if stamp is None or stamp < cutoff:
            continue
        if not include_transcripts:
            for field in ("heard", "speech"):
                if record.get(field):
                    record[field] = redact_transcript(str(record[field]))
        if anonymizer is not None:
            record = anonymizer.deep(record)
        kept.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(kept) + ("\n" if kept else "")


def tail_barge_log(
    path: Path,
    minutes: int,
    *,
    now: datetime | None = None,
    anonymizer: Anonymizer | None = None,
) -> str | None:
    """The barge.log lines from the last ``minutes`` minutes, or None when the log
    does not exist.

    barge.log carries only a clock time (HH:MM:SS.mmm), no date, so a line is
    kept when its clock time is within ``minutes`` minutes behind ``now`` measured
    around the clock - which is exactly the midnight-crossing case, and needs no
    assumption about the log's ordering or age.
    """
    if not path.exists():
        return None
    moment = now or datetime.now()
    window = timedelta(minutes=minutes)
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        clock: datetime | None = None
        for fmt, width in (("%H:%M:%S.%f", 12), ("%H:%M:%S", 8)):
            try:
                clock = datetime.strptime(line[:width], fmt)
                break
            except ValueError:
                continue
        if clock is None:
            kept.append(line)  # not a timestamped line: keep it, it is rare and cheap
            continue
        age = (moment - clock.replace(year=moment.year, month=moment.month, day=moment.day)) % timedelta(hours=24)
        if age > window and age < timedelta(hours=24) - window:
            continue  # behind the window and not just past midnight: out
        kept.append(anonymizer.text(line) if anonymizer is not None else line)
    return "\n".join(kept) + ("\n" if kept else "")


def collect_logs(
    *,
    minutes: int = DEFAULT_WINDOW_MINUTES,
    include_transcripts: bool = False,
    anonymizer: Anonymizer | None = None,
    state_dir: Path | None = None,
    app_log: Path | None = None,
    now: datetime | None = None,
) -> dict[str, str]:
    """The log files the report carries, by the name they get inside ``logs/``.

    The app log only when one exists (the live app logs to stdout/journal, so on
    most machines this is just barge.log and actions.jsonl); a missing file is
    skipped, never an error.
    """
    from .agent.actionlog import default_path

    state = Path(state_dir) if state_dir is not None else default_path().parent
    found: dict[str, str] = {}
    barge = tail_barge_log(state / "barge.log", minutes, now=now, anonymizer=anonymizer)
    if barge:
        found["barge.log"] = barge
    actions = tail_actions_log(
        state / "actions.jsonl", minutes, now=now, include_transcripts=include_transcripts, anonymizer=anonymizer
    )
    if actions:
        found["actions.jsonl"] = actions
    if app_log is not None and Path(app_log).exists():
        text = Path(app_log).read_text(encoding="utf-8", errors="replace")
        if text.strip():
            found["app.log"] = anonymizer.text(text) if anonymizer is not None else text
    return found


def build_system_facts(
    *,
    version: str,
    commit: str | None,
    flatpak_runtime: str | None,
    distro: str | None,
    kernel: str | None,
    cpu_model: str | None,
    cpu_cores: int | None,
    ram_gb: float | None,
    gpus: list[dict],
    brain: dict,
    stt: dict,
    tts_voice: str | None,
    echo_mode: str | None,
    audio_devices: list[dict],
    session_type: str | None,
    desktop: str | None,
    anonymizer: Anonymizer | None = None,
) -> dict:
    """Assemble system.json's content from already-collected values.

    Every string goes through the anonymiser when one is given, so a device name
    or a distro variant can never carry the user's name out of the machine.
    """
    facts = {
        "voxa_version": version,
        "voxa_commit": commit,
        "flatpak_runtime": flatpak_runtime,
        "distro": distro,
        "kernel": kernel,
        "cpu": {"model": cpu_model, "cores": cpu_cores},
        "ram_gb": ram_gb,
        "gpus": gpus,
        "brain": brain,
        "stt": stt,
        "tts_voice": tts_voice,
        "echo_cancel_mode": echo_mode,
        "audio_devices": audio_devices,
        "session_type": session_type,
        "desktop": desktop,
    }
    return anonymizer.deep(facts) if anonymizer is not None else facts


def _read_os_release() -> str | None:
    """The distro as os-release's NAME + VERSION only - never the pretty string
    with the user's edits, never anything else from the file."""
    for path in (Path("/usr/lib/os-release"), Path("/etc/os-release")):
        try:
            name = version = ""
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("NAME="):
                    name = line.split("=", 1)[1].strip().strip('"')
                elif line.startswith("VERSION="):
                    version = line.split("=", 1)[1].strip().strip('"')
            if name:
                return f"{name} {version}".strip()
        except OSError:
            continue
    return None


def _read_cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _flatpak_runtime() -> str | None:
    """The Flatpak runtime this app runs on ("org.gnome.Platform/x86_64/50"), or
    None when flatpak(1) is not in reach. Only asked inside a sandbox."""
    from .agent.host import host_command

    try:
        proc = subprocess.run(
            host_command(["flatpak", "info", "--show-runtime", "io.github.crhy.voxa"]),
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _gpu_driver(vendor: str) -> str | None:
    """Best effort: the Nvidia driver version file, else the AMD sysfs driver."""
    try:
        if vendor == "nvidia":
            first = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8").splitlines()
            if first:
                return first[0].strip()
    except OSError:
        pass
    return None


def _default_audio_devices() -> list[dict]:
    """Sink and source names, sample rates, volume/mute and which is default,
    through the same host-wrapped pactl channel the rest of the app uses."""
    from . import echo

    devices: list[dict] = []
    try:
        default_sink = ""
        code, out = echo._pactl("get-default-sink")
        if code == 0:
            default_sink = out.strip()
        code, out = echo._pactl("list", "short", "sinks")
        if code == 0:
            for line in out.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    devices.append(_audio_device(parts[1], parts[2] if len(parts) > 2 else "", parts[1] == default_sink, "sink"))
        default_source = ""
        code, out = echo._pactl("get-default-source")
        if code == 0:
            default_source = out.strip()
        code, out = echo._pactl("list", "short", "sources")
        if code == 0:
            for line in out.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    devices.append(_audio_device(parts[1], parts[2] if len(parts) > 2 else "", parts[1] == default_source, "source"))
    except Exception:  # noqa: BLE001 - no pulseaudio, no audio facts: the report goes on
        return devices
    return devices


def _audio_device(name: str, sample_spec: str, is_default: bool, kind: str) -> dict:
    from . import echo

    rate = None
    match = re.search(r"(\d+)Hz", sample_spec or "")
    if match:
        rate = int(match.group(1))
    device: dict[str, Any] = {"name": name, "kind": kind, "sample_rate_hz": rate, "default": is_default}
    try:
        code, volume = echo._pactl("get-sink-volume" if kind == "sink" else "get-source-volume", name)
        if code == 0:
            device["volume"] = volume.strip().splitlines()[0] if volume.strip() else None
        code, mute = echo._pactl("get-sink-mute" if kind == "sink" else "get-source-mute", name)
        if code == 0:
            device["muted"] = "yes" in mute.lower()
    except Exception:  # noqa: BLE001
        pass
    return device


def default_system_facts(*, app: Any = None, anonymizer: Anonymizer | None = None, audio_probe: Callable[[], list[dict]] | None = None) -> dict:
    """system.json for the live app: real probes for everything, and whatever the
    running window can tell about the chosen brain, the STT model and the voice.

    ``app`` is the MainWindow (or anything with the same attributes); without it
    the app-dependent fields are None rather than guesses.
    """
    from . import APP_VERSION
    from .hardware import detect_gpu_devices, detect_system_ram_gb
    from .installer import is_flatpak

    settings = getattr(app, "settings", None)
    assistant = getattr(app, "assistant", None)
    assistant_model = getattr(app, "assistant_model", None)

    def setting(name: str, default: Any = None) -> Any:
        return getattr(settings, name, default) if settings is not None else default

    brain = {
        "backend": setting("ai_backend"),
        "model": setting("llamacpp_model") or setting("ollama_model") or setting("strata_url"),
        "loaded": bool(getattr(assistant, "is_active", False)) if assistant is not None else None,
        "state": str(getattr(assistant_model, "state", "")) if assistant_model is not None else None,
    }
    stt = {"model": setting("whisper_model"), "device": setting("gpu_device") or setting("gpu_choice")}
    gpus = []
    for gpu in detect_gpu_devices():
        gpus.append(
            {
                "vendor": gpu.vendor,
                "name": gpu.name,
                "driver": _gpu_driver(gpu.vendor),
                "vram_gb": gpu.total_vram_gb,
            }
        )
    flatpak_runtime = _flatpak_runtime() if is_flatpak() else None
    return build_system_facts(
        version=APP_VERSION,
        commit=os.environ.get("VOXA_BUILD_COMMIT"),
        flatpak_runtime=flatpak_runtime,
        distro=_read_os_release(),
        kernel=platform.release(),
        cpu_model=_read_cpu_model(),
        cpu_cores=os.cpu_count(),
        ram_gb=detect_system_ram_gb(),
        gpus=gpus,
        brain=brain,
        stt=stt,
        tts_voice=setting("tts_voice"),
        echo_mode=setting("echo_mode"),
        audio_devices=(audio_probe or _default_audio_devices)(),
        session_type=os.environ.get("XDG_SESSION_TYPE"),
        desktop=os.environ.get("XDG_CURRENT_DESKTOP"),
        anonymizer=anonymizer,
    )


def build_performance(*, turns: list[dict], usage: dict | None, engine_tokens_per_s: float | None = None) -> dict:
    """performance.json's content: the last measured turns' stage timings (already
    joined milliseconds from the StageJournal) and the idle usage sample."""
    return {
        "turns": turns,
        "engine_tokens_per_s": engine_tokens_per_s,
        "idle_usage": usage,
    }


def _default_usage_reader() -> dict:
    """One idle usage snapshot: load average over cores, RAM in use, GPU busy."""
    from .hardware import detect_gpu_devices, detect_system_ram_gb

    load: float | None = None
    try:
        load = os.getloadavg()[0]
    except OSError:
        pass
    cores = os.cpu_count() or 1
    ram_gb = detect_system_ram_gb()
    ram_used_gb = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                available_gb = int(line.split()[1]) / (1024.0**2)
                if ram_gb is not None:
                    ram_used_gb = round(ram_gb - available_gb, 2)
                break
    except (OSError, ValueError, IndexError):
        pass
    gpus = []
    for gpu in detect_gpu_devices():
        gpus.append({"name": gpu.name, "utilization_percent": gpu.utilization_percent, "used_vram_gb": gpu.used_vram_gb})
    return {
        "cpu_percent": round(load / cores * 100, 1) if load is not None else None,
        "ram_used_gb": ram_used_gb,
        "gpus": gpus,
    }


def sample_idle_usage(
    *,
    seconds: int = PERFORMANCE_SAMPLE_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
    reader: Callable[[], dict] | None = None,
) -> dict:
    """CPU/RAM/GPU use sampled for ``seconds`` while idle: one snapshot at the
    start, one after the wait. The probes are injectable so the tests never wait."""
    probe = reader or _default_usage_reader
    first = probe()
    sleeper(seconds)
    second = probe()
    return {"seconds": seconds, "start": first, "end": second}


def _recent_turn_timings(action_log_path: Path | None, turns: int) -> list[dict]:
    """The last ``turns`` measured turns from actions.jsonl: the stage records the
    pipeline files at the end of every reply, with their joined milliseconds."""
    from .agent.actionlog import default_path

    path = Path(action_log_path) if action_log_path is not None else default_path()
    if not path.exists():
        return []
    recent: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("route") == "stage" and record.get("timings"):
            recent.append({"time": record.get("time", ""), "timings": record["timings"]})
    return recent[-turns:]


def default_performance(
    *,
    action_log_path: Path | None = None,
    turns: int = PERFORMANCE_TURNS,
    usage: dict | None = None,
    anonymizer: Anonymizer | None = None,
) -> dict:
    """performance.json for the live app: the last measured turns plus the idle
    sample (the dialog runs the 10 s sample before it opens, so the report does
    not sit on the main thread)."""
    data = build_performance(turns=_recent_turn_timings(action_log_path, turns), usage=usage)
    return anonymizer.deep(data) if anonymizer is not None else data


def build_report_files(
    *,
    code: str,
    description: str,
    system_facts: dict,
    performance: dict,
    logs: dict[str, str],
) -> dict[str, bytes]:
    """The report's files, exactly as the preview shows them and exactly as the
    zip carries them: an ordered ``{name: content}`` mapping.

    The preview and the zip are the same dict by construction, so what the user
    reviewed is byte for byte what gets encrypted and sent.
    """
    files: dict[str, bytes] = {
        "report.txt": f"Voxa problem report {code}\n\n{description.strip()}\n".encode(),
        "system.json": (json.dumps(system_facts, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(),
        "performance.json": (json.dumps(performance, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(),
    }
    for name in sorted(logs):
        files[f"logs/{name}"] = logs[name].encode()
    return files


def zip_report_files(files: dict[str, bytes]) -> bytes:
    """The report zip: deterministic enough to compare, carrying exactly the files
    the preview showed."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
    return buffer.getvalue()


def fit_report_to_cap(files: dict[str, bytes], cap: int = REPORT_SIZE_CAP_BYTES) -> tuple[dict[str, bytes], bool]:
    """Return ``(files, trimmed)`` with the report zip at or under ``cap`` bytes.

    When the zip is over the cap the newest suffix of each log is kept and the
    oldest lines go first - a report is more useful with its recent history than
    its oldest - and the system/performance facts are never touched. Every pass
    makes progress: each log is cut to a strictly smaller suffix or dropped whole,
    so the loop always ends with the zip under the cap or with no logs left. When
    the required non-log files alone are over the cap they are returned untouched
    and ``trimmed`` is True; the caller explains that in the preview.
    """
    files = dict(files)
    trimmed = False
    while True:
        size = len(zip_report_files(files))
        if size <= cap:
            return files, trimmed
        logs = {name: files[name] for name in files if name.startswith("logs/")}
        if not logs:
            return files, trimmed  # nothing left to cut: the cap is what it is
        # Cut the oldest lines proportionally to how far over the cap the zip is;
        # the loop re-measures, so a rough first cut converges in a few rounds.
        keep_fraction = max(0.0, 1.0 - (size - cap) / size)
        changed = False
        for name, content in logs.items():
            lines = content.decode("utf-8", "replace").splitlines(keepends=True)
            keep = int(len(lines) * keep_fraction)
            if keep >= len(lines) and lines:
                continue  # this log fits whole; nothing to cut from it
            if keep <= 0 or not lines:
                del files[name]  # not one line fits: the log goes whole
            else:
                # The NEWEST ``keep`` lines. The old code sliced lines[keep:], which
                # kept the oldest remainder and kept everything when keep was 0.
                files[name] = "".join(lines[len(lines) - keep :]).encode()
            changed = True
        if not changed:
            return files, trimmed
        trimmed = True


def write_report(folder: Path, files: dict[str, bytes], zip_bytes: bytes) -> Path:
    """Write the report folder and its zip under ``folder``; returns the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (folder / "report.zip").write_bytes(zip_bytes)
    return folder