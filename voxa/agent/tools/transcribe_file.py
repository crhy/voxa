"""The transcribe_file voice tool: long recordings streamed, cancelled and saved safely (#195).

A recording is decoded by ffmpeg in bounded chunks, each chunk goes to the local
Whisper model on its own, and the text waits in a private temporary file beside
the recording. Only a complete decode is published, under a name nothing else
has taken. A cancellation stops the decoder itself; a failure keeps what was
transcribed so it can be offered as an incomplete result.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections.abc import Callable

from voxa import simulation
from voxa.agent.filematch import best_match
from voxa.agent.host import host_command
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import filemanage
from voxa.agent.transcribe_file import (
    AUDIO_EXTENSIONS,
    CHUNK_BYTES,
    _stem,
    elapsed_phrase,
    output_path,
    seconds_of,
    spoken_done,
    tidy,
)

log = logging.getLogger(__name__)

transcriber: Callable[[bytes], str] | None = None  # set by the window to the loaded Whisper model; None means "not ready"
on_progress: Callable[[float | None, str], None] | None = None  # set by the window: (fraction or None, detail) while running (#195)

#: Long recordings take hours; the registry's default 15 s would abandon them (#195).
TRANSCRIBE_TIMEOUT = 6 * 60 * 60.0

_PUBLISH = (
    'tmp="$1"; stem="$2"; i=1; '
    'while [ "$i" -le 99 ]; do '
    'if [ "$i" -eq 1 ]; then out="$stem.txt"; else out="$stem ($i).txt"; fi; '
    'if ( set -C; cat "$tmp" > "$out" ); then printf "%s" "$out"; exit 0; fi; '
    'i=$((i+1)); '
    'done; '
    'printf "no free name for %s" "$stem" >&2; exit 1'
)

_KEEP_PHRASE = "Say \u201ckep what you have\u201d to keep it marked incomplete."


class _Job:
    """One transcription in flight: how to cancel it, how far it has got, where its text waits."""

    def __init__(self, source: str, model: Callable[[bytes], str]) -> None:
        self.source = source
        self.model: Callable[[bytes], str] | None = model
        self.cancel = threading.Event()
        self.duration: float | None = None
        self.decoded = 0
        self.texts: list[str] = []
        self.temp = ""
        self.proc: subprocess.Popen[bytes] | None = None

    def stopped(self) -> bool:
        return self.cancel.is_set()

    def gone(self) -> float:
        return seconds_of(self.decoded)


_ACTIVE: list[_Job] = []
_PARTIAL: _Job | None = None


def _run(command: list[str], stdin: str | None = None, check: bool = True, timeout: float = 6) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, stdin=stdin, timeout=timeout, check=check)


def _locate(name: str, folder: str) -> str | None:
    if folder:
        path = filemanage._folder(folder)
        if path is None:
            return None
        match = best_match(name, filemanage._names(path))
        return os.path.join(path, match) if match is not None else None
    for spoken in ("desktop", "documents", "downloads"):
        path = filemanage._folder(spoken)
        if path is None:
            continue
        match = best_match(name, filemanage._names(path))
        if match is not None:
            return os.path.join(path, match)
    return None


def _decode_command(source: str) -> list[str]:
    return ["ffmpeg", "-v", "error", "-i", source, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]


def _duration(source: str) -> float | None:
    """The recording's length in seconds, or None when it cannot be known."""
    done = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", source],
        check=False,
        timeout=10,
    )
    try:
        return float(done.stdout.strip())
    except ValueError:
        return None


def _drain_stderr(pipe) -> Callable[[], str]:
    """Read a decoder's errors in the background so they never fill the pipe, keeping the last lines."""
    tail = bytearray()
    limit = 4096

    def reader() -> None:
        try:
            while True:
                piece = pipe.read(65536)
                if not piece:
                    break
                tail.extend(piece)
                if len(tail) > limit:
                    del tail[:-limit]
        except Exception:  # noqa: BLE001 - the pipe is closed under the reader when the job ends
            pass

    threading.Thread(target=reader, name="transcribe-stderr", daemon=True).start()
    return lambda: bytes(tail).decode(errors="replace").strip()


def _reap(job: _Job) -> None:
    """End the decoder and close its pipes, whatever state it is in.

    The pipes close first: a decoder stopped mid-recording is blocked writing to a
    full pipe, and such a decoder ignores SIGTERM (only kill lands). With its read
    end gone its next write fails and it leaves on its own.
    """
    proc = job.proc
    job.proc = None
    if proc is None:
        return
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _make_temp(folder: str) -> str:
    done = _run(["sh", "-c", 'mktemp "$1"', "sh", os.path.join(folder, ".transcribe-XXXXXX")], check=True)
    return done.stdout.strip()


def _write_temp(temp: str, text: str) -> None:
    _run(["sh", "-c", 'cat > "$1"', "sh", temp], stdin=text, check=True)


def _publish(temp: str, source: str) -> str:
    """Move the finished text next to the recording under a name nothing else has taken."""
    folder = os.path.dirname(source)
    stem = os.path.splitext(os.path.basename(source))[0]
    done = _run(["sh", "-c", _PUBLISH, "sh", temp, os.path.join(folder, stem) if folder else stem], check=True)
    return done.stdout.strip()


def _drop(temp: str) -> None:
    if not temp:
        return
    try:
        _run(["sh", "-c", 'rm -f "$1"', "sh", temp], check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def _drop_partial() -> None:
    """Clear the partial on offer when a new transcription starts."""
    global _PARTIAL
    old = _PARTIAL
    _PARTIAL = None
    if old is not None:
        _drop(old.temp)


def _keep_partial(job: _Job) -> None:
    """Let a failed job's text wait to be kept, and remember it as the one on offer."""
    try:
        _write_temp(job.temp, tidy(job.texts))
    except (OSError, subprocess.SubprocessError):
        _drop(job.temp)
        job.temp = ""
        return
    global _PARTIAL
    _PARTIAL = job


def _report(job: _Job) -> None:
    """Tell the window how far the transcription has got: elapsed audio, and percent when the length is known."""
    if on_progress is None:
        return
    gone = job.gone()
    if job.duration:
        fraction = min(1.0, gone / job.duration)
        on_progress(fraction, f"{int(fraction * 100)}% — {elapsed_phrase(gone)} of {elapsed_phrase(job.duration)}")
    else:
        on_progress(None, f"{elapsed_phrase(gone)} transcribed")


def cancel_active() -> int:
    """Stop every transcription in flight and return how many were running. Nothing else is touched."""
    running = [job for job in _ACTIVE if not job.stopped()]
    for job in running:
        job.cancel.set()
    return len(running)


def _transcribe_handler(args: dict[str, str]) -> ToolResult:
    name = args["name"]
    job: _Job | None = None
    try:
        source = _locate(name, args.get("folder", ""))
        if source is None:
            return ToolResult.failure(f"I can't find a recording called {name}.")
        if os.path.splitext(source)[1].lower() not in AUDIO_EXTENSIONS:
            return ToolResult.failure("That is not a recording I can transcribe.")
        model = transcriber
        if model is None:
            return ToolResult.failure("My hearing model is still loading.")
        if simulation.actions_simulated():
            return ToolResult.success(spoken_done(source, 0, os.path.basename(output_path(source))))
        job = _Job(source, model)
        _ACTIVE.append(job)
        _drop_partial()
        job.duration = _duration(source)
        job.temp = _make_temp(os.path.dirname(source) or ".")
        job.proc = subprocess.Popen(host_command(_decode_command(source)), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        errors = _drain_stderr(job.proc.stderr)
        try:
            while not job.stopped():
                chunk = job.proc.stdout.read(CHUNK_BYTES)
                if not chunk:
                    break
                try:
                    job.texts.append(model(chunk))
                except Exception:
                    _keep_partial(job)
                    return ToolResult.failure(f"The transcription model failed after {elapsed_phrase(job.gone())}. {_KEEP_PHRASE}")
                job.decoded += len(chunk)
                _report(job)
            code = -1 if job.stopped() else job.proc.wait(timeout=300)
        finally:
            _reap(job)
        if job.stopped():
            _keep_partial(job)
            return ToolResult.failure(f"I stopped {_stem(source)} after {elapsed_phrase(job.gone())}. {_KEEP_PHRASE}")
        if code != 0:
            _keep_partial(job)
            return ToolResult.failure(
                f"The recording cut off after {elapsed_phrase(job.gone())}. {_KEEP_PHRASE}",
                detail=errors(),
            )
        if not job.texts:
            _drop(job.temp)
            job.temp = ""
            return ToolResult.failure("I could not read any sound from that file.")
        text = tidy(job.texts)
        _write_temp(job.temp, text)
        saved = _publish(job.temp, source)
        _drop(job.temp)
        job.temp = ""
        return ToolResult.success(spoken_done(source, len(text.split()), os.path.basename(saved)))
    except (OSError, subprocess.SubprocessError) as error:
        if job is not None:
            _drop(job.temp)
        return ToolResult.failure(f"That did not work: {filemanage._error_text(error)}")
    finally:
        if job is not None:
            if job in _ACTIVE:
                _ACTIVE.remove(job)
            job.model = None


def _cancel_transcription_handler(args: dict[str, str]) -> ToolResult:
    if cancel_active():
        return ToolResult.success("I stopped the transcription.")
    return ToolResult.failure("There is no transcription running.")


def _keep_partial_handler(args: dict[str, str]) -> ToolResult:
    global _PARTIAL
    job = _PARTIAL
    if job is None or not job.texts:
        return ToolResult.failure("There is no partial transcription to keep.")
    _PARTIAL = None
    try:
        _write_temp(job.temp, "[Incomplete - the transcription stopped early]\n" + tidy(job.texts))
        saved = _publish(job.temp, job.source)
    except (OSError, subprocess.SubprocessError) as error:
        return ToolResult.failure(f"That did not work: {filemanage._error_text(error)}")
    _drop(job.temp)
    job.temp = ""
    return ToolResult.success(f"I kept the partial transcription as {os.path.basename(saved)}.")


def transcribe_file_tools() -> list[Tool]:
    return [
        Tool(
            name="transcribe_file",
            description="Transcribe an audio or video recording into a text file next to it, using the Whisper model.",
            parameters={"name": "the recording to transcribe", "folder": "which folder it is in"},
            risk=RiskLevel.REVERSIBLE,
            handler=_transcribe_handler,
            required=("name",),
            timeout_seconds=TRANSCRIBE_TIMEOUT,
        ),
        Tool(
            name="cancel_transcription",
            description="Stop the transcription that is running now, keeping what was done so far to offer.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_cancel_transcription_handler,
            timeout_seconds=10.0,
        ),
        Tool(
            name="keep_partial_transcript",
            description="Keep the partial text of a failed transcription as a file marked incomplete.",
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_keep_partial_handler,
            timeout_seconds=30.0,
        ),
    ]