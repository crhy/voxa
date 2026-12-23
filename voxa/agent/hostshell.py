"""One shell on the host that stays open, so a command costs a millisecond or two and not ten (#226).

Inside Flatpak every program on the host was started through a new ``flatpak-spawn``: about 10 ms each, and "add milk to
my list" needs five. This keeps one ``flatpak-spawn --host sh`` and hands it one command at a time.
"""

from __future__ import annotations

import os
import selectors
import shlex
import subprocess
import threading
import time
import uuid

_LAUNCH = ["flatpak-spawn", "--host", "--directory=/", "--watch-bus", "sh"]


class HostGone(OSError, subprocess.SubprocessError):
    """The shell ended while a command ran: nobody knows how far the command came."""


class _NotStarted(Exception):
    """The shell had ended before it came to the command, so that another way may still run it."""


class HostShell:
    def __init__(self, launch: list[str] | None = None) -> None:
        self._launch = launch or _LAUNCH
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None

    def run(self, command: list[str], stdin: str | None, timeout: float) -> subprocess.CompletedProcess[str] | None:
        """The finished command, or None when it was not started here (the shell is busy, has ended or does not start).

        Once it was started it is never started again: a second "type this" would type it twice.
        """
        if "\0" in "".join((*command, stdin or "")) or not self._lock.acquire(blocking=False):
            return None
        try:
            proc = self._ready()
            return None if proc is None else self._hand_over(proc, command, stdin, timeout)
        finally:
            self._lock.release()

    def _ready(self) -> subprocess.Popen[bytes] | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        try:
            self._proc = subprocess.Popen(self._launch, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603 - a fixed command
        except OSError:
            return None
        return self._proc

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        proc.wait()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            pipe.close()

    def _hand_over(self, proc: subprocess.Popen[bytes], command: list[str], stdin: str | None, timeout: float) -> subprocess.CompletedProcess[str] | None:
        mark = uuid.uuid4().hex
        begin, end = f"begin-{mark}\n", f"\nend-{mark}"
        # exec: always the program itself, never a word of the shell with the same name.
        feed, no_input = ("", " </dev/null") if stdin is None else (f"printf %s {shlex.quote(stdin)} | ", "")
        script = f"printf '{begin}'; printf '{begin}' >&2\n{feed}( exec {shlex.join(command)} ){no_input}\nprintf '{end} %d\n' $?\nprintf '{end}\n' >&2\n"
        deadline = time.monotonic() + timeout
        try:
            out, err = self._talk(proc, script.encode(), begin.encode(), end.encode(), deadline)
        except TimeoutError:
            self.close()
            raise subprocess.TimeoutExpired(command, timeout) from None
        except _NotStarted:
            self.close()
            return None
        except OSError as exc:
            self.close()
            raise HostGone(f"the shell on the host ended during {command[0]}") from exc
        output, _, code = out.partition(begin.encode())[2].rpartition(end.encode())
        return subprocess.CompletedProcess(command, int(code), _text(output), _text(err.partition(begin.encode())[2].rpartition(end.encode())[0]))

    @staticmethod
    def _talk(proc: subprocess.Popen[bytes], script: bytes, begin: bytes, end: bytes, deadline: float) -> tuple[bytes, bytes]:
        """Write the script and read both answers up to their last line, whichever is ready first.

        The script first prints ``begin``. Without that line the shell never came to the command, and what stands
        before it was said by a child that an earlier command left behind.
        """
        out, err = proc.stdout.fileno(), proc.stderr.fileno()
        got = {out: bytearray(), err: bytearray()}
        waiting = memoryview(script)
        os.set_blocking(proc.stdin.fileno(), False)
        with selectors.DefaultSelector() as ready:
            ready.register(proc.stdin, selectors.EVENT_WRITE)
            ready.register(out, selectors.EVENT_READ)
            ready.register(err, selectors.EVENT_READ)
            open_ends = {out, err}
            while open_ends:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                for key, _events in ready.select(left):
                    if key.fileobj is proc.stdin:
                        try:
                            waiting = waiting[os.write(proc.stdin.fileno(), waiting[:65536]):]
                        except BrokenPipeError:
                            waiting = waiting[:0]  # it has ended: what it still said tells how far it came
                        if not waiting:
                            ready.unregister(proc.stdin)
                        continue
                    piece = os.read(key.fd, 65536)
                    if not piece:
                        ready.unregister(key.fd)
                        if key.fd == out or out not in open_ends:  # all it ever said has been read
                            raise BrokenPipeError if begin in got[out] else _NotStarted
                        continue
                    data = got[key.fd]
                    data += piece
                    if data.endswith(b"\n") and end in data[-(len(end) + 16):]:
                        open_ends.discard(key.fd)
        return bytes(got[out]), bytes(got[err])


def _text(data: bytes) -> str:
    return data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
