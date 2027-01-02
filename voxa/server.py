from __future__ import annotations

import contextlib
import http.client
import json
import logging
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from . import engine, hardware, smallbrain
from .config import Settings, gpu_choice_index, normalize_gpu_choice
from .installer import is_flatpak, ollama_program_for
from .ollama import open_url

log = logging.getLogger(__name__)

SERVER_IDLE = "IDLE"
SERVER_STARTING = "STARTING"
SERVER_READY = "READY"
SERVER_UNAVAILABLE = "UNAVAILABLE"
SERVER_FAILED = "FAILED"
MAX_LOG_BYTES = 64 * 1024

# Task vxr2 (crhy/voxa#9): an engine already listening on a managed port has to
# be on the card the Preferences row chose, not the card it happened to be
# started with - a login script without CUDA_VISIBLE_DEVICES puts Ollama on
# CUDA0, the first card, whatever was chosen. Nothing outside Voxa starts her
# engines now, but one that is found running is measured before it is used: the
# process holding the port, its environment, and the card the machine says it is
# on. Every probe below is best effort and answers None when it cannot read,
# because a process Voxa cannot place is a process she must leave alone.
_LISTEN_STATE = "0A"
_STOP_GRACE_SECONDS = 3.0


def _listening_pid(port: int) -> int | None:
    """The process listening on a local TCP port, read straight from /proc.

    The net tables list the listening sockets and the inode each one has, and a
    process's file descriptors name the same inodes, so the two are joined to
    find the holder. None when nothing listens or /proc cannot be read.
    """
    inodes: set[str] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(table).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            fields = line.split()
            if len(fields) < 10 or fields[3] != _LISTEN_STATE:
                continue
            _, _, hex_port = fields[1].partition(":")
            try:
                if int(hex_port, 16) == port:
                    inodes.add(fields[9])
            except ValueError:
                continue
    if not inodes:
        return None
    for entry in _proc_entries():
        try:
            descriptors = list((entry / "fd").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                link = os.readlink(descriptor)
            except OSError:
                continue
            if link.startswith("socket:[") and link[8:-1] in inodes:
                try:
                    return int(entry.name)
                except ValueError:
                    return None
    return None


def _proc_entries() -> list[Path]:
    try:
        return [entry for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    except OSError:
        return []


def _process_uid(pid: int) -> int | None:
    """Who owns a process, or None when /proc will not say."""
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def _process_env(pid: int) -> dict[str, str]:
    """The environment a process was started with, empty when it cannot be read."""
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return {}
    env: dict[str, str] = {}
    for item in raw.split(b"\0"):
        name, separator, value = item.partition(b"=")
        if separator:
            env[name.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return env


def _process_command(pid: int) -> list[str]:
    """The command line a process was started with, empty when it cannot be read."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _named_card_index(command: list[str]) -> int | None:
    """The card index a command names with --main-gpu or --device, if it names one.

    llama.cpp is told its card on the command line, so a running engine can be
    placed by reading the flags it was started with.
    """
    for position, item in enumerate(command):
        if item == "--main-gpu" and position + 1 < len(command):
            text = command[position + 1]
        elif item.startswith("--device="):
            text = item.partition("=")[2]
        elif item == "--device" and position + 1 < len(command):
            text = command[position + 1]
        else:
            continue
        # "--device cuda" names a backend, not a card: keep looking for the flag
        # that does name one ("--main-gpu", or "--device cuda:1").
        _, _, tail = text.rpartition(":")
        if tail.isdigit():
            return int(tail)
    return None


def _spaced_sampling_flags(model: str) -> list[str]:
    """The llama-server flags that make the Spaced brain sample exactly like the
    Ollama model created from the same vendored Modelfile (task vdict0): the
    Modelfile's temperature and top-p, read from the one source of truth. The
    context is already the engine's -c 8192 (= num_ctx) and num_predict is
    per-request, so only these two complete the parity. Empty for any other
    brain: those keep llama.cpp's own sampling defaults."""
    if model not in (
        str(smallbrain.path_for(smallbrain.DEFAULT_BRAIN)),
        str(smallbrain.path_for(smallbrain.SPACED_BRAIN)),
    ):
        return []
    parameters = smallbrain.spaced_parameters()
    return ["--temp", str(parameters["temperature"]), "--top-p", str(parameters["top_p"])]


def _process_gone(pid: int) -> bool:
    """Whether a process is gone: no /proc entry, or only a zombie left behind.

    A killed process keeps its /proc entry until its parent reaps it, so waiting
    for the entry to disappear would wait for somebody else's cleanup.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    _, _, rest = stat.rpartition(")")
    state = rest.split()
    return bool(state) and state[0] == "Z"


def _stop_foreign_process(pid: int) -> bool:
    """Ask one of Voxa's own stray processes to leave, then take it by force.

    SIGTERM first, because Ollama frees its card on the way out, and SIGKILL a
    second later for the one that does not. Returns whether the process is gone,
    so the caller can say plainly when the move did not happen.
    """
    for handler, grace in ((signal.SIGTERM, _STOP_GRACE_SECONDS), (signal.SIGKILL, 1.0)):
        try:
            os.kill(pid, handler)
        except OSError:
            return _process_gone(pid)
        deadline = time.monotonic() + grace
        while not _process_gone(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        if _process_gone(pid):
            return True
    return _process_gone(pid)


@dataclass(slots=True)
class BackendHealth:
    status: str = SERVER_IDLE
    kind: str = ""
    owned: bool = False
    ready: bool = False
    log_path: Path | None = None
    last_error: str = ""


class AiServerManager:
    """Starts a local AI server only when Voxa needs one, and stops only its own process."""

    def __init__(
        self,
        settings: Settings,
        *,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
        is_reachable: Callable[[str], bool] | None = None,
        flatpak: Callable[[], bool] | None = None,
        log_dir: Path | None = None,
        ollama_lookup: Callable[[], str] | None = None,
        port_pid: Callable[[int], int | None] = _listening_pid,
        process_uid: Callable[[int], int | None] = _process_uid,
        process_env: Callable[[int], dict[str, str]] = _process_env,
        process_command: Callable[[int], list[str]] = _process_command,
        gpu_index_of_pid: Callable[[int], int | None] = hardware.compute_app_gpu_index,
        stop_foreign: Callable[[int], bool] = _stop_foreign_process,
    ) -> None:
        self.settings = settings
        self._popen = popen
        self._is_reachable = is_reachable or self._default_is_reachable
        self._port_pid = port_pid
        self._process_uid = process_uid
        self._process_env = process_env
        self._process_command = process_command
        self._gpu_index_of_pid = gpu_index_of_pid
        self._stop_foreign = stop_foreign
        self._flatpak = flatpak() if flatpak is not None else is_flatpak()
        # vx23b: host `ollama` on PATH first, else the one Voxa installed by
        # absolute path (voxa/installer.py ollama_program). Task vdict11 (#185):
        # a pin from the update flow's choice (b) wins over both, so the binary
        # the update installed and verified is the one that runs after a restart.
        self._ollama_lookup = ollama_lookup or (lambda: ollama_program_for(self.settings))
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._log_path: Path | None = None
        self._log_buffer = bytearray()
        self._log_thread: threading.Thread | None = None
        # Which engine Voxa started, so a backend switched under a running engine
        # still unloads the right one before it is stopped (task vxr2 step 5).
        self._owned_backend = ""
        self._health = BackendHealth()
        # Task vaudit01 (audit A01): one lifecycle owner. Every start/stop claims
        # a generation under the lock; only the newest claim may spawn or publish
        # health, so a stop during a probe cancels the start that was still
        # running, and a stale stop or recovery cannot overwrite a newer engine's
        # state. The lock is never held across a probe, a wait or a hardware
        # read, so health readers and GTK never block on the slow work.
        self._generation = 0

    def _begin_lifecycle(self) -> int:
        """Claim the lifecycle and return this operation's generation.

        A later claim supersedes an earlier one: the start that is still probing
        when a stop claims finds its generation stale and never spawns.
        """
        with self._lock:
            self._generation += 1
            return self._generation

    def _publish_locked(self, generation: int, status: str, *, ready: bool, error: str = "") -> None:
        """Publish health only while this operation still owns the lifecycle.

        A stale operation (superseded by a newer start or stop) leaves the newer
        generation's health and ownership alone.
        """
        if generation != self._generation:
            return
        self._set_health_locked(status, ready=ready, error=error)

    def start(self) -> bool:
        generation = self._begin_lifecycle()
        target = self._target()
        if target is None:
            with self._lock:
                self._publish_locked(
                    generation, SERVER_FAILED, ready=False, error="AI server address is not configured."
                )
            return False

        host, port, url = target
        old_thread: threading.Thread | None = None
        with self._lock:
            if not self._is_loopback_host(host):
                self._publish_locked(
                    generation,
                    SERVER_UNAVAILABLE,
                    ready=False,
                    error="Voxa can only start managed AI servers on loopback addresses.",
                )
                return False

            if self._process is not None:
                if self._process.poll() is None:
                    self._publish_locked(generation, SERVER_STARTING, ready=False)
                    return True
                self._process = None
                old_thread, self._log_thread = self._log_thread, None

        if old_thread is not None:
            old_thread.join(timeout=1.0)

        try:
            reachable = bool(self._is_reachable(url))
        except Exception:  # noqa: BLE001 - a broken reachability probe must not start a server blindly
            log.exception("could not check whether the AI server is already running")
            reachable = False

        # Task vxr2: an engine found listening has to be on the card that was
        # chosen. Placing it and stopping it takes seconds, so it happens outside
        # the lock: the UI must stay able to read the health while the brain moves.
        stray = self._stray_engine_pid(host, port) if reachable and self._managed_backend() else None
        if stray is not None:
            if not self._stop_foreign(stray):
                log.warning("could not stop the AI server on port %s (pid %s)", port, stray)
                with self._lock:
                    self._publish_locked(generation, SERVER_UNAVAILABLE, ready=False, error=self._card_message())
                return False
            self._wait_for_port_free(url)

        with self._lock:
            if generation != self._generation:
                # Superseded while the probe and the stray engine moved: a stop
                # or a newer start owns the lifecycle now, so this start must not
                # spawn late after it returned.
                return False
            if reachable and stray is None:
                self._publish_locked(generation, SERVER_READY, ready=True)
                return False

        # Building the command reads the machine's cards (a hardware probe), so
        # it stays outside the lock: health readers never wait on it.
        command, env_overrides = self._command(host, port)
        if command is None:
            log.warning("cannot start the selected AI server")
            with self._lock:
                self._publish_locked(
                    generation,
                    SERVER_FAILED,
                    ready=False,
                    error="The selected AI server needs a model path.",
                )
            return False

        with self._lock:
            if generation != self._generation:
                # Superseded while the command was built: never spawn late.
                return False
            try:
                sink = self._open_log_sink_locked()
                process_env = {**os.environ, **env_overrides} if env_overrides is not None else None
                self._process = self._popen(
                    command,
                    env=process_env,
                    stdout=sink,
                    stderr=subprocess.STDOUT if sink is subprocess.PIPE else sink,
                )
                self._owned_backend = self.settings.ai_backend
                if sink is subprocess.PIPE:
                    self._start_log_drain_locked(self._process)
            except Exception:  # noqa: BLE001 - startup is best-effort; assistant activation must continue
                log.exception("could not start the AI server")
                self._process = None
                self._owned_backend = ""
                self._publish_locked(
                    generation,
                    SERVER_FAILED,
                    ready=False,
                    error="Could not start the AI server. Check the backend settings and server log.",
                )
                return False

            self._publish_locked(generation, SERVER_STARTING, ready=False)
            return True

    def stop(self) -> bool:
        generation = self._begin_lifecycle()
        with self._lock:
            if generation != self._generation:
                # A newer lifecycle operation claimed while this stop was
                # entering: it owns the engine now, so this stop takes nothing,
                # kills nothing and publishes nothing.
                return False
            process = self._process
            log_thread = self._log_thread
            # The engine Voxa started, not the backend in force now: a switch made
            # while it runs must still unload that engine's model, or two brains
            # stay loaded and the card keeps what it should have freed.
            owned = self._owned_backend or self.settings.ai_backend
            # This stop still owns the lifecycle, so the handle it takes is the
            # one it clears: a newer start cannot have spawned between the claim
            # and here without making this stop stale above.
            self._process = None
            self._owned_backend = ""
            self._log_thread = None
            if process is None:
                self._publish_locked(generation, SERVER_IDLE, ready=False)
                return False

        was_running = process.poll() is None
        if was_running:
            if owned == "ollama":
                self._unload_ollama_model(owned)
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:  # noqa: BLE001 - OFFLINE must still clear its owned process handle
                with contextlib.suppress(Exception):
                    process.kill()
                with contextlib.suppress(Exception):
                    process.wait(timeout=1)
        if log_thread is not None:
            log_thread.join(timeout=1.0)
        with self._lock:
            # Guarded: a start that claimed during the terminate/wait owns the
            # health now, and this stale stop must not overwrite it with IDLE.
            self._publish_locked(generation, SERVER_IDLE, ready=False)
        return was_running

    def restart(self) -> bool:
        self.stop()
        return self.start()

    def recover_from_memory_error(self, timeout: float = 20.0, cancelled: Callable[[], bool] | None = None) -> str:
        """Move the brain off a card that is full, and say plainly what happened.

        An out-of-memory answer means the engine is holding a card with no room
        left - usually one the choice never named, because it was started by
        something else. The engine on the port is stopped and started again on
        the chosen card through the same command; an engine Voxa does not own is
        left alone, because a server that is not hers is not hers to stop.
        Returns the sentence to say aloud and show, or "" when there is nothing
        she can move.
        """
        # Recovery does not claim the lifecycle while it looks: only its start()
        # does. It reads the generation here so a newer operation that claimed
        # during the move (a stop, a newer start) leaves this recovery without
        # a resurrected engine.
        if cancelled is not None and cancelled():
            return ""
        with self._lock:
            generation = self._generation
        target = self._target()
        if target is None:
            return ""
        host, port, url = target
        pid = self._stray_engine_pid(host, port)
        if pid is None:
            return ""
        old = self._running_card(pid)
        if not self._stop_foreign(pid):
            log.warning("could not stop the AI server on port %s (pid %s)", port, pid)
            return ""
        self._wait_for_port_free(url, timeout, cancelled)
        with self._lock:
            superseded = generation != self._generation
        if superseded:
            return ""
        if cancelled is not None and cancelled():
            return ""
        self.start()
        return self._memory_message(old, self._preferred_card())

    def gave_up(self) -> bool:
        """Whether the last start failed for good: nothing to run, or the program has ended again."""
        with self._lock:
            if self._process is not None:
                return self._process.poll() is not None
            return self._health.status in {SERVER_FAILED, SERVER_UNAVAILABLE}

    def health(self) -> BackendHealth:
        with self._lock:
            return replace(self._health)

    def server_log_tail(self, max_bytes: int = 4096, max_lines: int = 20) -> str:
        if max_bytes <= 0 or max_lines <= 0:
            return ""
        with self._lock:
            data = bytes(self._log_buffer[-max_bytes:])
        return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-max_lines:])

    def wait_until_ready(
        self,
        timeout: float = 5.0,
        interval: float = 0.25,
        cancelled: Callable[[], bool] | None = None,
    ) -> bool:
        target = self._target()
        if target is None:
            return False

        _, _, url = target
        deadline = time.monotonic() + max(timeout, 0.0)
        # This wait publishes health for the lifecycle generation it observed;
        # a stop or a newer start that claims during the wait leaves its
        # publications alone (task vaudit01, audit A01).
        with self._lock:
            generation = self._generation

        while True:
            if cancelled is not None and cancelled():
                return False
            with self._lock:
                process = self._process

            running = process is not None and process.poll() is None
            try:
                reachable = bool(self._is_reachable(url))
            except Exception:  # noqa: BLE001 - readiness is best-effort; OFFLINE can still recover later
                log.exception("could not check whether the AI server is ready")
                reachable = False

            if cancelled is not None and cancelled():
                return False
            if reachable:
                with self._lock:
                    if generation != self._generation:
                        return False
                    self._set_health_locked(SERVER_READY, ready=True)
                return True

            if process is not None and not running:
                tail = self.server_log_tail(max_bytes=2048, max_lines=8)
                detail = self._missing_piece(process.poll()) or (
                    f"The AI server exited with code {process.poll()} before becoming ready."
                )
                if tail:
                    detail = f"{detail}\n{tail}"
                with self._lock:
                    if generation != self._generation:
                        return False
                    self._set_health_locked(SERVER_FAILED, ready=False, error=detail)
                return False

            if timeout <= 0 or time.monotonic() >= deadline:
                break
            time.sleep(max(interval, 0.0))

        with self._lock:
            if cancelled is not None and cancelled():
                return False
            if generation != self._generation:
                return False
            self._set_health_locked(
                SERVER_UNAVAILABLE,
                ready=False,
                error="The AI server did not become ready. Check the backend settings and server log.",
            )
        return False

    def _missing_piece(self, exit_code: int | None) -> str:
        """What is not installed yet, in plain words, when that is why the server stopped."""
        if self.settings.ai_backend == "ollama" and exit_code == 127:  # the shell's "no such program"
            return "Ollama is not installed on this computer. You can install it in Preferences."
        model = self.settings.llamacpp_model
        if self.settings.ai_backend == "llamacpp" and exit_code and model and not Path(model).is_file():
            return "Voxa's brain is not downloaded yet. You can download it in Preferences."
        return ""

    def _target(self, backend: str | None = None) -> tuple[str, int, str] | None:
        if (backend or self.settings.ai_backend) == "ollama":
            url = self.settings.ollama_url
            default_port = 11434
        else:
            url = self.settings.llamacpp_url
            default_port = 8781

        try:
            parsed = urllib.parse.urlsplit(url)
        except ValueError:
            return None

        host = parsed.hostname or ""
        if not host:
            return None

        port = parsed.port or default_port
        scheme = parsed.scheme or "http"
        return host, port, f"{scheme}://{self._host_port(host, port)}"

    def _command(self, host: str, port: int) -> tuple[list[str], dict[str, str] | None]:
        device, reason = self._brain_choice()
        log.info("Voxa's AI brain device: %s (%s)", device, reason)
        if self.settings.ai_backend == "ollama":
            listen_address = self._host_port(host, port)
            env_overrides: dict[str, str] = {"OLLAMA_HOST": listen_address, **self._ollama_gpu_env(device)}
            if device == "auto":
                # No card chosen by voice (crhy/voxa#113): the Preferences row
                # choice (crhy/voxa#9) still steers Ollama.
                gpu_env = self._gpu_env()
                if gpu_env is not None:
                    env_overrides.update(gpu_env)
                elif normalize_gpu_choice(self.settings.gpu_choice) == "auto":
                    # Task vx06: "auto" sent nothing, so the host Ollama tried to
                    # fit the small brain across every card at once. Hand it the
                    # card with the most free VRAM when a small brain fits there;
                    # when the cards are read but cannot hold it, keep task vx04's
                    # CPU path (no GPU layers). No readable card at all changes
                    # nothing, exactly as before. Task vdict6 (crhy/voxa#188):
                    # the card handed over is an NVIDIA one and the number is
                    # its CUDA ordinal - the mixed listing's position is not a
                    # number CUDA has, and on the field laptop the old code
                    # pointed Ollama at the AMD iGPU's place in the list.
                    cards = hardware.detect_gpu_devices()
                    if cards:
                        picked = hardware.cuda_card_with_most_free_vram(cards)
                        if picked is not None and hardware.small_brain_on_gpu(
                            hardware.SMALL_BRAIN_DEFAULT_BYTES, hardware.free_gpu_vram_bytes(cards)
                        ):
                            env_overrides["CUDA_VISIBLE_DEVICES"] = str(picked[0])
                            # nvidia-smi numbers cards by PCI bus; CUDA, unless told, fastest first.
                            env_overrides["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                        else:
                            env_overrides["OLLAMA_NUM_GPU"] = "0"
            command = [self._ollama_lookup(), "serve"]
            if self._flatpak:
                command = self._host_command(command, env_overrides)
            return command, env_overrides

        model = self.settings.llamacpp_model
        if not model:
            return None, None

        # vdict0: the Spaced brain samples like the Ollama model built from the
        # same Modelfile — temperature and top-p as server flags, whatever the
        # card decision below says.
        sampling = _spaced_sampling_flags(model)

        # Task vx04: decide before llama.cpp starts fitting layers. With the
        # cards full of another workload, the GGUF brain runs on the CPU. A
        # brain that is not on disk yet has no measured size and keeps today's
        # default (task vx06: with no size there is nothing to steer either).
        size = self._small_brain_size(model)
        offload = size is None or hardware.small_brain_on_gpu(size, hardware.free_gpu_vram_bytes())

        choice = normalize_gpu_choice(self.settings.gpu_choice)
        env_overrides = self._gpu_env(card_named_in_command=True)
        if choice == "auto" and offload and size is not None:
            # Task vx06: same as Ollama - "auto" left llama.cpp to its own pick,
            # which fit layers across the wrong card. With the size measured and
            # room on one card, point llama.cpp at it with CUDA_VISIBLE_DEVICES
            # (the card is not named with --device in "auto", so renumbering the
            # view is safe). When no card has room, offload is False and the
            # layers come off below (-ngl 0): vx04's CPU path, no card variable.
            # Task vdict6 (crhy/voxa#188): the card is an NVIDIA one and the
            # number its CUDA ordinal - the mixed listing's position is not.
            picked = hardware.cuda_card_with_most_free_vram()
            if picked is not None:
                env_overrides = {"CUDA_VISIBLE_DEVICES": str(picked[0]), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

        bundled = engine.bundled_server()
        if bundled is not None:
            command = engine.server_command(
                model, host, port, server=bundled, gpu_choice=choice, device=device, offload=offload
            )
            return command + sampling, env_overrides

        command = ["llama-server", "--model", model, "--host", host, "--port", str(port)]
        if not offload:
            command += ["-ngl", "0"]
        flags = engine.device_flags(device)
        if flags:
            command += flags
        else:
            index = gpu_choice_index(choice)
            if index is not None:
                command += ["--device", f"cuda:{index}"]
        command += sampling
        if self._flatpak:
            command = self._host_command(command, env_overrides)
        return command, env_overrides

    def _gpu_env(self, *, card_named_in_command: bool = False) -> dict[str, str] | None:
        """The environment matching the saved graphics card choice.

        "auto" sends nothing, so the backend keeps its own pick; "cpu" hides every
        card with an empty ``CUDA_VISIBLE_DEVICES``; a chosen card passes its index.

        llama.cpp is the exception (``card_named_in_command``): it is told the card
        with ``--device cuda:<index>``, and ``CUDA_VISIBLE_DEVICES`` renumbers the
        cards a process can see, so sending both would make ``cuda:<index>`` name
        the wrong card or no card at all.
        """
        choice = normalize_gpu_choice(self.settings.gpu_choice)
        if choice == "auto":
            return None
        if choice == "cpu":
            return {"CUDA_VISIBLE_DEVICES": ""}
        return None if card_named_in_command else {"CUDA_VISIBLE_DEVICES": str(gpu_choice_index(choice))}

    @staticmethod
    def _host_command(command: list[str], env_overrides: dict[str, str] | None) -> list[str]:
        """Run ``command`` on the host from inside the Flatpak.

        ``flatpak-spawn --host`` starts the host program with the host's own
        environment, so the variables Voxa would pass through Popen have to be
        named on the command line with ``env`` as well, or the card choice
        never reaches the server.
        """
        prefix = ["flatpak-spawn", "--host", "--directory=/", "--watch-bus"]
        if env_overrides:
            assignments = [f"{name}={value}" for name, value in env_overrides.items()]
            return [*prefix, "env", *assignments, *command]
        return [*prefix, *command]

    def _brain_choice(self) -> tuple[str, str]:
        """The card Voxa's AI brain runs on, and the reason said about it.

        Resolved at launch rather than in the saved settings: the machine's
        cards are only known here, and a card saved last week that is not in
        this machine today falls back to the automatic choice instead of
        failing to start. ``reserved_gb`` is what the High face and Whisper
        keep for themselves, so the choice leaves room for them too.
        """
        return hardware.resolve_brain_device(
            self.settings.gpu_device,
            hardware.detect_gpu_devices(),
            reserved_gb=hardware.reserved_gpu_gb(self.settings.face_mode, True),
        )

    def _managed_backend(self) -> bool:
        """Whether Voxa starts and owns the engine for the backend in force.

        Strata is the user's own server on its own port: Voxa never starts it,
        never stops it, and never moves it (task vxr2).
        """
        return self.settings.ai_backend in ("ollama", "llamacpp")

    def _preferred_card(self) -> tuple[str, str] | None:
        """The card the saved choice asks for, as ("card"/"cpu", index); None for "auto".

        "auto" pins nothing, so an engine that is already listening is adopted
        instead of moved for a choice that was never made.
        """
        device, _reason = self._brain_choice()
        if device == "cpu":
            return ("cpu", "")
        parsed = hardware.parse_device_id(device)
        return None if parsed is None else ("card", str(parsed[1]))

    def _running_card(self, pid: int) -> tuple[str, str] | None:
        """The card a listening engine is really on, or None when it cannot be placed.

        Read from the process itself: the environment it was started with (the
        card Ollama is pinned by) and its command line (the card llama.cpp is
        told by). When neither names a card, the machine's own listing of which
        process holds which card is asked, so an engine started with nothing is
        still placed on the card it took.
        """
        env = self._process_env(pid)
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            return ("cpu", "") if not visible.strip() else ("card", visible.strip())
        if env.get("OLLAMA_NUM_GPU") == "0":
            return ("cpu", "")
        index = _named_card_index(self._process_command(pid))
        if index is not None:
            return ("card", str(index))
        mapped = self._gpu_index_of_pid(pid)
        return None if mapped is None else ("card", str(mapped))

    def _may_move(self, pid: int) -> bool:
        """Whether this process is Voxa's to stop: her own user, and not one she started.

        A pid whose owner cannot be read is not hers: an unknown process is
        adopted, never killed (task vxr2 step 6).
        """
        uid = self._process_uid(pid)
        if uid is None or uid != self._process_uid(os.getpid()):
            return False
        own = self._process
        return own is None or own.pid != pid

    def _stray_engine_pid(self, host: str, port: int) -> int | None:
        """A listening engine that is on a card other than the chosen one.

        None when nothing listens, when the engine is already on the chosen card,
        when its card cannot be read, or when the process is not Voxa's to move.
        """
        if not self._is_loopback_host(host):
            return None
        pid = self._port_pid(port)
        if pid is None or not self._may_move(pid):
            return None
        card = self._running_card(pid)
        wanted = self._preferred_card()
        if card is None or wanted is None or card == wanted:
            return None
        return pid

    def _wait_for_port_free(
        self, url: str, timeout: float = 10.0, cancelled: Callable[[], bool] | None = None
    ) -> None:
        """Wait for a stopped engine to give its port back, so the new one can bind it."""
        deadline = time.monotonic() + max(timeout, 0.0)
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                return
            try:
                if not self._is_reachable(url):
                    return
            except Exception:  # noqa: BLE001 - a broken probe must not stall the start
                log.exception("could not check whether the AI server port is free")
                return
            time.sleep(0.25)

    def _card_message(self) -> str:
        """What is said when the engine on the port could not be moved."""
        return "An AI server is running on another graphics card, and Voxa could not move it."

    def _place_phrase(self, card: tuple[str, str] | None) -> str:
        """One place the brain can run, in the words the notes use; "" when unknown."""
        if card is None:
            return ""
        kind, index = card
        if kind == "cpu":
            return hardware.card_label(None)
        # The index is a backend ordinal (task vdict6), which on a mixed
        # listing is not the card's position; find_card translates it back.
        device = hardware.find_card(hardware.detect_gpu_devices(), index)
        return hardware.card_label(device) if device is not None else f"GPU {index}"

    def _memory_message(self, old: tuple[str, str] | None, wanted: tuple[str, str] | None) -> str:
        """The plain sentence a full card forces: what ran out, and where the brain went."""
        source = self._place_phrase(old)
        destination = self._place_phrase(wanted)
        if not destination:
            return ""
        if not destination.startswith(("the ", "GPU ")):
            destination = f"the {destination}"
        if not source or source == "the processor":
            return f"The graphics card ran out of memory, so I moved my brain to {destination}."
        if source.startswith("GPU "):
            return f"{source} is full, so I moved my brain to {destination}."
        return f"The {source} is full, so I moved my brain to {destination}."

    @staticmethod
    def _small_brain_size(model: str) -> int | None:
        """The GGUF brain's size on disk, or None when it is not there yet.

        Task vx04 measured the offload decision against this size; task vx06
        reuses it as the gate for steering llama.cpp onto a card, so a brain
        that is still being downloaded (no size) keeps today's shape instead of
        being steered by a guess.
        """
        try:
            return Path(model).stat().st_size
        except OSError:
            return None

    @staticmethod
    def _ollama_gpu_env(device: str) -> dict[str, str]:
        """The environment that puts Ollama on the chosen card.

        "auto" sends nothing, so Ollama keeps its own pick; "cpu" asks for no
        GPU layers at all with ``OLLAMA_NUM_GPU=0``; a card id passes its
        index through ``CUDA_VISIBLE_DEVICES``, which is how Ollama selects a
        card. llama.cpp gets the same choice as ``--device``/``--main-gpu``
        flags instead: ``CUDA_VISIBLE_DEVICES`` renumbers the cards a process
        can see, so sending both would make the index name the wrong card.
        """
        if device == "cpu":
            return {"OLLAMA_NUM_GPU": "0"}
        parsed = hardware.parse_device_id(device)
        if parsed is None:
            return {}
        return {"CUDA_VISIBLE_DEVICES": str(parsed[1])}

    @staticmethod
    def _host_command(command: list[str], env_overrides: dict[str, str] | None) -> list[str]:
        """Run ``command`` on the host from inside the Flatpak.

        ``flatpak-spawn --host`` starts the host program with the host's own
        environment, so the variables meant for the server have to be named
        on the command line with ``env`` as well, or the card choice never
        reaches the process it is meant to steer.
        """
        prefix = ["flatpak-spawn", "--host", "--directory=/", "--watch-bus"]
        if not env_overrides:
            return [*prefix, *command]
        assignments = [f"{name}={value}" for name, value in env_overrides.items()]
        return [*prefix, "env", *assignments, *command]

    def _unload_ollama_model(self, backend: str = "") -> None:
        """Release the runner before stopping our Ollama daemon.

        A host process launched through ``flatpak-spawn`` can outlive its
        sandbox-side proxy.  Asking Ollama to unload first prevents its GPU
        runner from being reparented and retaining several gigabytes of VRAM.

        ``backend`` names the engine being stopped, because the setting may have
        been switched to llama.cpp while this Ollama was still running.
        """
        target = self._target(backend or None)
        model = self.settings.ollama_model.strip()
        if target is None or not model:
            return
        _, _, url = target
        request = urllib.request.Request(
            f"{url}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=2.0) as response:
                response.read(1)
        except (OSError, http.client.HTTPException):
            log.debug("could not unload Ollama model before shutdown", exc_info=True)

    @staticmethod
    def _default_is_reachable(url: str) -> bool:
        request = urllib.request.Request(url, method="GET")
        try:
            with open_url(request, timeout=2.0) as response:
                response.read(1)
            return True
        except urllib.error.HTTPError:
            # Even a non-2xx response means a server is listening on that port.
            return True
        except (OSError, http.client.HTTPException):
            return False

    @staticmethod
    def _is_loopback_host(host: str) -> bool:
        normalized = host.strip().casefold()
        return normalized in {
            "127.0.0.1",
            "localhost",
            "::1",
            "0:0:0:0:0:0:0:1",
        } or normalized.startswith("127.")

    @staticmethod
    def _host_port(host: str, port: int) -> str:
        """Format a host and port without producing an invalid IPv6 URL."""
        return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"

    def _open_log_sink_locked(self) -> object:
        if self._log_dir is None:
            self._log_path = None
            self._log_buffer.clear()
            return subprocess.DEVNULL

        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self._log_dir / f"{self.settings.ai_backend}.log"
            self._log_buffer.clear()
            self._log_path.write_bytes(b"")
            return subprocess.PIPE
        except OSError:
            log.exception("could not open the bounded AI server log")
            self._log_path = None
            return subprocess.DEVNULL

    def _start_log_drain_locked(self, process: subprocess.Popen) -> None:
        stream = process.stdout
        if stream is None:
            return
        thread = threading.Thread(
            target=self._drain_log,
            args=(stream,),
            name="voxa-ai-server-log",
            daemon=True,
        )
        self._log_thread = thread
        thread.start()

    def _drain_log(self, stream: object) -> None:
        try:
            while chunk := stream.read(4096):
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                with self._lock:
                    self._log_buffer.extend(chunk)
                    if len(self._log_buffer) > MAX_LOG_BYTES:
                        del self._log_buffer[:-MAX_LOG_BYTES]
                    path = self._log_path
                    snapshot = bytes(self._log_buffer)
                if path is not None:
                    try:
                        path.write_bytes(snapshot)
                    except OSError:
                        log.exception("could not update the bounded AI server log")
                        with self._lock:
                            self._log_path = None
        except (OSError, ValueError):
            log.debug("AI server log stream closed", exc_info=True)
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    def _set_health_locked(self, status: str, *, ready: bool, error: str = "") -> None:
        self._health = BackendHealth(
            status=status,
            kind=self.settings.ai_backend,
            owned=self._process is not None and self._process.poll() is None,
            ready=ready,
            log_path=self._log_path,
            last_error=error,
        )
