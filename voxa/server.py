from __future__ import annotations

import contextlib
import http.client
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from . import engine, hardware
from .config import Settings, gpu_choice_index, normalize_gpu_choice
from .installer import is_flatpak, ollama_program
from .ollama import open_url

log = logging.getLogger(__name__)

SERVER_IDLE = "IDLE"
SERVER_STARTING = "STARTING"
SERVER_READY = "READY"
SERVER_UNAVAILABLE = "UNAVAILABLE"
SERVER_FAILED = "FAILED"
MAX_LOG_BYTES = 64 * 1024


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
    ) -> None:
        self.settings = settings
        self._popen = popen
        self._is_reachable = is_reachable or self._default_is_reachable
        self._flatpak = flatpak() if flatpak is not None else is_flatpak()
        # vx23b: host `ollama` on PATH first, else the one Voxa installed by
        # absolute path (voxa/installer.py ollama_program).
        self._ollama_lookup = ollama_lookup or ollama_program
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._log_path: Path | None = None
        self._log_buffer = bytearray()
        self._log_thread: threading.Thread | None = None
        self._health = BackendHealth()

    def start(self) -> bool:
        target = self._target()
        if target is None:
            with self._lock:
                self._set_health_locked(SERVER_FAILED, ready=False, error="AI server address is not configured.")
            return False

        host, port, url = target
        old_thread: threading.Thread | None = None
        with self._lock:
            if not self._is_loopback_host(host):
                self._set_health_locked(
                    SERVER_UNAVAILABLE,
                    ready=False,
                    error="Voxa can only start managed AI servers on loopback addresses.",
                )
                return False

            if self._process is not None:
                if self._process.poll() is None:
                    self._set_health_locked(SERVER_STARTING, ready=False)
                    return True
                self._process = None
                old_thread, self._log_thread = self._log_thread, None

        if old_thread is not None:
            old_thread.join(timeout=1.0)

        with self._lock:
            try:
                reachable = bool(self._is_reachable(url))
            except Exception:  # noqa: BLE001 - a broken reachability probe must not start a server blindly
                log.exception("could not check whether the AI server is already running")
                reachable = False

            if reachable:
                self._set_health_locked(SERVER_READY, ready=True)
                return False

            command, env_overrides = self._command(host, port)
            if command is None:
                log.warning("cannot start the selected AI server")
                self._set_health_locked(
                    SERVER_FAILED,
                    ready=False,
                    error="The selected AI server needs a model path.",
                )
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
                if sink is subprocess.PIPE:
                    self._start_log_drain_locked(self._process)
            except Exception:  # noqa: BLE001 - startup is best-effort; assistant activation must continue
                log.exception("could not start the AI server")
                self._process = None
                self._set_health_locked(
                    SERVER_FAILED,
                    ready=False,
                    error="Could not start the AI server. Check the backend settings and server log.",
                )
                return False

            self._set_health_locked(SERVER_STARTING, ready=False)
            return True

    def stop(self) -> bool:
        with self._lock:
            process = self._process
            log_thread = self._log_thread
            self._process = None
            self._log_thread = None
            if process is None:
                self._set_health_locked(SERVER_IDLE, ready=False)
                return False

        was_running = process.poll() is None
        if was_running:
            if self.settings.ai_backend == "ollama":
                self._unload_ollama_model()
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
            self._set_health_locked(SERVER_IDLE, ready=False)
        return was_running

    def restart(self) -> bool:
        self.stop()
        return self.start()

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
                    self._set_health_locked(SERVER_READY, ready=True)
                return True

            if process is not None and not running:
                tail = self.server_log_tail(max_bytes=2048, max_lines=8)
                detail = f"The AI server exited with code {process.poll()} before becoming ready."
                if tail:
                    detail = f"{detail}\n{tail}"
                with self._lock:
                    self._set_health_locked(SERVER_FAILED, ready=False, error=detail)
                return False

            if timeout <= 0 or time.monotonic() >= deadline:
                break
            time.sleep(max(interval, 0.0))

        with self._lock:
            if cancelled is not None and cancelled():
                return False
            self._set_health_locked(
                SERVER_UNAVAILABLE,
                ready=False,
                error="The AI server did not become ready. Check the backend settings and server log.",
            )
        return False

    def _target(self) -> tuple[str, int, str] | None:
        if self.settings.ai_backend == "ollama":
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
                    # nothing, exactly as before.
                    cards = hardware.detect_gpu_devices()
                    if cards:
                        index = hardware.card_with_most_free_vram(cards)
                        if index is not None and hardware.small_brain_on_gpu(
                            hardware.SMALL_BRAIN_DEFAULT_BYTES, hardware.free_gpu_vram_bytes(cards)
                        ):
                            env_overrides["CUDA_VISIBLE_DEVICES"] = str(index)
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
            index = hardware.card_with_most_free_vram()
            if index is not None:
                env_overrides = {"CUDA_VISIBLE_DEVICES": str(index), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

        bundled = engine.bundled_server()
        if bundled is not None:
            command = engine.server_command(
                model, host, port, server=bundled, gpu_choice=choice, device=device, offload=offload
            )
            return command, env_overrides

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

    def _unload_ollama_model(self) -> None:
        """Release the runner before stopping our Ollama daemon.

        A host process launched through ``flatpak-spawn`` can outlive its
        sandbox-side proxy.  Asking Ollama to unload first prevents its GPU
        runner from being reparented and retaining several gigabytes of VRAM.
        """
        target = self._target()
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
