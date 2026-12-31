from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from . import hardware
from .backend import (
    CONTEXT_LIMIT,
    DOWN,
    MALFORMED,
    MODEL_MISSING,
    OUT_OF_MEMORY,
    SERVER_ERROR,
    BackendCapabilities,
    BackendError,
    BackendStatus,
    classify_error_text,
    is_memory_error,
)

log = logging.getLogger("voxa.ollama")


class OllamaError(BackendError):
    """A backend failure that predates the contract; now a BackendError subclass
    so the old ``except OllamaError`` callers keep working (#138)."""


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_this_thread = threading.local()


class _Connection(http.client.HTTPConnection):
    """A connection that ``hang_up_when`` can end from outside."""

    def connect(self) -> None:
        super().connect()
        sockets = getattr(_this_thread, "sockets", None)
        if sockets is not None:
            sockets.append(self.sock)


class _LocalHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        return self.do_open(_Connection, request)


# Local servers must never be reachable through an HTTP proxy: urlopen would
# happily route a request for 127.0.0.1 to whatever http_proxy is set.
_local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _LocalHandler())


@contextmanager
def hang_up_when(cancel_event: threading.Event):
    """End a connection to a local brain, opened inside this block, as soon as ``cancel_event`` is set.

    The brain sends nothing while it reads the question. Looking at the event only when a line arrives let a
    cancelled question keep the brain busy until its first word, and the next answer had to wait for that.
    """
    sockets: list[socket.socket] = []
    done = threading.Event()

    def watch() -> None:
        while not done.wait(0.05):
            if cancel_event.is_set() and sockets:
                for sock in list(sockets):
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                return

    _this_thread.sockets = sockets
    threading.Thread(target=watch, name="voxa-hang-up", daemon=True).start()
    try:
        yield
    finally:
        done.set()
        _this_thread.sockets = None


def open_url(request: urllib.request.Request, timeout: float):
    """Open ``request``, bypassing any proxy for loopback URLs."""
    url = getattr(request, "full_url", str(request))
    host = urllib.parse.urlparse(url).hostname or ""
    if host in _LOOPBACK_HOSTS or host.startswith("127."):
        return _local_opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

# Context is grown only after Ollama reports that the current allocation is
# too small.  Keeping a ceiling prevents one unusually large document from
# asking Ollama for an unreasonably large KV cache; older conversation turns
# are discarded beyond this point.
MAX_AUTO_CONTEXT_TOKENS = 32768

# Task vdict10 (issue #188): a chat request whose rough token estimate is under
# this floor is sent as it is, without probing /api/show for the model's
# context. Short requests fit every context seen in the field and must not pay
# an HTTP round trip per turn; the field case that motivated the probe was
# 5378 tokens against a 4096 allocation ("truncating input prompt limit=4096
# prompt=5378 keep=4 new=4096" - the system prompt at the head went with it).
PROMPT_PROBE_TOKEN_FLOOR = 1024


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    """A rough token count of a chat request: about four characters a token, plus
    a few tokens of chat-template structure per message. Only ever a budget
    heuristic - the error-driven path uses Ollama's own count."""
    return sum(len(str(message.get("content", ""))) // 4 + 4 for message in messages)


def _context_error_limits(detail: str) -> tuple[int, int] | None:
    """Extract ``(prompt tokens, allocated context)`` from nested Ollama errors."""
    value: object = detail
    for _ in range(5):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                break
            continue
        if isinstance(value, dict) and "error" in value:
            value = value["error"]
            continue
        break

    error = value if isinstance(value, dict) else {}
    searchable = detail.replace('\\"', '"').casefold()
    error_type = str(error.get("type", "")).casefold()
    message = str(error.get("message", "")).casefold()
    if not (
        "exceed_context_size" in error_type
        or "exceeds the available context" in message
        or "exceeds the available context" in searchable
    ):
        return None
    try:
        prompt_tokens = int(error["n_prompt_tokens"])
        context = int(error["n_ctx"])
    except (KeyError, TypeError, ValueError):
        prompt_match = re.search(r'"?n_prompt_tokens"?\s*:\s*(\d+)', searchable)
        context_match = re.search(r'"?n_ctx"?\s*:\s*(\d+)', searchable)
        if prompt_match is None or context_match is None:
            return None
        prompt_tokens = int(prompt_match.group(1))
        context = int(context_match.group(1))
    return (prompt_tokens, context) if prompt_tokens > 0 and context > 0 else None


def _discard_oldest_history(body: dict) -> bool:
    """Reduce prompt size while preserving the system message and newest turn."""
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        system = messages[:1] if messages[0].get("role") == "system" else []
        middle = messages[len(system) : -1]
        newest = messages[-1:]
        if middle:
            # Remove the oldest half, then avoid leaving an assistant answer
            # without the user turn that prompted it.
            remaining = middle[(len(middle) + 1) // 2 :]
            while remaining and remaining[0].get("role") == "assistant":
                remaining.pop(0)
            body["messages"] = [*system, *remaining, *newest]
            return True

        candidates = [item for item in [*system, *newest] if isinstance(item, dict)]
        if candidates:
            largest = max(candidates, key=lambda item: len(str(item.get("content", ""))))
            content = str(largest.get("content", ""))
            if len(content) > 512:
                edge = len(content) // 4
                largest["content"] = content[:edge] + "\n[… earlier text omitted …]\n" + content[-edge:]
                return True

    prompt = body.get("prompt")
    if isinstance(prompt, str) and len(prompt) > 512:
        edge = len(prompt) // 4
        body["prompt"] = prompt[:edge] + "\n[… earlier text omitted …]\n" + prompt[-edge:]
        return True
    return False


def _is_memory_error(detail: str) -> bool:
    return is_memory_error(detail)


def strip_reasoning(text: str) -> str:
    """Drop a reasoning model's scratchpad from its reply.

    Qwen3, DeepSeek-R1 and other thinking models wrap their working in
    <think>...</think>. Ollama serves some GGUF builds with the opening tag
    already consumed by the chat template, leaving a bare closing tag, so
    anything ahead of the last </think> is treated as reasoning rather than
    insisting on a matched pair. Text with no closing tag is left alone.
    """
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    return cleaned.strip()


def ollama_models_dir() -> Path:
    """Where Ollama keeps its models: ``$OLLAMA_MODELS`` when set, else ``~/.ollama/models``.

    The same rule Ollama itself uses, so Voxa reads the store the server writes
    to whether or not it is running.  Nothing is created here: listing installed
    models must not leave an empty folder behind on a machine without Ollama.
    """
    configured = os.environ.get("OLLAMA_MODELS", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".ollama" / "models"


def ollama_display_name(manifest_relative: Path) -> str:
    """The name Ollama itself shows for a manifest path under ``manifests/``.

    The tree is ``<registry>/<library>/<name>/<tag>``: the default registry
    (``registry.ollama.ai``) and the default library (``library``) are not part
    of the name, everything else is — so a GGUF pulled from Hugging Face keeps
    its ``hf.co/<user>/<repo>`` prefix.  The same rule ``voxa/backup.py`` uses
    when it inventories models, and the same one ``ollama list`` prints.
    """
    parts = list(manifest_relative.parts)
    if parts and parts[0] == "registry.ollama.ai":
        parts = parts[1:]
    if parts and parts[0] == "library":
        parts = parts[1:]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return "/".join(parts[:-1]) + ":" + parts[-1]


# Task vx04: a small brain that cannot live on the GPU runs on the CPU, and
# Ollama must keep it resident between turns instead of reloading it for every
# heard question ("Loading spaced:0.8b-facts… 9s" all day, rhY 2026-12-03).
SMALL_BRAIN_KEEP_ALIVE = "30m"
# The first request after a model change may sit through Ollama's cold load;
# keep_alive keeps the model resident afterwards, so the normal timeout does.
SMALL_BRAIN_COLD_LOAD_SECONDS = 60.0
SMALL_BRAIN_STREAM_SECONDS = 180.0

# Task vdict11 (#185, #188): "Update Ollama" must make the change take effect,
# and deciding that needs to know which version is actually serving. Field run
# 2026-12-19: 0.24.0 is too old for the Qwen3.5-based default brain
# ("qwen3next: layer 24 missing attn_qkv/attn_gate projections"); 0.32.13 is
# known good. The update flow gates on this and reports the served version,
# never the version of the file on disk. Task vdict0 (#186): ``braininstall``
# gates the default brain's import on it too, and offers the Ollama update
# rather than leaving the user on a default brain that can never load.
MIN_OLLAMA_VERSION = "0.32.0"


def _version_parts(version: str) -> tuple[int, ...] | None:
    """A dotted version string as a tuple of integers, None when it is not one."""
    parts: list[int] = []
    for chunk in version.strip().split("."):
        if not chunk.isdigit():
            return None
        parts.append(int(chunk))
    return tuple(parts) or None


def version_at_least(version: str, minimum: str = MIN_OLLAMA_VERSION) -> bool:
    """True when ``version`` is at least ``minimum``. A version that is not a
    dotted number — including "" from a server that does not answer — reads as
    too old: the caller offers the Ollama update rather than guessing."""
    got = _version_parts(version)
    if got is None:
        return False
    need = _version_parts(minimum) or ()
    if len(got) < len(need):
        got = got + (0,) * (len(need) - len(got))
    return got >= need

# Model name -> installed size as Ollama itself reports it, and the models that
# have already streamed in this process. Module-level because Voxa builds a
# fresh client per request (backend.client_for): the choice is per model, not
# per client, and a model change must decide again.
_SMALL_BRAIN_SIZES: dict[str, int] = {}
_SMALL_BRAIN_STREAMED: set[str] = set()

# Model name -> the context window /api/show reports (None when the model does
# not say), held for the process for the same reason as the caches above: a
# fresh client is built per request, so vdict10's proactive prompt budget must
# not probe /api/show on every turn of a long conversation. A failed read is
# never cached - a momentarily unreachable server must not decide later turns.
_MODEL_CONTEXT_LIMITS: dict[str, int | None] = {}

# Task vdict1 step 8 (issue #188's second field run): with the hearing model
# resident on a card, Ollama's own layer fit takes whatever is left and the
# hearing model is what OOMs. While the hearing model holds a card, every brain
# request carries a num_gpu sized to the video memory Whisper left minus this
# margin - the field-verified shape of the num_gpu 20 / 1.74 GB workaround on
# the RTX 3050 Ti 4 GB. Per-process for the same reason as the caches above:
# Voxa builds a fresh client per request (backend.client_for).
BRAIN_VRAM_MARGIN_BYTES = 300 * 1024 * 1024

_HEARING_ON_GPU = False
# The sized layer count per model, held for the process: the first sized request
# reads the live free VRAM (Whisper resident, brain not yet loaded), and a
# resident brain is then never re-fitted smaller on the next turn - free VRAM
# already includes the brain itself by then.
_HEARING_NUM_GPU: dict[str, int] = {}


def set_hearing_on_gpu(on_gpu: bool) -> None:
    """Record whether the hearing model is resident on a graphics card.

    The window says this once its Whisper load settles; the Ollama client reads
    it on every request, because a fresh client is built per request and the
    hearing state belongs to the process, not to a client."""
    global _HEARING_ON_GPU
    _HEARING_ON_GPU = bool(on_gpu)


def hearing_on_gpu() -> bool:
    return _HEARING_ON_GPU


def _small_brain_model_key(name: str) -> str:
    """Tag-normalise a model name: an untagged name is Ollama's ``:latest``."""
    stripped = str(name).strip()
    return stripped if ":" in stripped else f"{stripped}:latest"


def installed_choice(saved: str, models: list[str]) -> str:
    """The installed model the saved picker choice names, or "" when nothing does.

    A saved choice written WITHOUT a tag means Ollama's own ``:latest`` tag
    (``ollama pull qwen3.5-0.8b-q4km`` installs ``qwen3.5-0.8b-q4km:latest``), and
    the picker lists tagged names: reading the untagged name as gone used to replace
    the user's small brain with ``models[0]`` — the live v07 run booted the 11.7 GB
    27B that way (task v07/v08). Never guess: an exact hit wins, else the ``:latest``
    form, else nothing (the caller decides whether to fall back).
    """
    if not saved:
        return ""
    if saved in models:
        return saved
    latest = saved if ":" in saved else f"{saved}:latest"
    return latest if latest in models else ""


def disk_models(models_dir: Path | None = None) -> list[str]:
    """The Ollama models installed on disk, with the server stopped.

    Ollama keeps one JSON manifest per tag under ``<models dir>/manifests/…/<tag>``;
    the content-addressed ``blobs/`` tree beside it carries no names.  Pure
    filesystem: never touches the network, never raises (a missing, empty or
    unreadable store simply means no models), so the picker can list what is
    installed while Ollama is down (crhy/voxa#27).
    """
    root = Path(models_dir) if models_dir is not None else ollama_models_dir()
    manifests = root / "manifests"
    names: set[str] = set()
    # os.walk skips directories it cannot read instead of raising.
    for dirpath, _dirnames, filenames in os.walk(manifests):
        try:
            here = Path(dirpath).relative_to(manifests)
        except ValueError:
            continue
        if len(here.parts) < 2:
            # A file loose in manifests/, or in the registry/folder above the
            # model name, is not the manifest of a named tag.
            continue
        for tag in filenames:
            if tag.startswith("."):
                continue  # a partial download, not an installed tag
            name = ollama_display_name(here / tag)
            if name:
                names.add(name)
    return sorted(names)


@dataclass(slots=True, frozen=True)
class ModelInfo:
    name: str
    size_bytes: int


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 5.0,
        small_brain_on_gpu: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # None: ask the machine (task vx04). False/True: told, e.g. by a test.
        self._small_brain_on_gpu = small_brain_on_gpu
        self._active_cancel: threading.Event | None = None

    def small_brain_on_gpu(self, model: str) -> bool:
        """True when ``model``'s requests may put layers on a graphics card.

        The size is what Ollama's own model list reports for this model, set
        against the VRAM free on each card right now: with the big coding model
        loaded, the cards hold a few hundred MiB each and 777 MiB of weights do
        not fit (task vx04, measured). A size or card we cannot read keeps
        today's behaviour: Ollama picks the GPU itself.
        """
        if self._small_brain_on_gpu is not None:
            return self._small_brain_on_gpu
        size = self._small_brain_size_bytes(model)
        if size is None:
            return True
        return hardware.small_brain_on_gpu(size, hardware.free_gpu_vram_bytes())

    def _brain_num_gpu(self, model: str) -> int | None:
        """The ``num_gpu`` this brain request carries, or None to leave the fit to Ollama.

        Task vdict10 (issue #188): only the NVIDIA cards count. Ollama's CUDA path
        holds weights in video memory, and the field run's mixed probe read the AMD
        iGPU's shared memory as 3.3 GB free while the RTX 3050 Ti came back unreadable
        - so the old all-or-nothing fit sent ``num_gpu 0`` for every brain over ~2.5 GB
        and the whole model ran on the CPU at 590 %. A card whose memory is readable
        but only partly free buys that many layers, never 0; free VRAM that is unknown
        (no CUDA card, or one that reads nothing) omits the option so Ollama fits the
        model itself rather than being told the processor.
        """
        if self._small_brain_on_gpu is not None:
            # Told, e.g. by a test or a saved "processor" choice (task vx04).
            return 0 if not self._small_brain_on_gpu else None
        # The size the picker measured once per model (fills _SMALL_BRAIN_SIZES); a
        # model it has never seen keeps today's behaviour: no num_gpu in the request.
        size = _SMALL_BRAIN_SIZES.get(_small_brain_model_key(model))
        if size is None:
            return None
        picked = hardware.cuda_card_with_most_free_vram()
        if picked is None:
            # No CUDA card on this machine: Ollama's own fit (ROCm, Vulkan, CPU).
            return None
        _ordinal, card = picked
        if card.total_vram_gb is None:
            # The card is listed but its memory does not read: omit, never force the CPU.
            return None
        free_bytes = int((card.total_vram_gb - (card.used_vram_gb or 0.0)) * (1024.0**3))
        blocks = self._model_block_count(model)
        if blocks:
            # Partial offload: the layers whose weights fit the video memory the
            # hearing model and the voice left, minus the same margin vdict1 uses.
            budget = free_bytes - BRAIN_VRAM_MARGIN_BYTES
            if budget <= 0:
                return 0
            return max(1, min(blocks, int(budget * blocks / size)))
        # The layer count is unknown: fall back to vx04's all-or-nothing fit on this
        # card, so a known-full machine still says CPU and a roomy one stays Ollama's.
        return 0 if not hardware.small_brain_on_gpu(size, (free_bytes,)) else None

    def _hearing_aware_num_gpu(self, model: str) -> int | None:
        """The layer count that fits in the video memory the hearing model left,
        or None when the machine's own figures are unreadable (task vdict1 step 8).

        Sized once per model and held: Ollama's default fit would take the rest
        of the card and leave the hearing model nothing (issue #188's second
        field run). A model whose layer count or size Ollama will not report
        keeps today's behaviour."""
        key = _small_brain_model_key(model)
        held = _HEARING_NUM_GPU.get(key)
        if held is not None:
            return held
        free = [bytes_free for bytes_free in hardware.free_gpu_vram_bytes() if bytes_free is not None]
        if not free:
            return None
        budget = max(free) - BRAIN_VRAM_MARGIN_BYTES
        if budget <= 0:
            layers = 0
        else:
            blocks = self._model_block_count(model)
            size = self._small_brain_size_bytes(model)
            if not blocks or not size:
                return None
            layers = max(1, min(blocks, int(budget * blocks / size)))
        _HEARING_NUM_GPU[key] = layers
        return layers

    def _model_block_count(self, model: str) -> int | None:
        """The layer count the model's own manifest reports (the ``*.block_count``
        entry of ``/api/show``), None when Ollama does not say."""
        payload = json.dumps({"model": model}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/show",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=self.timeout) as response:
                reply = json.load(response)
        except (OSError, http.client.HTTPException, ValueError):
            return None
        model_info = reply.get("model_info", {}) if isinstance(reply, dict) else {}
        if not isinstance(model_info, dict):
            return None
        counts: list[int] = []
        for key, value in model_info.items():
            if not str(key).endswith(".block_count"):
                continue
            try:
                counts.append(int(value))
            except (TypeError, ValueError):
                continue
        return max(counts) if counts else None

    def _small_brain_size_bytes(self, model: str) -> int | None:
        """The installed size Ollama reports for ``model``, read once per model."""
        key = _small_brain_model_key(model)
        size = _SMALL_BRAIN_SIZES.get(key)
        if size is not None:
            return size
        try:
            infos = self.list_models_detailed()
        except OllamaError:
            return None
        for info in infos:
            if info.size_bytes > 0:
                _SMALL_BRAIN_SIZES[_small_brain_model_key(info.name)] = info.size_bytes
        return _SMALL_BRAIN_SIZES.get(key)

    def _small_brain_timeout(self, model: str) -> float:
        """The first request after a model change covers Ollama's cold load
        (task vx04: aborting it is how the "loading… 9s" loop started); after
        that keep_alive holds the model resident, so the normal timeout applies."""
        if model in _SMALL_BRAIN_STREAMED:
            return SMALL_BRAIN_STREAM_SECONDS
        _SMALL_BRAIN_STREAMED.add(model)
        return max(SMALL_BRAIN_STREAM_SECONDS, SMALL_BRAIN_COLD_LOAD_SECONDS)

    def health(self) -> BackendStatus:
        """Ollama answers on its base URL while it runs, even before models load."""
        request = urllib.request.Request(f"{self.base_url}/", method="GET")
        try:
            with open_url(request, timeout=2.0) as response:
                response.read(64)
            return BackendStatus(up=True)
        except urllib.error.HTTPError:
            # Any status line means the daemon is listening.
            return BackendStatus(up=True)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return BackendStatus(up=False, detail=str(exc))

    def version(self) -> str:
        """The running Ollama server's version (``GET /api/version``), or "" when
        it does not answer. Task vdict11: the update flow reports this served
        version, never the version of the binary on disk — a host service or a
        second copy makes those two different. Task vdict0: ``braininstall``
        gates the default brain's import on it — the structured create contract
        and the Qwen3.5 GGUF loading both need 0.32 or newer."""
        request = urllib.request.Request(f"{self.base_url}/api/version", method="GET")
        try:
            with open_url(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except (OSError, http.client.HTTPException, ValueError):
            return ""
        if not isinstance(payload, dict):
            return ""
        return str(payload.get("version") or "")

    def capabilities(self) -> BackendCapabilities:
        """Voxa starts Ollama itself, serves many requests at once, pulls models by API."""
        return BackendCapabilities(managed=True, serves_one_at_a_time=False, installs_by_pull=True)

    def cancel(self) -> None:
        """Stop the query this client last started, like the Active button does."""
        if self._active_cancel is not None:
            self._active_cancel.set()

    def _list_models_payload(self) -> list[dict]:
        request = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with open_url(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            # urllib does not wrap errors raised while reading the response
            # status: RemoteDisconnected and friends escape as http.client
            # exceptions, and every connection error is an OSError.
            kind = MALFORMED if isinstance(exc, ValueError) else DOWN
            raise OllamaError(f"Could not connect to Ollama: {exc}", kind=kind) from exc
        models = payload.get("models", []) if isinstance(payload, dict) else []
        return [item for item in models if isinstance(item, dict)]

    def _model_context_limit(self, model: str) -> int | None:
        """Return the context window advertised by the model, if available."""
        cache_key = _small_brain_model_key(model)
        if cache_key in _MODEL_CONTEXT_LIMITS:
            return _MODEL_CONTEXT_LIMITS[cache_key]
        payload = json.dumps({"model": model}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/show",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=self.timeout) as response:
                reply = json.load(response)
        except (OSError, http.client.HTTPException, ValueError):
            # A failed read is not cached: a server that was momentarily
            # unreachable must not decide later turns.
            return None
        model_info = reply.get("model_info", {}) if isinstance(reply, dict) else {}
        if not isinstance(model_info, dict):
            _MODEL_CONTEXT_LIMITS[cache_key] = None
            return None
        limits: list[int] = []
        for key, value in model_info.items():
            if not str(key).endswith(".context_length"):
                continue
            try:
                limits.append(int(value))
            except (TypeError, ValueError):
                continue
        limit = max(limits) if limits else None
        _MODEL_CONTEXT_LIMITS[cache_key] = limit
        return limit

    def _larger_context(
        self, model: str, prompt_tokens: int, current_context: int, num_predict: int
    ) -> int | None:
        """Choose the smallest useful power-of-two context the model supports."""
        model_limit = self._model_context_limit(model)
        if model_limit is None or model_limit <= current_context:
            return None
        needed = prompt_tokens + min(max(num_predict, 0), 1024)
        if needed <= current_context:
            return None
        target = 1 << (needed - 1).bit_length()
        target = min(target, model_limit, MAX_AUTO_CONTEXT_TOKENS)
        return target if target > current_context else None

    def _fit_to_model_context(self, model: str, body: dict, num_predict: int) -> None:
        """Trim a chat request so Ollama never has to truncate it server-side.

        Task vdict10 (issue #188), field run 2026-12-19: a ~5.4k-token
        conversation went to a model with a 4096 allocation and Ollama cut it
        silently ("truncating input prompt limit=4096 prompt=5378 keep=4
        new=4096"), dropping the system prompt at the head. The request is now
        built against the context /api/show reports for the model - asked once
        per model and cached: the system prompt and the current request are
        kept, the oldest turns go first, and when even that is not enough the
        largest message is capped by _discard_oldest_history's edge trim. Short requests keep today's
        behaviour and pay no probe; the error-driven growth below stays as the
        backstop for a context the model does not report."""
        estimate = _estimate_prompt_tokens(body["messages"])
        if estimate < PROMPT_PROBE_TOKEN_FLOOR:
            return
        limit = self._model_context_limit(model)
        if limit is None:
            log.info(
                "ollama: %s does not report its context; sending a ~%d-token prompt untrimmed",
                model, estimate,
            )
            return
        budget = limit - min(max(num_predict, 0), 1024)
        while estimate > budget and _discard_oldest_history(body):
            estimate = _estimate_prompt_tokens(body["messages"])
        log.info(
            "ollama: %s context %d tokens; prompt estimate %d, %d messages sent",
            model, limit, estimate, len(body["messages"]),
        )

    def list_models(self) -> list[str]:
        names = [item.get("name", "") for item in self._list_models_payload()]
        return sorted(name for name in names if name)

    def list_models_detailed(self) -> list[ModelInfo]:
        infos = [
            ModelInfo(name=item["name"], size_bytes=int(item.get("size", 0) or 0))
            for item in self._list_models_payload()
            if item.get("name")
        ]
        return sorted(infos, key=lambda info: info.name)

    def generate_stream(
        self,
        *,
        model: str,
        prompt: str,
        cancel_event: threading.Event,
        on_chunk: Callable[[str], None],
        num_predict: int = 768,
        messages: list[dict] | None = None,
    ) -> str:
        if not model:
            raise OllamaError("No Ollama model is selected.", kind=MODEL_MISSING)
        if not prompt.strip():
            raise OllamaError("There is no text to send.", kind=MALFORMED)
        self._active_cancel = cancel_event

        # With a message history we use the chat endpoint so the model keeps
        # the earlier turns of a conversation; without one the plain
        # generate endpoint stays the cheap single-shot path.
        chat = messages is not None
        body: dict = {
            "model": model,
            "stream": True,
            # Reasoning-capable models such as Qwen 3.5 can spend the entire
            # prediction budget in Ollama's separate ``thinking`` field and
            # return an empty spoken answer.  Voxa needs the user-facing
            # response, not a hidden scratchpad, so disable thinking for both
            # chat and single-shot voice requests.
            "think": False,
            # Task vx04: the small brain answers every heard question, so it
            # must stay resident between turns instead of being reloaded by
            # Ollama each time.
            "keep_alive": SMALL_BRAIN_KEEP_ALIVE,
            # Spoken answers are read aloud, so they want the same stability as a
            # dictation: Ollama's default 0.8 temperature made small models drift into
            # confident nonsense on plain facts ("100 minutes in an hour"). A cool 0.2
            # keeps short spoken answers factual and repeatable.
            "options": {"num_predict": num_predict, "temperature": 0.2},
        }
        hearing_layers = self._hearing_aware_num_gpu(model) if hearing_on_gpu() else None
        if hearing_layers is not None:
            # Task vdict1 step 8 (issue #188): the hearing model holds the card,
            # so the brain rides only on the video memory Whisper left behind.
            body["options"]["num_gpu"] = hearing_layers
        else:
            # Task vdict10 (issue #188): hearing off the card, the brain is placed on
            # the NVIDIA cards alone - a partial offload sized to their free video
            # memory, never a flat 0 because an AMD iGPU's shared memory or an
            # unreadable card made the old all-or-nothing fit say "no".
            brain_layers = self._brain_num_gpu(model)
            if brain_layers is not None:
                body["options"]["num_gpu"] = brain_layers
        stream_timeout = self._small_brain_timeout(model)
        if chat:
            body["messages"] = [dict(message) for message in messages]
            self._fit_to_model_context(model, body, num_predict)
        else:
            body["prompt"] = prompt.strip()
        endpoint = "/api/chat" if chat else "/api/generate"

        chunks: list[str] = []
        stream_error: str | None = None
        grew_context = False
        transient_retries = 0
        while True:
            payload = json.dumps(body).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}{endpoint}",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with hang_up_when(cancel_event), open_url(request, timeout=stream_timeout) as response:
                    for raw_line in response:
                        if cancel_event.is_set():
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        # Newer Ollama servers (0.1.33+) may serve streaming responses
                        # as Server-Sent Events: skip "event:" lines and strip the
                        # "data:" prefix before parsing the JSON payload.
                        if line.startswith("event:"):
                            continue
                        if line.startswith("data:"):
                            line = line.removeprefix("data:").strip()
                            if not line:
                                continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue
                        if event.get("error"):
                            # Record but do not raise mid-iteration: let the loop
                            # finish so any already-delivered chunks stay in the
                            # UI, and raise after the connection is closed.
                            stream_error = str(event["error"])
                            break
                        # Chat events carry the stream in a message object; the
                        # generate endpoint uses a plain "response" string.
                        message = event.get("message")
                        if isinstance(message, dict):
                            text = message.get("content", "")
                        else:
                            text = event.get("response", "")
                        if text:
                            chunks.append(text)
                            on_chunk(text)
                        if event.get("done"):
                            break
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                context_error = _context_error_limits(detail)
                if context_error is not None:
                    prompt_tokens, current_context = context_error
                    requested_context = int(body["options"].get("num_ctx", 0) or 0)
                    larger = self._larger_context(
                        model,
                        prompt_tokens,
                        max(current_context, requested_context),
                        num_predict,
                    )
                    if larger is not None:
                        body["options"]["num_ctx"] = larger
                        grew_context = True
                        continue
                    if _discard_oldest_history(body):
                        body["options"].pop("num_ctx", None)
                        grew_context = False
                        continue
                # A larger KV cache can fail when the model fits but the
                # machine has no remaining VRAM/RAM. Retry at the default
                # context with only recent turns before surfacing the error.
                if grew_context and _is_memory_error(detail) and _discard_oldest_history(body):
                    body["options"].pop("num_ctx", None)
                    grew_context = False
                    continue
                # Normalize what the user will be told: the same HTTP failure is
                # a context limit, an out-of-memory, a missing model or a dead
                # server depending on the detail Ollama sent (#138).
                if context_error is not None:
                    kind = CONTEXT_LIMIT
                elif _is_memory_error(detail):
                    kind = OUT_OF_MEMORY
                elif exc.code == 404:
                    kind = MODEL_MISSING
                elif exc.code >= 500:
                    kind = SERVER_ERROR
                else:
                    kind = DOWN
                raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail[:300]}", kind=kind) from exc
            except (http.client.HTTPException, ConnectionResetError, BrokenPipeError) as exc:
                if cancel_event.is_set():
                    break  # hung up on purpose
                # A local backend can drop a streaming request without a clean
                # close: an ``ollama serve`` that was cold-started for this
                # question (vf01's restart path), a backend restarted mid-run, or
                # Ollama closing the socket on a slow first token. That is transient:
                # if nothing has been spoken yet, retry the whole request; once
                # speech has started a retry would double-speak, so fail instead.
                if chunks or transient_retries >= 2:
                    raise OllamaError(f"Ollama request failed: {exc}", kind=DOWN) from exc
                transient_retries += 1
                time.sleep(min(2.0, 0.6 * transient_retries))
                continue
            except (OSError, ValueError) as exc:
                if cancel_event.is_set():
                    break
                # OSError covers URLError, TimeoutError and connection resets;
                # ValueError covers malformed JSON in a streamed line.
                kind = MALFORMED if isinstance(exc, ValueError) else DOWN
                raise OllamaError(f"Ollama request failed: {exc}", kind=kind) from exc

        if stream_error is not None:
            raise OllamaError(stream_error, kind=classify_error_text(stream_error))

        return "".join(chunks).strip()

    def pull_model(
        self,
        model: str,
        *,
        cancel_event: threading.Event,
        on_progress: Callable[[str, int, int], None],
    ) -> None:
        """Pull ``model``, reporting ``(status, completed_bytes, total_bytes)`` as it downloads."""
        name = model.strip()
        if not name:
            raise OllamaError("No model name was given.")

        payload = json.dumps({"name": name, "stream": True}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/pull",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=1800) as response:
                for raw_line in response:
                    if cancel_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("error"):
                        raise OllamaError(str(event["error"]), kind=classify_error_text(str(event["error"])))
                    status = str(event.get("status", ""))
                    total = int(event.get("total", 0) or 0)
                    completed = int(event.get("completed", 0) or 0)
                    on_progress(status, completed, total)
                    if status == "success":
                        break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            kind = MODEL_MISSING if exc.code == 404 else (SERVER_ERROR if exc.code >= 500 else DOWN)
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise OllamaError(f"Pulling {name} failed: {exc}", kind=DOWN) from exc

    def create_model(
        self,
        model: str,
        *,
        gguf_path: Path,
        system: str,
        parameters: dict,
        cancel_event: threading.Event,
        on_progress: Callable[[str, int, int], None],
    ) -> None:
        """Import a local GGUF as an Ollama model (task vdict0, #186).

        Uses Ollama 0.32's structured ``/api/create`` contract: the file is
        pushed as a content-addressed blob and the model is created from it,
        carrying the vendored Modelfile's SYSTEM prompt and sampling
        parameters. No template layer is sent: the facts build carries this
        prompt as its chat template's default system message, and the
        published spaced:0.8b-facts was created without one (measured
        2026-12-19: the two manifests carry identical layers and both answer
        identically).

        Cancellation stops the import where it stands; as with ``pull_model``
        the caller tells a cancelled import from a finished one via
        ``cancel_event``. A cancelled import leaves no half-model: Ollama
        writes the manifest last, and the blobs it already holds are
        content-addressed and reusable.
        """
        name = model.strip()
        if not name:
            raise OllamaError("No model name was given.")
        if cancel_event.is_set():
            return
        gguf = Path(gguf_path)
        if not gguf.is_file():
            raise OllamaError(f"The model file {gguf.name} is not on disk.")

        # The blob endpoint is content-addressed: the digest is the address.
        digest = hashlib.sha256()
        with gguf.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        blob = f"sha256:{digest.hexdigest()}"

        # Push the file only when Ollama does not already hold these bytes.
        exists = False
        head = urllib.request.Request(f"{self.base_url}/api/blobs/{blob}", method="HEAD")
        try:
            with open_url(head, timeout=self.timeout) as response:
                response.read()
            exists = True
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                kind = SERVER_ERROR if exc.code >= 500 else DOWN
                raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise OllamaError(f"Could not reach Ollama to upload the model file: {exc}", kind=DOWN) from exc

        if not exists:
            if cancel_event.is_set():
                return
            handle = gguf.open("rb")
            try:
                request = urllib.request.Request(
                    f"{self.base_url}/api/blobs/{blob}",
                    data=handle,
                    headers={"Content-Length": str(gguf.stat().st_size)},
                    method="POST",
                )
                with open_url(request, timeout=1800) as response:
                    response.read()
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                kind = MODEL_MISSING if exc.code == 404 else (SERVER_ERROR if exc.code >= 500 else DOWN)
                raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                raise OllamaError(f"Uploading the model file failed: {exc}", kind=DOWN) from exc
            finally:
                handle.close()

        body = {
            "model": name,
            "stream": True,
            "files": {gguf.name: blob},
            "system": system,
            "parameters": parameters,
        }
        payload = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/create",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=1800) as response:
                for raw_line in response:
                    if cancel_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("error"):
                        raise OllamaError(str(event["error"]), kind=classify_error_text(str(event["error"])))
                    status = str(event.get("status", ""))
                    total = int(event.get("total", 0) or 0)
                    completed = int(event.get("completed", 0) or 0)
                    on_progress(status, completed, total)
                    if status == "success":
                        break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            kind = SERVER_ERROR if exc.code >= 500 else DOWN
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise OllamaError(f"Creating {name} failed: {exc}", kind=DOWN) from exc

    def delete_model(self, model: str) -> None:
        name = model.strip()
        if not name:
            raise OllamaError("No model name was given.")

        payload = json.dumps({"name": name}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/delete",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="DELETE",
        )
        try:
            with open_url(request, timeout=self.timeout) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            kind = MODEL_MISSING if exc.code == 404 else (SERVER_ERROR if exc.code >= 500 else DOWN)
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise OllamaError(f"Could not delete {name}: {exc}", kind=DOWN) from exc

    def copy_model(self, source: str, destination: str) -> None:
        """Tag an installed model under another name (task vdict0): the registry
        fallback pulls elated_rhodes/spaced:0.8b-facts and copies it to the
        canonical spaced:0.8b-facts, so the configured default brain exists
        under that name whichever source installed it."""
        src = source.strip()
        dst = destination.strip()
        if not src or not dst:
            raise OllamaError("Copying needs a source and a destination model name.")

        payload = json.dumps({"source": src, "destination": dst}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/copy",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=self.timeout) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            kind = MODEL_MISSING if exc.code == 404 else (SERVER_ERROR if exc.code >= 500 else DOWN)
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}", kind=kind) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise OllamaError(f"Could not copy {src} to {dst}: {exc}", kind=DOWN) from exc

    def is_model_loaded(self, model: str) -> bool | None:
        """True when ``model`` is resident in memory, False when it is not, None when unknown."""
        models = self._ps_payload()
        if models is None:
            return None
        wanted = model.strip()
        wanted_base = wanted.removesuffix(":latest")
        for item in models:
            if not isinstance(item, dict):
                continue
            for key in ("name", "model"):
                value = str(item.get(key, ""))
                if value == wanted or value.removesuffix(":latest") == wanted_base:
                    return True
        return False

    def _ps_payload(self) -> list | None:
        """The ``/api/ps`` model list, or None when it could not be read."""
        request = urllib.request.Request(f"{self.base_url}/api/ps", method="GET")
        try:
            with open_url(request, timeout=2.0) as response:
                payload = json.load(response)
        except (OSError, http.client.HTTPException, ValueError):
            # A backend that drops the probe mid-handshake (RemoteDisconnected,
            # ConnectionResetError) is just "unknown": the caller retries or
            # restarts, it must never crash the query thread.
            return None
        if not isinstance(payload, dict):
            return None
        models = payload.get("models", [])
        return models if isinstance(models, list) else None

    def resident_models(self) -> list[str]:
        """The names of the models Ollama currently holds in memory; empty when
        the listing is unreadable (issue #188: the budget has to know what else
        is on the card before it loads anything)."""
        payload = self._ps_payload()
        if payload is None:
            return []
        names: list[str] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            for key in ("name", "model"):
                value = str(item.get(key, "")).strip()
                if value:
                    names.append(value)
                    break
        return names

    def unload(self, model: str) -> None:
        """Ask Ollama to forget a resident model at once (``keep_alive: 0``), so
        its memory is free for the load that follows. Best effort: an unload
        that fails must never break the load it was making room for."""
        payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with open_url(request, timeout=self.timeout) as response:
                response.read()
        except Exception:  # noqa: BLE001 - unloading is a courtesy, never a failure
            pass

    def unload_others(self, keep: str) -> None:
        """Keep at most ONE brain resident (issue #188 requirement 5): unload
        every model Ollama holds besides ``keep``. The field case had
        qwen3.5:0.8b and qwen2.5:0.5b side by side on a 4 GB card, and Whisper
        turbo OOMed between them. The big brain on its own server is not an
        Ollama model and is untouched here."""
        keep_base = keep.strip().removesuffix(":latest")
        for name in self.resident_models():
            if name.strip().removesuffix(":latest") != keep_base:
                self.unload(name)
