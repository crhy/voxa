"""Download Voxa's default GGUF brain into the models folder, checking it."""

from __future__ import annotations

import hashlib
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import engine, p2p
from .hardware import _HEADROOM_FACTOR, _HEADROOM_FLOOR_GB

BLOCK = 1024 * 1024
DOWNLOAD_TIMEOUT = 30


class DownloadError(Exception):
    """A download that cannot be trusted or completed."""


class DownloadCancelled(Exception):
    """The user stopped a download; the partial file is kept for resuming."""


@dataclass(frozen=True)
class ModelFile:
    label: str
    repo: str
    revision: str
    filename: str
    bytes: int
    sha256: str
    direct_url: str = ""
    # The release asset "<filename>.torrent" of a GitHub release (task vd02b,
    # crhy/voxa#117): when set, download() fetches the file over the BitTorrent
    # swarm with the release file as web seed and seeds it back while Voxa runs.
    torrent_url: str = ""

    @property
    def url(self) -> str:
        if self.direct_url:
            return self.direct_url
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"


SPACED_FACTS_MODELFILE = Path(__file__).parent / "data" / "spaced-0.8b-facts.Modelfile"


def spaced_prompt() -> str:
    """The SYSTEM text of the vendored crhy/spaced-0.8b v12.26 facts Modelfile
    (task vdict0): one source of truth for both backends. These are the bytes
    ``ollama create spaced:0.8b-facts`` receives, the default system message the
    facts GGUF's chat template embeds (verified byte-for-byte identical), and
    what the llama.cpp free-reply request sends. Returned raw — literal ``\\n``
    escapes included — because the Modelfile parser, the GGUF template and the
    release all carry these bytes; decoding them here would make the llama.cpp
    prompt diverge from the one Ollama stores."""
    for line in SPACED_FACTS_MODELFILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("SYSTEM "):
            return line[len("SYSTEM ") :]
    raise OSError(f"no SYSTEM line in {SPACED_FACTS_MODELFILE}")


def spaced_parameters() -> dict[str, int | float]:
    """The sampling parameters of the vendored facts Modelfile (num_ctx,
    num_predict, temperature, top_p) in Modelfile order — the bytes ``ollama
    create spaced:0.8b-facts`` receives as its parameters layer, and the same
    figures the llama.cpp server is started with, so both backends sample
    identically (task vdict0). Values keep their Modelfile form: whole numbers
    as int, fractions as float."""
    parameters: dict[str, int | float] = {}
    for line in SPACED_FACTS_MODELFILE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("PARAMETER "):
            continue
        name, _, value = line[len("PARAMETER ") :].partition(" ")
        try:
            parameters[name] = int(value)
        except ValueError:
            try:
                parameters[name] = float(value)
            except ValueError:
                continue
    return parameters


# Spaced 0.8b ships as a GitHub release asset, not an HF revision, so it carries a
# direct_url instead of repo/revision being a real HF pin. The facts (size and
# digest) are the release's own; the download keeps the resume + sha256 checks.
# Since vdict0 this asset is the Ollama import's ingredient (``ollama create
# spaced:0.8b-facts`` FROMs it with the vendored Modelfile) and the legacy GGUF
# of the vd01 default; the llama.cpp default brain is SPACED_FACTS_BRAIN. It is
# not a BRAINS rung: that would be a second "Spaced 0.8b" row.
SPACED_BRAIN = ModelFile(
    "Spaced 0.8b",
    "crhy/spaced-0.8b",
    "v12.26",
    "spaced-0.8b-12.26-Q4_K_M.gguf",
    684935520,
    "6d52334c0ba9a8f6f38e785b5b9c45997ea5ad537fd9776d8b665ff8d0384377",
    "https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-12.26-Q4_K_M.gguf",
    # The swarm pin (task vd02b): the .torrent published next to the asset. Its
    # web seed is the asset URL above, so the download works even with no peers.
    "https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-12.26-Q4_K_M.gguf.torrent",
)

# Spaced 0.8b-facts (task vdict0, owner decision 2026-12-19): THE default brain,
# the same name and prompt on both backends. The llama.cpp backend downloads this
# release asset — the Q4_K_M weights above plus the facts SYSTEM prompt baked
# into the GGUF's chat template as its default system message — pinned by the
# release SHA256SUMS. The Ollama backend imports the Q4_K_M asset with
# ``ollama create spaced:0.8b-facts`` and the vendored Modelfile (spaced_prompt()
# is that Modelfile's SYSTEM line), so no third-party registry is trusted. The
# release publishes no .torrent for this asset, so torrent_url stays empty.
SPACED_FACTS_BRAIN = ModelFile(
    "Spaced 0.8b",
    "crhy/spaced-0.8b",
    "v12.26",
    "spaced-0.8b-facts.gguf",
    684941472,
    "ee66ef022d45cd685aa962c6b4912651b309526df01f72fcc927dd0c99b36b30",
    "https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-0.8b-facts.gguf",
)

SMALL_BRAIN = ModelFile(
    "Small brain (Qwen3.5 0.8B)",
    "unsloth/Qwen3.5-0.8B-GGUF",
    "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
    "Qwen3.5-0.8B-Q4_K_M.gguf",
    532517120,
    "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
)

LIGHTEST_BRAIN = ModelFile(
    "Lightest brain (Qwen2.5 0.5B)",
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "9217f5db79a29953eb74d5343926648285ec7e67",
    "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    491400032,
    "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
)

# Pinned from Hugging Face's own tree API (size and lfs.oid per file), never
# invented, and held at the revision the digest was taken from. The ladder runs
# lightest to heaviest; anything a machine cannot hold is simply not suggested.
MEDIUM_BRAIN = ModelFile(
    "Medium brain (Qwen2.5 1.5B)",
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "91cad51170dc346986eccefdc2dd33a9da36ead9",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    1117320736,
    "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
)

LARGE_BRAIN = ModelFile(
    "Large brain (Qwen3.5 4B)",
    "unsloth/Qwen3.5-4B-GGUF",
    "e87f176479d0855a907a41277aca2f8ee7a09523",
    "Qwen3.5-4B-Q4_K_M.gguf",
    2740937888,
    "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
)

LARGEST_BRAIN = ModelFile(
    "Largest brain (Qwen3.5 9B)",
    "unsloth/Qwen3.5-9B-GGUF",
    "3885219b6810b007914f3a7950a8d1b469d598a5",
    "Qwen3.5-9B-Q4_K_M.gguf",
    5680522464,
    "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
)

# Spaced 0.8b-facts first: BRAINS[0] is the brain the welcome fetches and the
# default ``llamacpp_model`` (task vdict0; vd01 put the Q4_K_M asset here). The
# other rungs stay in the picker and in the hardware-ranked suggestion ladder
# below. The Q4_K_M asset (SPACED_BRAIN) is not a rung: it would be a second
# "Spaced 0.8b" row, and the facts build supersedes it.
BRAINS = (
    SPACED_FACTS_BRAIN,
    LIGHTEST_BRAIN,
    SMALL_BRAIN,
    MEDIUM_BRAIN,
    LARGE_BRAIN,
    LARGEST_BRAIN,
)

# The GGUF suggestion ladder (crhy/voxa#130): the lightest-to-heaviest rungs a
# machine is offered. Spaced 0.8b is the default rather than a suggestion, so it
# is not a rung here; the ladder keeps ranking by size regardless of BRAINS order.
SUGGESTION_BRAINS = (LIGHTEST_BRAIN, SMALL_BRAIN, MEDIUM_BRAIN, LARGE_BRAIN, LARGEST_BRAIN)

# The brain Voxa selects when no model is configured on either backend: Spaced
# 0.8b-facts (task vdict0, the owner decision of 2026-12-19). On Ollama the same
# name is the model ``braininstall`` creates from the Q4_K_M asset and the
# vendored Modelfile; on llama.cpp it is the pinned facts GGUF above.
DEFAULT_BRAIN = SPACED_FACTS_BRAIN

# The Ollama model name the default brain carries on that backend (task vdict0):
# the name the config default, the suggestion ladder and the install flow all use.
DEFAULT_OLLAMA_MODEL = "spaced:0.8b-facts"


def is_old_default_small(path: str) -> bool:
    """True when ``llamacpp_model`` is the SMALL_BRAIN path shipped as the default
    before task vd01 — i.e. a user who never picked a different brain.

    An empty or any other explicit pick is not the old default and is left alone.
    """
    return path == str(path_for(SMALL_BRAIN))


def migrated_default(current: str) -> str:
    """Step 2 migration rule: the old SMALL_BRAIN default switches to the default
    brain (Spaced 0.8b-facts since vdict0), but any other explicit pick (or none)
    is kept exactly as it is.

    Whether the switch happens now is decided by the caller (only once the default
    brain is downloaded); this pure rule only says which value changes.
    """
    return str(path_for(DEFAULT_BRAIN)) if is_old_default_small(current) else current


def path_for(model: ModelFile, directory: Path | None = None) -> Path:
    return (directory or engine.models_dir()) / model.filename


def approx_gb(model: ModelFile) -> float:
    """The pinned download size in GB, the figure the fit rule works on."""
    return model.bytes / (1024.0**3)


def fits_machine(model: ModelFile, available_gb: float) -> bool:
    """True when the brain fits with the headroom a model suggestion is held to.

    Reuses hardware.py's rule (1.3x the weights plus 1 GB) instead of inventing
    a second one, so the GGUF ladder and the Ollama catalog are sized the same
    way. Pass ``available_gb`` already reduced by whatever the face server and
    Whisper keep on the card.
    """
    return available_gb >= approx_gb(model) * _HEADROOM_FACTOR + _HEADROOM_FLOOR_GB


def brain_suggestions(
    available_gb: float,
    reserved_gb: float = 0.0,
    limit: int = 3,
) -> list[ModelFile]:
    """Up to ``limit`` GGUF brains for this machine, the largest that fits first.

    Only brains that fit are offered, and never an Ollama tag: llama.cpp thinks
    with GGUF files on disk, so a name like "qwen2.5:0.5b" is a model it cannot
    run. A machine nothing fits (no graphics card, little RAM) still gets the
    lightest brain rather than the empty list the issue reported.
    """
    usable_gb = max(available_gb - reserved_gb, 0.0)
    fitting = [model for model in SUGGESTION_BRAINS if fits_machine(model, usable_gb)]
    if not fitting:
        return [LIGHTEST_BRAIN]
    # SUGGESTION_BRAINS runs lightest first, so the largest that fits comes last.
    return list(reversed(fitting))[:limit]


def brain_recommendations(
    available_gb: float,
    reserved_gb: float = 0.0,
    limit: int = 3,
    *,
    ceiling_gb: float | None = None,
) -> list[ModelFile]:
    """The GGUF brains the llama.cpp backend is offered (issue #144, task vrel21).

    The same shape the Ollama paths get from hardware.default_brain_first and the
    CPU RAM-share ceiling: Spaced 0.8b - the default brain - leads whenever this
    machine can carry it, and the size-ranked ladder follows behind it, never
    duplicating the default. ``ceiling_gb`` is the sizing a CPU-only machine is
    held to - its RAM share, the figure hardware.no_gpu_suggestions applies to
    the Ollama catalog: only brains within that share are offered, so a machine
    with RAM to burn is not handed a model the processor could never carry
    beside the desktop. Without a ceiling the machine is sized by the headroom
    rule, as brain_suggestions does. A machine nothing fits still gets the
    lightest brain rather than the empty list the issue reported.
    """
    # BRAINS is the full ladder - the default brain included - so the default is
    # sized against the machine like every other rung (issue #144: it was the one
    # brain the suggestion paths never offered).
    if ceiling_gb is not None:
        ladder = [model for model in BRAINS if approx_gb(model) <= ceiling_gb]
    else:
        usable_gb = max(available_gb - reserved_gb, 0.0)
        # Her own brain is measured against the whole card: it is what she thinks with by
        # default, and it runs on the processor when the face and Whisper fill a small card.
        ladder = [
            model for model in BRAINS
            if fits_machine(model, available_gb if model is DEFAULT_BRAIN else usable_gb)
        ]
    if not ladder:
        return [LIGHTEST_BRAIN]
    rest = sorted(
        (model for model in ladder if model is not DEFAULT_BRAIN),
        key=approx_gb,
        reverse=True,
    )[:limit]
    if any(model is DEFAULT_BRAIN for model in ladder):
        # The default leads, the size-ranked rungs follow behind it, never twice.
        return [DEFAULT_BRAIN, *rest]
    return rest


def fit_note(model: ModelFile, available_gb: float, reserved_gb: float = 0.0) -> str:
    """The brains-page note saying whether a rung is worth this machine's memory.

    Pure so it can be tested without a window; ``reserved_gb`` is the VRAM the
    High face server and Whisper keep for themselves.
    """
    usable_gb = max(available_gb - reserved_gb, 0.0)
    if fits_machine(model, usable_gb):
        return "Fits this machine"
    return f"Too big for this machine (~{usable_gb:.0f} GB)"


def is_installed(model: ModelFile, directory: Path | None = None) -> bool:
    path = path_for(model, directory)
    return path.is_file() and path.stat().st_size == model.bytes


def row_state(model: ModelFile, in_use_path: str) -> str:
    """How a brain row reads in the manager: "in use", "downloaded", or "missing".

    Pure so it can be tested without a window; ``in_use_path`` is the configured
    ``llamacpp_model`` (empty when none is selected)."""
    if in_use_path and in_use_path == str(path_for(model)):
        return "in use"
    if is_installed(model):
        return "downloaded"
    return "missing"


def available_labels(in_use_path: str, directory: Path | None = None) -> list[str]:
    """Labels of the brains the user can pick in the model drop-down.

    A brain is offered when it is installed or already selected, so the picker
    never reads "No models available" while a brain is on disk. Pure (takes the
    directory) so it can be tested without a window."""
    directory = directory or engine.models_dir()
    labels: list[str] = []
    for model in BRAINS:
        path = path_for(model, directory)
        if (in_use_path and in_use_path == str(path)) or is_installed(model, directory):
            labels.append(model.label)
    return labels


def label_for_path(path: str) -> str:
    """The brain label for a configured ``llamacpp_model`` path ("" if none match)."""
    for model in BRAINS:
        if str(path_for(model)) == path:
            return model.label
    if path == str(path_for(SPACED_BRAIN)):
        # Legacy (task vdict0): the vd01 Spaced Q4_K_M GGUF stays recognisable as
        # "Spaced 0.8b" until the facts build replaces it; it is not a BRAINS rung.
        return SPACED_BRAIN.label
    return ""


def path_for_label(label: str) -> str:
    """The on-disk path for a brain label ("" if no brain has that label)."""
    for model in BRAINS:
        if model.label == label:
            return str(path_for(model))
    return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(
    model: ModelFile,
    on_progress: Callable[[int, int], None],
    cancel: threading.Event,
    directory: Path | None = None,
    opener=urllib.request.urlopen,
) -> Path:
    """Fetch one brain. With a published ``torrent_url`` the bytes come over the
    BitTorrent swarm (voxa/p2p.py, task vd02b) and the finished file seeds back
    while Voxa runs; everything else is today's plain HTTPS download."""
    if model.torrent_url:
        return _download_p2p(model, on_progress, cancel, directory, opener)
    if cancel.is_set():
        raise DownloadCancelled()
    directory = directory or engine.models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    final = path_for(model, directory)
    part = final.with_name(final.name + ".part")
    total = model.bytes

    resume_from = part.stat().st_size if part.is_file() else 0
    if total and resume_from >= total:
        if resume_from == total and _sha256(part) == model.sha256:
            if cancel.is_set():
                raise DownloadCancelled()
            part.replace(final)
            on_progress(total, total)
            return final
        part.unlink()
        resume_from = 0
    headers = {}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
    request = urllib.request.Request(model.url, headers=headers)

    try:
        response = opener(request, timeout=DOWNLOAD_TIMEOUT)
    except (urllib.error.URLError, OSError) as exc:
        raise DownloadError("The download failed; please try again.") from exc

    with response:
        status = getattr(response, "status", 200)
        if resume_from and status != 206:
            resume_from = 0
        done = resume_from
        last_report = 0.0
        mode = "ab" if resume_from else "wb"
        try:
            with part.open(mode) as handle:
                while True:
                    if cancel.is_set():
                        raise DownloadCancelled()
                    chunk = response.read(BLOCK)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if cancel.is_set():
                        raise DownloadCancelled()
                    now = time.monotonic()
                    if now - last_report >= 0.5:
                        on_progress(done, total)
                        last_report = now
            on_progress(done, total)
        except DownloadCancelled:
            raise
        except OSError as exc:
            raise DownloadError("The download failed; please try again.") from exc

    if (total and part.stat().st_size != total) or _sha256(part) != model.sha256:
        part.unlink(missing_ok=True)
        raise DownloadError("The download was damaged; please try again.")

    part.replace(final)
    return final


def _download_p2p(
    model: ModelFile,
    on_progress: Callable[[int, int], None],
    cancel: threading.Event,
    directory: Path | None,
    opener,
) -> Path:
    """The swarm path (voxa/p2p.py): fetch over the swarm, verify, seed back while
    Voxa runs. p2p.fetch itself falls back to this module's plain HTTPS download
    when aria2c is missing or the swarm stays silent; the caller's progress line
    and cancellation are unchanged either way. Whether and how hard to seed comes
    from p2p.configure() at startup (p2p_seed, p2p_upload_kbps)."""
    dest_dir = directory or engine.models_dir()
    path = p2p.fetch(model.torrent_url, dest_dir, model.sha256, on_progress, cancel, opener=opener)
    seed, kbps = p2p.seed_policy()
    if seed:
        p2p.start_seeding(model.torrent_url, path, kbps)
    return path
