"""Install the Maggie voice server bundle on the host (vx16).

Like faceinstall.py for the High face: Voxa runs in a Flatpak that can only READ
~/.local/share/voxa/voice-server, so the download/unpack runs on the host through one
bash script. The bundle carries voice-server/ (run-voice-server.sh, voice_server.py,
voices/), its own Python venv and the Chatterbox weights, so the Flatpak never grows by
gigabytes and the voice still runs entirely offline (see docs/notes/vx16-maggie.md).

Unlike the face, the voice has NO hard GPU floor: the server picks cuda when a card has
room for the voice's measured need and runs on the CPU otherwise (slowly).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

from voxa.agent.host import host_command
from voxa.hardware import MEASURED_HEADROOM, measured_need_gb

MANIFEST_URL = "https://github.com/crhy/voxa/releases/download/voice-server-1/voice-server-1.json"
# crhy/voxa#162: same trust root as the face bundle. voice-server-1 is not published yet;
# when it is, run sha256sum voice-server-1.json and paste the digest here. Until then
# fetch_manifest refuses the bundle: an unpinned manifest is never trusted (fail closed).
MANIFEST_SHA256 = ""
# Task vx33: Maggie's measured peak is 628 MiB (docs/notes/voxa-3050-budget.md);
# the install-time gate asks for that plus headroom, read from hardware.py's
# measured table - not the stale 4 GB figure. The voice server's own runtime
# floor (voice_server.py MIN_CUDA_FREE_GB) stays where vx19 pinned it.
CUDA_MIN_FREE_GB = round(measured_need_gb("voice", MEASURED_HEADROOM), 2)

_SHA_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")

# usage: bash -c INSTALL_SCRIPT bash <version> <part count> <name> <url> <bytes> <sha256> ...
INSTALL_SCRIPT = r'''
set -u
trap 'kill $(jobs -p) 2>/dev/null; exit 1' TERM INT HUP
FH=$HOME/.local/share/voxa/voice-server
DL=$FH.download
NEW=$FH.new
version=$1
nparts=$2
shift 2
declare -a p_name p_url p_bytes p_sha
for ((i=0; i<nparts; i++)); do
  p_name[$i]=$1; p_url[$i]=$2; p_bytes[$i]=$3; p_sha[$i]=$4
  shift 4
done
total=0
for ((i=0; i<nparts; i++)); do total=$((total + p_bytes[i])); done
mkdir -p "$DL"
for ((i=0; i<nparts; i++)); do
  name=${p_name[i]}; url=${p_url[i]}; sha=${p_sha[i]}
  f="$DL/$name"
  if [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; then
    continue
  fi
  curl -fsSL -C - -o "$f" "$url" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1
    got=0
    for ((j=0; j<nparts; j++)); do
      pf="$DL/${p_name[j]}"
      if [ -f "$pf" ]; then got=$((got + $(stat -c %s "$pf"))); fi
    done
    echo "PROGRESS $got $total"
  done
  wait "$pid" || { echo "ERROR download $name"; exit 1; }
  if [ "$(sha256sum "$f" | cut -d' ' -f1)" != "$sha" ]; then
    rm -f "$f"; echo "ERROR checksum $name"; exit 1
  fi
done
rm -rf "$NEW"; mkdir -p "$NEW"
echo UNPACKING
# crhy/voxa#162: unpack with a safe member filter mirroring installer.py's _safe_extract:
# absolute paths, ".." escapes, symlink/hardlink escapes and device members are refused
# (fail closed), so a mutable release can never write outside $NEW.
cat "${p_name[@]/#/$DL/}" | python3 -c '
import sys, tarfile
dest = sys.argv[1]
try:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python before 3.11.4 has no filter keyword: check by hand.
            for member in tar:
                parts = member.name.split("/")
                if member.name.startswith("/") or ".." in parts or member.issym() or member.islnk():
                    raise tarfile.ExtractError("unsafe entry " + repr(member.name)) from None
                tar.extract(member, dest)
except (tarfile.TarError, OSError) as exc:
    print("unpack rejected: " + str(exc), file=sys.stderr)
    sys.exit(1)
' "$NEW" || { echo "ERROR unpack"; exit 1; }
printf '%s\n' "$version" > "$NEW/BUNDLE_VERSION"
rm -rf "$FH"
mv "$NEW" "$FH"
rm -rf "$DL"
echo DONE
'''


@dataclass(frozen=True)
class Part:
    name: str
    url: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    version: str
    download_bytes: int
    install_bytes: int
    parts: tuple[Part, ...]


def _check_part(item: dict) -> Part:
    name = item.get("name")
    if not isinstance(name, str) or not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad part name: {name}")
    url = item.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError(f"bad url: {url}")
    sha = item.get("sha256")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ValueError(f"bad sha256: {sha}")
    nbytes = item.get("bytes")
    if not isinstance(nbytes, int):
        raise ValueError(f"bad bytes: {nbytes}")
    return Part(name=name, url=url, bytes=nbytes, sha256=sha)


def parse_manifest(text: str) -> Manifest:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"bad JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("manifest is not an object")
    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        raise ValueError("no parts")
    return Manifest(
        version=str(data.get("version", "")),
        download_bytes=int(data.get("download_bytes", 0)),
        install_bytes=int(data.get("install_bytes", 0)),
        parts=tuple(_check_part(p) for p in raw_parts),
    )


def verify_manifest(raw: bytes) -> None:
    """Fail closed unless the manifest's own bytes are the pinned release manifest.

    The release tag's assets are mutable, so the part sha256s inside the manifest are only
    as trustworthy as the manifest itself (crhy/voxa#162). This pin is checked before any
    part hash is believed; bump MANIFEST_SHA256 per bundle release (sha256sum voice-server-1.json).
    """
    digest = hashlib.sha256(raw).hexdigest()
    if digest == MANIFEST_SHA256:
        return
    raise ValueError(
        f"The Maggie voice bundle manifest has SHA-256 {digest}, which Voxa has not pinned, "
        "so Voxa will not trust the part hashes inside it. Review the manifest, then bump "
        "MANIFEST_SHA256 in voxa/voiceinstall.py (sha256sum voice-server-1.json)."
    )


def fetch_manifest(timeout: float = 15.0) -> Manifest:
    with urllib.request.urlopen(MANIFEST_URL, timeout=timeout) as resp:
        raw = resp.read()
    verify_manifest(raw)
    return parse_manifest(raw.decode("utf-8"))


def install_command(manifest: Manifest) -> list[str]:
    args = [manifest.version, str(len(manifest.parts))]
    for p in manifest.parts:
        args += [p.name, p.url, str(p.bytes), p.sha256]
    return host_command(["bash", "-c", INSTALL_SCRIPT, "bash", *args])


def home_free_bytes() -> int | None:
    """Free bytes on the host's home file system (where the voice server goes)."""
    try:
        result = subprocess.run(
            host_command(["sh", "-c", 'df --output=avail -B1 "$HOME" | tail -n 1']),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return int(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def install(
    manifest: Manifest,
    on_progress: Callable[[float, str], None],
    cancel: threading.Event,
    popen=subprocess.Popen,
    free_bytes: Callable[[], int | None] | None = None,
) -> tuple[bool, str]:
    needed = manifest.download_bytes + manifest.install_bytes
    free = (free_bytes or home_free_bytes)()
    if free is not None and free < needed:
        return (
            False,
            f"Maggie's voice needs about {needed / 1e9:.0f} GB of free disk space, "
            f"and there is {free / 1e9:.0f} GB.",
        )
    proc = popen(
        install_command(manifest),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    for line in proc.stdout:
        if cancel.is_set():
            proc.terminate()
            return (False, "Cancelled.")
        line = line.strip()
        if line.startswith("PROGRESS"):
            fields = line.split()
            if len(fields) == 3:
                a = float(fields[1])
                b = float(fields[2])
                if b > 0:
                    pct = int(100 * a / b)
                    on_progress(0.95 * a / b, f"Downloading Maggie's voice… {pct}%")
        elif line == "UNPACKING":
            on_progress(0.96, "Unpacking Maggie's voice…")
        elif line == "DONE":
            on_progress(1.0, "Maggie installed.")
            return (True, "")
        elif line.startswith("ERROR"):
            proc.wait()
            return (False, _error_sentence(line))
    proc.wait()
    return (False, "Maggie's voice download stopped.")


def _error_sentence(line: str) -> str:
    fields = line.split()
    kind = fields[1] if len(fields) > 1 else ""
    target = " ".join(fields[2:]) if len(fields) > 2 else ""
    if kind == "download":
        return f"Maggie's voice download of {target} failed."
    if kind == "checksum":
        return f"Maggie's voice file {target} failed its checksum."
    if kind == "unpack":
        return "Maggie's voice download could not be unpacked."
    return "Maggie's voice download failed."


def remove_command() -> list[str]:
    return host_command(
        [
            "bash",
            "-c",
            'rm -rf "$HOME/.local/share/voxa/voice-server" '
            '"$HOME/.local/share/voxa/voice-server.download" '
            '"$HOME/.local/share/voxa/voice-server.new"',
        ]
    )


def gb(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.1f}"


def offer_text(manifest: Manifest) -> tuple[str, str]:
    """Heading and body for the install confirmation dialog."""
    heading = "Install Maggie (local voice)?"
    body = (
        "Maggie is Voxa's designed voice: nothing is cloned from a real person and nothing "
        "is spoken by Microsoft. It is a one-time download of about "
        f"{gb(manifest.download_bytes)} GB and uses about {gb(manifest.install_bytes)} GB of "
        "disk space. It speaks on this machine: quickly with about "
        f"{CUDA_MIN_FREE_GB:.1f} GB of free graphics-card memory, slowly (seconds per sentence) on the processor alone."
    )
    return heading, body
