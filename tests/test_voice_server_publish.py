"""Task vdict9 (crhy/voxa#188): the voice-server publish path must exist.

voiceinstall.py's MANIFEST_URL pointed at a GitHub release asset that was never
published - a 404 - so the "install the local voice server" path could not work for
anyone. The fix is .github/workflows/voice-server-bundle.yml, which builds the bundle
and attaches voice-server-1.json to the voice-server-1 release. These tests fail if
the workflow and the code drift apart again:

* the URL the code fetches must be exactly the release + asset the workflow publishes,
* the Kokoro weight pins the workflow verifies must be the ones the Flatpak manifest
  bundles (one set of weights, two doors - they must never disagree).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "voice-server-bundle.yml"
MANIFEST = ROOT / "io.github.crhy.voxa.yml"

from voxa.voiceinstall import MANIFEST_URL  # noqa: E402 - the URL under test


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _publish_script() -> str:
    jobs = _workflow()["jobs"]
    assert "voice-server-bundle" in jobs, "the publish job is gone"
    scripts = [
        str(step.get("run", ""))
        for step in jobs["voice-server-bundle"]["steps"]
        if "gh release" in str(step.get("run", ""))
    ]
    assert scripts, "no step publishes a GitHub release"
    return "\n".join(scripts)


def test_the_code_url_is_the_url_the_workflow_publishes() -> None:
    script = _publish_script()
    match = re.search(r"gh release upload (\S+)((?:\s+\S+)*?)\s*--clobber", script)
    assert match is not None, f"the workflow does not upload a release: {script!r}"
    tag, uploaded = match.group(1), match.group(2).split()
    assets = [name for name in uploaded if name.endswith(".json")]
    assert len(assets) == 1, f"the workflow must publish exactly one manifest JSON: {uploaded!r}"
    expected = f"https://github.com/crhy/voxa/releases/download/{tag}/{assets[0]}"
    assert MANIFEST_URL == expected, f"voiceinstall.py fetches {MANIFEST_URL!r}, the workflow publishes {expected!r}"


def test_the_workflow_verifies_both_weight_pins() -> None:
    build = "\n".join(
        str(step.get("run", "")) for step in _workflow()["jobs"]["voice-server-bundle"]["steps"]
    )
    pins = {name: sha for sha, name in re.findall(r"([0-9a-f]{64})\s+\S*/(model\.onnx|voices\.bin)", build)}
    assert set(pins) == {"model.onnx", "voices.bin"}, build
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    modules = {m["name"]: m for m in manifest["modules"] if isinstance(m, dict)}
    kokoro = modules["voxa-kokoro"]
    flatpak_pins = {
        Path(source["url"]).name: source["sha256"] for source in kokoro["sources"] if "url" in source
    }
    assert flatpak_pins.get("kokoro-v1.0.onnx") == pins["model.onnx"], (
        "the Flatpak and the voice-server bundle disagree on the Kokoro graph"
    )
    assert flatpak_pins.get("voices-v1.0.bin") == pins["voices.bin"], (
        "the Flatpak and the voice-server bundle disagree on voices.bin"
    )


def test_the_bundle_carries_the_voice_server_and_the_voices() -> None:
    build = "\n".join(
        str(step.get("run", "")) for step in _workflow()["jobs"]["voice-server-bundle"]["steps"]
    )
    assert "voice-server/voice_server.py" in build
    assert "voice-server/run-voice-server.sh" in build
    assert "voice-server/voices" in build