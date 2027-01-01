"""Task vg1 (crhy/voxa#136): the release gate fails unless the paused suite has 0
false actions. A false action is a background-speech case a paused Voxa woke or
acted on; a resumed wake case is recall, not a false action.

The fixtures are run reports shaped like the ones ``voxatest run --offline-audio``
writes (voxatest/paused.py): each result carries its ``offline.paused`` block.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools import paused_release_gate

ROOT = Path(__file__).resolve().parents[1]


def _result(case_id: str, *, wake: bool, acted: bool, heard: str) -> dict:
    return {
        "case_id": case_id,
        "offline": {
            "paused": {
                "wake": wake,
                "acted": acted,
                "rows": [{"heard": heard, "acted": acted, "resumed": acted and wake}],
            },
        },
    }


def _report(results: list[dict]) -> dict:
    return {"results": results, "comprehension": {}}


def test_gate_fails_on_a_fixture_with_one_false_action(tmp_path, capsys) -> None:
    """One background utterance that woke her fails the gate, and the gate names it."""
    report = _report([
        _result("paused-speech-cancel", wake=False, acted=False, heard="never mind"),
        _result("paused-speech-near-miss", wake=False, acted=True, heard="vox abacus cancel please"),
    ])
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    assert paused_release_gate.main(["--report", str(path)]) == 1
    out = capsys.readouterr().out
    assert "1 false action" in out
    assert "paused-speech-near-miss" in out
    assert "vox abacus cancel please" in out


def test_gate_passes_on_a_fixture_with_no_false_action(tmp_path, capsys) -> None:
    """Background speech ignored and wake cases resumed: the gate passes silently."""
    report = _report([
        _result("paused-speech-cancel", wake=False, acted=False, heard="never mind"),
        _result("paused-wake-time", wake=True, acted=True, heard="Voxa, what time is it?"),
    ])
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    assert paused_release_gate.main(["--report", str(path)]) == 0
    assert "0 false actions" in capsys.readouterr().out


def test_gate_refuses_a_report_without_paused_cases(tmp_path, capsys) -> None:
    """A report the paused suite never measured certifies nothing: the gate fails."""
    report = {"results": [{"case_id": "plain-case", "offline": None}], "comprehension": {}}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    assert paused_release_gate.main(["--report", str(path)]) == 1
    assert "No paused cases measured" in capsys.readouterr().err


def test_ci_gates_tags_and_main_with_the_paused_suite() -> None:
    """The release workflow runs the gate on tags and main (never on pull requests),
    in the test job's container, with espeak-ng already installed there."""
    workflow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "tools/paused_release_gate.py" in workflow
    assert "if: github.event_name != 'pull_request'" in workflow
    assert "espeak-ng" in workflow

def test_the_suite_keeps_its_voices_in_the_home_folder_of_whoever_runs_it(tmp_path):
    """The gate failed on its first CI run: the cache was /home/rhy/voxa-bench-data for everybody."""
    import os
    import subprocess
    import sys

    code = ("from voxatest import offline; from voxa.bench import render; "
            "print(offline.DEFAULT_DATA_ROOT, render.DEFAULT_DATA_ROOT)")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "HOME": str(tmp_path)},
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == [str(tmp_path / "voxa-bench-data")] * 2


def test_an_echo_case_has_her_playback_as_the_reference():
    """Her own echo with a silent reference is a stranger reading her sentence aloud: the
    gate then failed on whatever Whisper made of it ("Voxa, the capital and friends in Paris.")."""
    import numpy as np

    from voxatest.offline import SR
    from voxatest.paused import ECHO_DELAY_SECONDS, echo_clip

    voice = np.random.default_rng(1).normal(0, 0.1, SR).astype(np.float32)
    mic, ref = echo_clip(voice)
    assert mic.size == ref.size
    assert float(np.abs(ref).max()) <= 1.0 and float(np.mean(ref * ref)) > 1e-4
    lag = int(ECHO_DELAY_SECONDS * SR)
    played, heard = ref[:-lag], mic[lag:].astype(np.float32) / 32768.0
    assert np.corrcoef(played, heard)[0, 1] > 0.99
