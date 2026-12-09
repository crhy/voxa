#!/usr/bin/env python3
"""vx30: Voxa cold-start time and memory, measured (crhy/voxa#75).

Launches the real application from this checkout under Xvfb with the network and
the AI brains stubbed - nothing is downloaded - and records, per launch:

  first frame   process start until the main window is mapped on screen
  ready         process start until the app announces itself ready
  peak RSS      the process high-water resident set (VmHWM, kB)
  idle RSS      resident set after --idle seconds with no interaction (kB)

and, separately, the import time of every top-level module via
``python -X importtime``. Each launch is measured --runs times (default 3) and
the medians are printed, so a BEFORE table and an AFTER table can be compared.

The stubs keep the measurement honest and quiet: WhisperService reports ready
without loading a model, no AI server is started, hardware/device/catalog
probing, the voice-server supervisor and the fact-base start-up thread are
skipped, and the welcome flow is off. What is NOT stubbed is exactly what this
task measures: the module import tree, GTK/libadwaita init and the window
build, so lazy-import work shows up here.

Run it from the checkout with the app venv on PYTHONPATH, the same way the gate
runs the suite, e.g.::

    PYTHONPATH=/Voxa/.venv/lib/python3.14/site-packages \
        /usr/bin/python3 tools/startup_profile.py

    python3 tools/startup_profile.py --runs 1 --idle 5    # quick smoke
    python3 tools/startup_profile.py --child ...          # one launch (runner)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_IMPORTTIME_RE = re.compile(r"import time:\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+)")


def _mem_field_kb(field: str) -> int:
    """One field of /proc/self/status in kB, 0 when it is unreadable."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _child(out_path: str, idle_seconds: float) -> int:
    """One measured launch: stub the network/brains, run the app, report."""
    t0 = time.monotonic()
    milestones: dict[str, float] = {}
    finished = {"done": False}
    state: dict[str, object] = {"app": None}

    def record(name: str) -> None:
        if name not in milestones:
            milestones[name] = time.monotonic() - t0
            print(f"MILESTONE {name} {milestones[name]:.6f}", flush=True)

    def finish() -> bool:
        if finished["done"]:
            return False
        finished["done"] = True
        result = {
            "milestones_s": dict(milestones),
            "peak_rss_kb": _mem_field_kb("VmHWM"),
            "idle_rss_kb": _mem_field_kb("VmRSS"),
            "idle_seconds": idle_seconds,
        }
        Path(out_path).write_text(json.dumps(result), encoding="utf-8")
        print("RESULT " + json.dumps(result), flush=True)
        app = state.get("app")
        if app is not None:
            app.quit()
        return False

    os.environ.setdefault("GSK_RENDERER", "cairo")
    os.environ.setdefault("PULSE_SERVER", "unix:/nonexistent-voxa-startup-profile")
    os.environ.setdefault("VOXA_NO_WELCOME", "1")
    os.environ.setdefault("FACTBASE_DIR", tempfile.mkdtemp(prefix="voxa-profile-factbase-"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

    sys.path.insert(0, str(REPO_ROOT))
    import gi

    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import GLib

    import voxa.factsdb as factsdb
    import voxa.window as window_mod
    from voxa.application import VoxaApplication
    from voxa.transcription import WhisperService

    MainWindow = window_mod.MainWindow

    def stub_load_async(self: WhisperService, model_name, on_ready, on_error) -> None:
        self._model = object()
        self._model_name = model_name
        on_ready(model_name, "startup-profile")

    WhisperService.load_async = stub_load_async
    factsdb.start_factbase = lambda *args, **kwargs: None
    window_mod.ensure_local_voice_server = lambda voice: ""
    for name in (
        "_detect_hardware_async",
        "_refresh_ollama_models",
        "_refresh_devices",
        "_start_ai_server_async",
        "_restart_ai_server_async",
        "_stop_ai_server_async",
    ):
        setattr(MainWindow, name, lambda *args, **kwargs: None)

    original_init = MainWindow.__init__

    def traced_init(self, application) -> None:
        original_init(self, application)
        record("constructed")
        self.connect("map", lambda *_args: record("first_frame"))

    MainWindow.__init__ = traced_init

    original_whisper_ready = MainWindow._on_whisper_ready

    def traced_whisper_ready(self, name, backend, generation=None):
        outcome = original_whisper_ready(self, name, backend, generation)
        record("ready")
        GLib.timeout_add_seconds(max(1, int(round(idle_seconds))), finish)
        return outcome

    MainWindow._on_whisper_ready = traced_whisper_ready

    original_activate = VoxaApplication.do_activate

    def traced_activate(self) -> None:
        original_activate(self)
        record("presented")

    VoxaApplication.do_activate = traced_activate

    app = VoxaApplication()
    state["app"] = app
    GLib.timeout_add_seconds(max(1, int(round(idle_seconds))) + 45, finish)
    app.run(["voxa-startup-profile"])
    if not finished["done"]:
        finish()
    return 0


def _launch_once(idle_seconds: float) -> dict | None:
    """Run one child launch under a private D-Bus session and Xvfb; parse it."""
    with tempfile.NamedTemporaryFile(prefix="voxa-startup-", suffix=".json", delete=False) as handle:
        out_path = handle.name
    env = os.environ.copy()
    command = [
        "dbus-run-session",
        "--",
        "xvfb-run",
        "-a",
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--out",
        out_path,
        "--idle",
        str(idle_seconds),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=int(idle_seconds) + 240,
        )
    except subprocess.TimeoutExpired:
        return None
    finally:
        Path(out_path).unlink(missing_ok=True)
    result: dict = {"returncode": completed.returncode, "milestones_s": {}, "stderr_tail": ""}
    for line in completed.stdout.splitlines():
        if line.startswith("MILESTONE "):
            parts = line.split()
            if len(parts) == 3:
                try:
                    result["milestones_s"][parts[1]] = float(parts[2])
                except ValueError:
                    pass
        elif line.startswith("RESULT "):
            try:
                result.update(json.loads(line[len("RESULT ") :]))
            except json.JSONDecodeError:
                pass
    if completed.returncode != 0:
        result["stderr_tail"] = completed.stderr[-800:]
    return result


def _importtime_once() -> dict:
    """One ``python -X importtime`` run of the app's import chain; parse it."""
    env = os.environ.copy()
    env["GSK_RENDERER"] = "cairo"
    completed = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import voxa.application"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    rows = []
    for line in completed.stderr.splitlines():
        match = _IMPORTTIME_RE.search(line)
        if match:
            rows.append((int(match.group(1)), int(match.group(2)), match.group(3)))
    total = next((cum for _self, cum, name in rows if name == "voxa.application"), 0)
    top = sorted(rows, key=lambda row: -row[0])[:12]
    return {"total_us": total, "top": top}


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3, help="measured launches (default 3)")
    parser.add_argument("--idle", type=float, default=60.0, help="idle seconds before the RSS sample")
    parser.add_argument("--child", action="store_true", help="run one measured launch (used by the runner)")
    parser.add_argument("--out", default="", help="child result file")
    parser.add_argument("--json", action="store_true", help="print the raw medians as JSON")
    args = parser.parse_args()

    if args.child:
        return _child(args.out, args.idle)

    launches = []
    for _ in range(max(1, args.runs)):
        launch = _launch_once(args.idle)
        if launch is not None:
            launches.append(launch)
    imports = [_importtime_once() for _ in range(max(1, args.runs))]

    def metric(name: str) -> list[float]:
        return [launch["milestones_s"].get(name, float("nan")) for launch in launches]

    def metric_present(name: str) -> list[float]:
        return [value for value in metric(name) if value == value]

    summary = {
        "runs": len(launches),
        "first_frame_s": _median(metric_present("first_frame")),
        "ready_s": _median(metric_present("ready")),
        "peak_rss_kb": _median([launch.get("peak_rss_kb", 0) for launch in launches]),
        "idle_rss_kb": _median([launch.get("idle_rss_kb", 0) for launch in launches]),
        "import_total_us": _median([run["total_us"] for run in imports]),
        "import_top": imports[0]["top"] if imports else [],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"vx30 startup profile: {summary['runs']} launches, --idle {args.idle:g}s")
    print(f"  time to first frame : {summary['first_frame_s']:.3f} s")
    print(f"  time to ready       : {summary['ready_s']:.3f} s")
    print(f"  peak RSS            : {summary['peak_rss_kb'] / 1024:.1f} MiB")
    print(f"  idle RSS (after idle): {summary['idle_rss_kb'] / 1024:.1f} MiB")
    print(f"  import total        : {summary['import_total_us'] / 1000:.1f} ms")
    print("  heaviest imports (self time):")
    for self_us, _cum, name in summary["import_top"]:
        print(f"    {self_us / 1000:7.1f} ms  {name}")
    for launch in launches:
        if launch.get("returncode") != 0:
            print(f"  !! launch exit {launch.get('returncode')}:\n{launch.get('stderr_tail', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())