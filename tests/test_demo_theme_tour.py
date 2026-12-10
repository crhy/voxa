"""Theme tour controls (vdemo02): runtime catalog, observed switches, snapshot/restore.

Every test drives the tour through a fake host: ``voxa.agent.tools.windows._run`` answers cat and
gsettings from an in-memory dict, and ``voxa.agent.tools.themetour._popen`` returns a fake switcher
process. Nothing here touches the real desktop, the real catalog or the real switcher.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time

import pytest

from voxa.agent import intents
from voxa.agent.tools import themetour
from voxa.agent.tools.desktoptheme import _SPACED_ONLY
from voxa.agent.tools.themetour import _apply_index, _step, theme_tour, tour


def _catalog(count: int, names: list[str] | None = None) -> list[dict]:
    """A fixture catalog of any length: ids and names the narration map does not know."""
    return [
        {
            "id": f"fixture-{i}",
            "name": names[i] if names else f"Fixture Theme {i}",
            "gtk_theme": f"Fixture-{i}",
        }
        for i in range(count)
    ]


class FakeProcess:
    def __init__(self, desktop: "FakeDesktop", command: list[str]):
        self.desktop = desktop
        self.command = command

    def wait(self, timeout=None):
        return self.desktop._settle(self.command, timeout)


class FakeDesktop:
    """In-memory stand-in for the host: catalog file, index.theme files, gsettings store,
    and the switcher process."""

    def __init__(self, catalog, *, switcher="ok", delay=0.0, index_theme=True, values=None,
                 fail_ids=()):
        self.catalog = catalog
        self.switcher = switcher  # ok | fail | hang | missing
        self.delay = delay
        self.index_theme = index_theme
        self.values = dict(values or {})
        self.fail_ids = set(fail_ids)
        self.calls: list[list[str]] = []
        self.switcher_calls: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.gate = threading.Event()
        self.gate.set()
        self._lock = threading.Lock()

    def run(self, command, check=True):
        self.calls.append(list(command))
        if command[0] == "cat":
            return self._cat(command[1])
        if command[0] == "gsettings":
            return self._gsettings(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def _cat(self, path):
        if path == "/usr/share/spaced-themes/themes.json":
            if self.catalog is None:
                return subprocess.CompletedProcess(["cat", path], 1, "", "missing")
            return subprocess.CompletedProcess(
                ["cat", path], 0, json.dumps({"themes": self.catalog}), ""
            )
        if path.endswith("/index.theme"):
            if not self.index_theme:
                return subprocess.CompletedProcess(["cat", path], 1, "", "missing")
            gtk = path.split("/")[-2]
            return subprocess.CompletedProcess(
                ["cat", path], 0, self._index_theme(gtk), ""
            )
        return subprocess.CompletedProcess(["cat", path], 1, "", "missing")

    @staticmethod
    def _index_theme(gtk):
        return (
            "[X-GNOME-Metatheme]\n"
            f"Name=Fixture\n"
            f"GtkTheme={gtk}\n"
            f"MetacityTheme={gtk}\n"
            f"IconTheme={gtk}-icons\n"
            f"CursorTheme={gtk}-cursors\n"
        )

    def _gsettings(self, command):
        if command[1] == "get":
            key = (command[2], command[3])
            if key not in self.values:
                return subprocess.CompletedProcess(command, 1, "", "no such key")
            return subprocess.CompletedProcess(command, 0, f"'{self.values[key]}'", "")
        if command[1] == "set":
            self.values[(command[2], command[3])] = command[4]
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 1, "", "")

    def popen(self, command):
        self.calls.append(list(command))
        if self.switcher == "missing":
            raise OSError("switcher is not installed")
        self.switcher_calls.append(command[1])
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        return FakeProcess(self, command)

    def _settle(self, command, timeout):
        if self.switcher == "hang":
            raise subprocess.TimeoutExpired(command, timeout or 0)
        if not self.gate.wait(timeout):
            raise subprocess.TimeoutExpired(command, timeout or 0)
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.in_flight -= 1
        if self.switcher == "fail" or self.switcher_calls[-1] in self.fail_ids:
            return 1
        return 0

    def gtk(self):
        return self.values.get(("org.mate.interface", "gtk-theme"), "")

    def switch_count(self):
        return len(self.switcher_calls)


@pytest.fixture(autouse=True)
def _clean_tour(monkeypatch):
    monkeypatch.delenv("VOXA_SIMULATE_ACTIONS", raising=False)
    monkeypatch.setattr(themetour, "SPEAK", None)
    tour.reset()
    yield
    tour.reset()


@pytest.fixture()
def desktop(monkeypatch):
    def make(catalog, **kwargs):
        desk = FakeDesktop(catalog, **kwargs)
        monkeypatch.setattr("voxa.agent.tools.windows._run", desk.run)
        monkeypatch.setattr("voxa.agent.tools.themetour._popen", desk.popen)
        return desk

    return make


# --- runtime catalog: every entry exactly once ---------------------------------------------


@pytest.mark.parametrize("count", [3, 5, 7])
def test_paced_tour_visits_every_theme_exactly_once(desktop, count):
    themes = _catalog(count)
    desk = desktop(themes, values={("org.mate.interface", "gtk-theme"): "Fixture-0"})

    result = theme_tour({"action": "start"})
    assert result.ok
    assert result.speech == f"The theme tour: {count} themes. Now showing {themes[0]['name']}."
    assert desk.switcher_calls == ["fixture-0"]

    for i in range(1, count):
        result = theme_tour({"action": "next"})
        assert result.ok, result.speech
        assert result.speech == f"Now showing {themes[i]['name']}."
        assert desk.switcher_calls[-1] == themes[i]["id"]

    result = theme_tour({"action": "next"})
    assert result.ok
    assert result.speech == f"That's every theme — {count} of them."
    assert desk.switcher_calls == [t["id"] for t in themes]


def test_previous_walks_back(desktop):
    desk = desktop(_catalog(3))
    assert theme_tour({"action": "start"}).ok
    assert theme_tour({"action": "next"}).ok
    assert desk.switcher_calls[-1] == "fixture-1"
    result = theme_tour({"action": "previous"})
    assert result.ok
    assert result.speech == "Now showing Fixture Theme 0."
    assert desk.switcher_calls == ["fixture-0", "fixture-1", "fixture-0"]
    result = theme_tour({"action": "previous"})
    assert result.ok
    assert result.speech == "That's the first theme."
    assert desk.switcher_calls[-1] == "fixture-0"


def test_duplicate_names_are_visited_by_id(desktop):
    desk = desktop(_catalog(3, names=["Spaced Linux Dark", "Spaced Linux Dark", "Fixture Third"]))
    assert theme_tour({"action": "start"}).ok
    assert theme_tour({"action": "next"}).ok
    assert theme_tour({"action": "next"}).ok
    assert desk.switcher_calls == ["fixture-0", "fixture-1", "fixture-2"]


def test_missing_catalog_is_spaced_only(desktop):
    desk = desktop(None)
    result = theme_tour({"action": "start"})
    assert not result.ok
    assert result.speech == _SPACED_ONLY
    assert theme_tour({"action": "list"}).speech == _SPACED_ONLY
    assert theme_tour({"action": "current"}).speech == _SPACED_ONLY
    result = theme_tour({"action": "next"})
    assert not result.ok
    assert "isn't running" in result.speech
    assert desk.switcher_calls == []


def test_missing_index_theme_falls_back_to_catalog_gtk(desktop):
    desk = desktop(_catalog(2), index_theme=False)
    assert theme_tour({"action": "start"}).ok
    assert desk.gtk() == "Fixture-0"
    # metatheme commands fall back to the plain gtk-theme set, nothing else
    assert [c[3] for c in desk.calls if c[0] == "gsettings" and c[1] == "set"] == ["gtk-theme"]


# --- honest failure reporting (the A08 repro) -------------------------------------------------


def test_missing_switcher_is_reported_not_claimed(desktop):
    desk = desktop(_catalog(3), switcher="missing")
    result = theme_tour({"action": "start"})
    assert not result.ok
    assert result.speech == "I couldn't start the switch to Fixture Theme 0."
    assert not tour.active
    result = theme_tour({"action": "next"})
    assert not result.ok
    assert "isn't running" in result.speech
    assert desk.switcher_calls == []


def test_switcher_nonzero_exit_is_reported(desktop):
    desk = desktop(_catalog(3), switcher="fail")
    result = theme_tour({"action": "start"})
    assert not result.ok
    assert result.speech == "The switch to Fixture Theme 0 failed."
    assert not tour.active
    assert desk.gtk() == "Fixture-0"  # the gsettings part ran; the switcher did not confirm


def test_hung_switch_is_not_claimed_done(desktop):
    desk = desktop(_catalog(3), switcher="hang")
    result = theme_tour({"action": "start"})
    assert not result.ok
    assert result.speech == "The switch to Fixture Theme 0 is still finishing; I can't confirm it."
    assert not tour.active


def test_failed_theme_stops_the_tour_never_advancing_past_it(desktop):
    desk = desktop(_catalog(3), fail_ids={"fixture-1"})
    assert theme_tour({"action": "start"}).ok
    result = theme_tour({"action": "next"})
    assert not result.ok
    assert result.speech == "The switch to Fixture Theme 1 failed."
    assert not tour.active
    assert desk.switcher_calls == ["fixture-0", "fixture-1"]


# --- serialization and cancellation ------------------------------------------------------------


def test_stop_cancels_a_pending_switch_and_its_narration(desktop, monkeypatch):
    monkeypatch.setattr(themetour, "SETTLE_SECONDS", 2.0)
    desk = desktop(_catalog(5))
    assert theme_tour({"action": "start"}).ok
    desk.gate.clear()  # hold the next switcher in flight

    results: list = []
    done = threading.Event()

    def step():
        results.append(_step(1))
        done.set()

    thread = threading.Thread(target=step, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2.0
    while desk.in_flight == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert desk.in_flight == 1  # one switcher in flight, holding the switch lock

    tour.halt()  # stop: cancel the pending advance and its narration
    desk.gate.set()
    thread.join(5.0)
    assert done.is_set()
    assert results[0].ok and results[0].speech == ""  # silent: nothing is claimed done
    assert desk.switcher_calls == ["fixture-0", "fixture-1"]  # the in-flight switch did finish
    assert desk.max_in_flight == 1
    assert not tour.active


def test_concurrent_steps_never_overlap_the_switcher(desktop):
    desk = desktop(_catalog(5), delay=0.05)
    assert theme_tour({"action": "start"}).ok
    # The switch lock is in _apply_index: four concurrent applications must queue up, one
    # switcher at a time.
    threads = [threading.Thread(target=_apply_index, args=(i,)) for i in range(1, 5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
    assert desk.max_in_flight == 1
    assert desk.switch_count() == 5


def test_late_completion_after_cancellation_is_not_narrated(desktop, monkeypatch):
    spoken: list[str] = []
    monkeypatch.setattr(themetour, "SPEAK", spoken.append)
    monkeypatch.setattr(themetour, "SETTLE_SECONDS", 2.0)
    desk = desktop(_catalog(3))
    assert theme_tour({"action": "start"}).ok
    desk.gate.clear()

    results: list = []
    done = threading.Event()

    def apply():
        results.append(_apply_index(1))
        done.set()

    thread = threading.Thread(target=apply, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2.0
    while desk.in_flight == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    tour._cancel.set()
    desk.gate.set()
    thread.join(5.0)
    assert done.is_set()
    assert results[0] == (False, "")
    assert spoken == []
    assert tour.applied is not None  # the desktop really is themed; conflict policy still knows


# --- pause / resume / timed progression --------------------------------------------------------


def test_pause_holds_and_resume_continues(desktop):
    desk = desktop(_catalog(3))
    assert theme_tour({"action": "start"}).ok
    assert theme_tour({"action": "pause"}).speech == "Tour paused."
    result = theme_tour({"action": "next"})
    assert result.ok
    assert result.speech == "The tour is paused. Say resume the theme tour."
    assert desk.switcher_calls == ["fixture-0"]  # nothing moved while paused
    assert theme_tour({"action": "resume"}).speech == "Tour resumed."
    assert theme_tour({"action": "next"}).ok
    assert desk.switcher_calls == ["fixture-0", "fixture-1"]
    assert theme_tour({"action": "pause"}).speech == "Tour paused."
    assert theme_tour({"action": "pause"}).speech == "The tour is already paused."
    assert theme_tour({"action": "resume"}).speech == "Tour resumed."
    assert theme_tour({"action": "resume"}).speech == "The tour is already running."


def test_timed_tour_advances_by_itself_and_finishes(desktop, monkeypatch):
    spoken: list[str] = []
    monkeypatch.setattr(themetour, "SPEAK", spoken.append)
    desk = desktop(_catalog(3))
    result = theme_tour({"action": "start", "dwell": "0.02"})
    assert result.ok
    # The last narration is spoken after _step marks the tour finished, so wait for the
    # spoken lines, not the flag.
    deadline = time.monotonic() + 5.0
    while len(spoken) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert tour.finished
    assert desk.switcher_calls == ["fixture-0", "fixture-1", "fixture-2"]
    assert spoken == [
        "Now showing Fixture Theme 1.",
        "Now showing Fixture Theme 2.",
        "That's every theme — 3 of them.",
    ]


def test_timed_tour_parks_on_pause_and_continues_on_resume(desktop, monkeypatch):
    spoken: list[str] = []
    monkeypatch.setattr(themetour, "SPEAK", spoken.append)
    desk = desktop(_catalog(3))
    tour.snapshot = {}
    tour.active = True
    tour.paused = True

    def resume_soon():
        tour.paused = False
        tour._resume.set()

    threading.Timer(0.1, resume_soon).start()
    thread = threading.Thread(target=themetour._tour_loop, args=(0.01,), daemon=True)
    thread.start()
    thread.join(5.0)
    assert not thread.is_alive()  # the resume released the parked loop
    assert tour.finished
    assert desk.switcher_calls == ["fixture-0", "fixture-1", "fixture-2"]
    assert spoken == [
        "Now showing Fixture Theme 0.",
        "Now showing Fixture Theme 1.",
        "Now showing Fixture Theme 2.",
        "That's every theme — 3 of them.",
    ]


# --- snapshot / restore ------------------------------------------------------------------------


def test_stop_restores_the_recorded_starting_theme(desktop):
    desk = desktop(_catalog(3), values={("org.mate.interface", "gtk-theme"): "Fixture-1"})
    assert theme_tour({"action": "start"}).ok
    assert desk.gtk() == "Fixture-0"
    assert theme_tour({"action": "next"}).ok
    assert desk.gtk() == "Fixture-1"  # back on the starting theme by catalog position
    result = theme_tour({"action": "stop"})
    assert result.ok
    assert result.speech == "Back to the theme you started with."
    assert desk.gtk() == "Fixture-1"
    assert not tour.active
    assert desk.switcher_calls == ["fixture-0", "fixture-1", "fixture-1"]


def test_restore_without_a_snapshot_fails_clearly(desktop):
    desk = desktop(_catalog(3))
    result = theme_tour({"action": "restore"})
    assert not result.ok
    assert result.speech == "I didn't record a starting theme to go back to."


def test_restore_handles_a_starting_theme_outside_the_catalog(desktop):
    desk = desktop(_catalog(3), values={("org.mate.interface", "gtk-theme"): "CustomDark"})
    assert theme_tour({"action": "start"}).ok
    assert desk.gtk() == "Fixture-0"
    result = theme_tour({"action": "stop"})
    assert result.ok
    assert result.speech == "Back to the theme you started with."
    assert desk.gtk() == "CustomDark"
    assert desk.switcher_calls == ["fixture-0"]  # no catalog theme to switch back to


def test_stop_restores_layout_settings_from_the_snapshot(desktop):
    desk = desktop(
        _catalog(2),
        values={
            ("org.mate.interface", "gtk-theme"): "Fixture-0",
            ("org.mate.panel", "default-layout"): "custom-layout",
        },
    )
    assert theme_tour({"action": "start"}).ok
    assert theme_tour({"action": "stop"}).ok
    assert desk.values[("org.mate.panel", "default-layout")] == "custom-layout"
    restores = [c for c in desk.calls if c[0] == "gsettings" and c[1] == "set"]
    assert any(c[2] == "org.mate.panel" and c[4] == "custom-layout" for c in restores)


def test_a_users_own_theme_change_is_never_overwritten(desktop):
    desk = desktop(_catalog(3), values={("org.mate.interface", "gtk-theme"): "Fixture-0"})
    assert theme_tour({"action": "start"}).ok
    desk.values[("org.mate.interface", "gtk-theme")] = "UserPicked"
    result = theme_tour({"action": "next"})
    assert result.ok
    assert result.speech == "You changed the theme yourself, so I stopped the tour."
    assert not tour.active
    assert desk.switcher_calls == ["fixture-0"]  # the tour did not switch again
    assert desk.gtk() == "UserPicked"
    result = theme_tour({"action": "restore"})
    assert result.ok
    assert result.speech == "You changed the theme yourself, so I left it alone."
    assert desk.gtk() == "UserPicked"


# --- list / current ---------------------------------------------------------------------------


def test_list_names_every_installed_theme(desktop):
    desk = desktop(_catalog(3))
    result = theme_tour({"action": "list"})
    assert result.ok
    assert result.speech == "There are 3 themes: Fixture Theme 0, Fixture Theme 1, Fixture Theme 2."


def test_current_names_the_installed_theme(desktop):
    desk = desktop(_catalog(3), values={("org.mate.interface", "gtk-theme"): "Fixture-2"})
    result = theme_tour({"action": "current"})
    assert result.ok
    assert result.speech == "The desktop theme is Fixture Theme 2."


def test_current_reports_a_theme_outside_the_catalog(desktop):
    desk = desktop(_catalog(3), values={("org.mate.interface", "gtk-theme"): "CustomDark"})
    result = theme_tour({"action": "current"})
    assert result.ok
    assert result.speech == "The desktop is using CustomDark, which isn't in the theme catalog."


def test_unknown_control_is_refused(desktop):
    desktop(_catalog(3))
    result = theme_tour({"action": "explode"})
    assert not result.ok
    assert result.speech == "I don't know that theme tour control."


# --- the production router ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cue", "action", "dwell"),
    [
        ("start the theme tour", "start", ""),
        ("start the tour", "start", ""),
        ("tour the themes", "start", ""),
        ("show me every theme", "start", ""),
        ("start the theme tour and move on every 15 seconds", "start", "15"),
        ("next theme", "next", None),
        ("go to the next theme", "next", None),
        ("previous theme", "previous", None),
        ("pause the theme tour", "pause", None),
        ("hold the tour", "pause", None),
        ("resume the theme tour", "resume", None),
        ("continue the tour", "resume", None),
        ("stop the theme tour", "stop", None),
        ("cancel the theme tour", "stop", None),
        ("list the themes", "list", None),
        ("what themes are there", "list", None),
        ("how many themes do you have", "list", None),
        ("what theme is on", "current", None),
        ("which desktop theme is current", "current", None),
        ("restore my theme", "restore", None),
        ("put my desktop theme back", "restore", None),
    ],
)
def test_router_sends_tour_cues_to_theme_tour(cue, action, dwell):
    result = intents.route(cue)
    assert result is not None and result.tool == "theme_tour", f"{cue!r} did not reach theme_tour"
    assert result.args["action"] == action
    if dwell is not None:
        assert result.args["dwell"] == dwell


def test_router_keeps_theme_switch_and_media_cues_out_of_the_tour():
    result = intents.route("change to the windows xp theme")
    assert result is not None and result.tool == "change_theme"
    assert result.args["name"] == "windows xp"

    result = intents.route("next track")
    assert result is None or result.tool != "theme_tour"

    result = intents.route("pause the music")
    assert result is None or result.tool != "theme_tour"

    result = intents.route("stop the video")
    assert result is None or result.tool != "theme_tour"