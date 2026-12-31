"""Other apps' sound down on the wake word, back up after (crhy/voxa#72 item 6).

A fake pactl stands in for the sound server: nothing here changes a real volume
(rhY: tests must never touch his system volume).
"""

from __future__ import annotations

import json
import subprocess

from voxa.musicduck import DUCK_FRACTION, MusicDucker, parse_streams

FULL = 65536
OWN_PID = 4242


class FakePactl:
    """sink-inputs held in memory; records every set-sink-input-volume and any sink/mute call."""

    def __init__(self, streams: list[dict]) -> None:
        self.streams = {str(s["index"]): s for s in streams}
        self.sets: list[tuple[str, tuple[int, ...]]] = []
        self.forbidden: list[list[str]] = []

    def __call__(self, cmd, **_kw):
        args = list(cmd)
        args = args[args.index("pactl") + 1 :]
        if args[:1] in (["set-sink-volume"], ["set-sink-mute"], ["set-sink-input-mute"], ["set-default-sink"]):
            self.forbidden.append(args)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if args == ["-f", "json", "list", "sink-inputs"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(list(self.streams.values())), "")
        if args[0] == "set-sink-input-volume":
            index, values = args[1], tuple(int(v) for v in args[2:])
            self.sets.append((index, values))
            stream = self.streams[index]
            for channel, value in zip(stream["volume"], values, strict=False):
                stream["volume"][channel]["value"] = value
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "unknown")

    def volume(self, index: str) -> tuple[int, ...]:
        return tuple(ch["value"] for ch in self.streams[index]["volume"].values())


def _stream(index: int, app: str, value: int = FULL, *, pid: int = 1, corked: bool = False, **props) -> dict:
    return {
        "index": index,
        "corked": corked,
        "volume": {"front-left": {"value": value}, "front-right": {"value": value}},
        "properties": {"application.name": app, "application.process.id": str(pid), **props},
    }


def _ducker(tmp_path, fake) -> MusicDucker:
    return MusicDucker(tmp_path / "voxa" / "music-duck.json", runner=fake, own_pid=OWN_PID)


def test_other_apps_go_down_and_come_back(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player"), _stream(9, "Brave", value=40000)])
    ducker = _ducker(tmp_path, fake)
    assert ducker.duck() == 2
    assert fake.volume("7") == (int(FULL * DUCK_FRACTION),) * 2
    assert fake.volume("9") == (int(40000 * DUCK_FRACTION),) * 2
    assert ducker.restore() == 2
    assert fake.volume("7") == (FULL, FULL)
    assert fake.volume("9") == (40000, 40000)
    assert not fake.forbidden, "the system volume, a sink or a mute was touched"


def test_her_own_sound_is_never_ducked(tmp_path) -> None:
    fake = FakePactl(
        [
            _stream(1, "python3", pid=OWN_PID),
            _stream(2, "Voxa"),
            _stream(3, "python3", **{"pipewire.access.portal.app_id": "io.github.crhy.Voxa"}),
            _stream(4, "VLC media player"),
        ]
    )
    ducker = _ducker(tmp_path, fake)
    assert ducker.duck() == 1
    assert [index for index, _ in fake.sets] == ["4"]


def test_paused_and_silent_streams_are_left_alone(tmp_path) -> None:
    fake = FakePactl([_stream(5, "Spotify", corked=True), _stream(6, "mpv", value=0)])
    assert _ducker(tmp_path, fake).duck() == 0
    assert fake.sets == []


def test_a_second_wake_word_does_not_duck_twice(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player")])
    ducker = _ducker(tmp_path, fake)
    ducker.duck()
    assert ducker.duck() == 0
    assert fake.volume("7") == (int(FULL * DUCK_FRACTION),) * 2


def test_a_volume_the_user_set_meanwhile_is_kept(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player")])
    ducker = _ducker(tmp_path, fake)
    ducker.duck()
    fake.streams["7"]["volume"]["front-left"]["value"] = 10000  # he turned VLC down himself
    fake.streams["7"]["volume"]["front-right"]["value"] = 10000
    assert ducker.restore() == 0
    assert fake.volume("7") == (10000, 10000)


def test_a_stream_that_ended_is_skipped(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player")])
    ducker = _ducker(tmp_path, fake)
    ducker.duck()
    del fake.streams["7"]
    assert ducker.restore() == 0


def test_the_originals_are_on_disk_before_any_volume_changes(tmp_path) -> None:
    order: list[str] = []
    fake = FakePactl([_stream(7, "VLC media player")])
    state = tmp_path / "voxa" / "music-duck.json"

    def runner(cmd, **kw):
        if "set-sink-input-volume" in cmd:
            order.append("state saved" if state.exists() else "state MISSING")
        return fake(cmd, **kw)

    MusicDucker(state, runner=runner, own_pid=OWN_PID).duck()
    assert order == ["state saved"]


def test_a_crashed_run_is_undone_at_the_next_start(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player")])
    _ducker(tmp_path, fake).duck()  # ... and the process dies here
    assert fake.volume("7") != (FULL, FULL)
    assert _ducker(tmp_path, fake).restore_leftover() == 1
    assert fake.volume("7") == (FULL, FULL)
    assert not (tmp_path / "voxa" / "music-duck.json").exists()


def test_restore_after_a_clean_finish_leaves_no_state(tmp_path) -> None:
    fake = FakePactl([_stream(7, "VLC media player")])
    ducker = _ducker(tmp_path, fake)
    ducker.duck()
    ducker.restore()
    assert not (tmp_path / "voxa" / "music-duck.json").exists()
    assert _ducker(tmp_path, fake).restore_leftover() == 0


def test_no_sound_server_means_nothing_happens(tmp_path) -> None:
    def broken(cmd, **_kw):
        raise OSError("no pactl")

    ducker = MusicDucker(tmp_path / "d.json", runner=broken, own_pid=OWN_PID)
    assert ducker.duck() == 0
    assert ducker.restore() == 0


def test_parse_handles_garbage() -> None:
    assert parse_streams("not json", OWN_PID) == []
    assert parse_streams("{}", OWN_PID) == []


def test_the_setting_defaults_on() -> None:
    from voxa.config import Settings

    assert Settings().duck_music_on_wake is True


def test_the_window_ducks_on_her_name_and_restores_once_she_is_done(monkeypatch) -> None:
    """The wake hook ducks once; the tick restores after 2.5 s with nothing spoken or running."""
    import threading
    import types

    from voxa import pipeline_mixin

    calls: list[str] = []

    class Ducker:
        def duck(self):
            calls.append("duck")

        def restore(self):
            calls.append("restore")

    monkeypatch.setattr(pipeline_mixin.GLib, "timeout_add", lambda ms, fn: 1)
    started: list[threading.Thread] = []
    real_start = threading.Thread.start

    def start(self):
        started.append(self)
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    win = types.SimpleNamespace(
        settings=types.SimpleNamespace(duck_music_on_wake=True), _speaking=None, _query_task_id=None
    )
    win._ducker = Ducker()
    for name in ("_music_ducker", "_duck_music_for_turn", "_duck_tick", "_DUCK_IDLE_S", "_DUCK_MAX_S"):
        attr = getattr(pipeline_mixin.VoicePipelineMixin, name)
        setattr(win, name, types.MethodType(attr, win) if callable(attr) else attr)
    win._duck_music_for_turn()
    win._duck_music_for_turn()  # a second wake word in the same exchange
    for t in started:
        t.join(1)
    assert calls == ["duck"]
    win._speaking = object()  # she answers: stays ducked
    assert all(win._duck_tick() for _ in range(10))
    win._speaking = None
    results = [win._duck_tick() for _ in range(5)]
    assert results[-1] is False and results[:4] == [True] * 4
    for t in started:
        t.join(1)
    assert calls == ["duck", "restore"]


def test_the_switch_off_means_no_duck(monkeypatch) -> None:
    import types

    from voxa import pipeline_mixin

    win = types.SimpleNamespace(settings=types.SimpleNamespace(duck_music_on_wake=False))
    win._music_ducker = lambda: (_ for _ in ()).throw(AssertionError("ducked although switched off"))
    pipeline_mixin.VoicePipelineMixin._duck_music_for_turn(win)
