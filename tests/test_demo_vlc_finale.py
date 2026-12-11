"""Explicit VLC finale path (vdemo03): verified playback, never a silent browser swap.

Everything here is faked: yt-dlp resolution, the installed VLC variant, the spawn and the MPRIS
observation. The browser fallback is watched in every test, so none can pass by swapping a failed
explicit VLC request for a browser page. The MPRIS wait proves the player is playing, not that
picture and sound are correct; that check stays manual.
"""

from __future__ import annotations

import shutil

import pytest

from voxa.agent.player import MprisPlayer, VlcPlayer, vlc_variant
from voxa.agent.result import ToolResult
from voxa.agent.tools import media as media_tools
from voxa.agent.tools.media import (
    PLAYBACK_POLL_SECONDS,
    PLAYBACK_VERIFY_SECONDS,
    _play_video_handler,
)
from voxa.agent.ytdlp import Media, ResolveError


def _media(title: str = "Lo-fi Beats", video: str | None = "v", audio: str | None = "a") -> Media:
    return Media(title, "uploader", 100, f"https://example/{title}", video, audio, False)


class FakeVlcPlayer:
    def __init__(self, started: bool = True, wait_result: bool = True) -> None:
        self.started = started
        self.wait_result = wait_result
        self.wait_calls: list[tuple[float, float, object]] = []

    def play(self, media: Media) -> bool:
        return self.started

    def wait_until_playing(self, timeout: float, poll: float, cancel=None) -> bool:
        self.wait_calls.append((timeout, poll, cancel))
        if cancel is not None and cancel():
            return False
        return self.wait_result


class UnobservablePlayer:
    """A player that started but exposes no MPRIS observation."""

    def play(self, media: Media) -> bool:
        return True


class ScriptedStatus(MprisPlayer):
    def __init__(self, statuses: list[str], default: str = "") -> None:
        super().__init__("vlc")
        self.statuses = list(statuses)
        self.default = default

    def status(self) -> str:
        return self.statuses.pop(0) if self.statuses else self.default


@pytest.fixture(autouse=True)
def _clean_playback(monkeypatch):
    monkeypatch.setattr(media_tools, "playback_cancel", None)


def _no_fallback(monkeypatch) -> list[dict]:
    """Record every browser fallback call so a test can prove none happened."""
    calls: list[dict] = []

    def fallback(args):
        calls.append(dict(args))
        return ToolResult.success("Playing it in the browser instead.", detail="browser")

    monkeypatch.setattr(media_tools, "play_youtube", fallback)
    return calls


# --- the explicit path: every failure is reported, never swapped ----------------------------------


def test_explicit_vlc_without_vlc_is_reported_never_swapped(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: None)
    resolved: list[str] = []
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: resolved.append(q) or _media())
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "VLC isn't installed, so I can't play that in VLC."
    assert fallback == []  # the browser was never touched
    assert resolved == []  # nothing was resolved for a player that isn't there


def test_explicit_vlc_resolve_error_is_reported(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "flatpak")

    def boom(query, **kw):
        raise ResolveError("nothing playable")

    monkeypatch.setattr(media_tools, "resolve", boom)
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "I couldn't resolve lo-fi beats for VLC: nothing playable."
    assert fallback == []


def test_explicit_vlc_spawn_failure_is_reported(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "flatpak")
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda variant: FakeVlcPlayer(started=False))
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "I couldn't start VLC."
    assert result.detail == "flatpak"
    assert fallback == []


def test_explicit_vlc_without_observation_is_reported(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "native")
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda variant: UnobservablePlayer())
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "VLC started, but I can't observe it to confirm playback."
    assert result.detail == "native"
    assert fallback == []


def test_playback_that_never_begins_is_reported(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "flatpak")
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda variant: FakeVlcPlayer(wait_result=False))
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "VLC started, but playback didn't begin."
    assert fallback == []


def test_verified_playback_succeeds(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "flatpak")
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())
    player = FakeVlcPlayer()
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda variant: player)
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert result.ok
    assert result.speech == "Playing Lo-fi Beats."
    assert result.detail == "flatpak verified; https://example/Lo-fi Beats"
    assert player.wait_calls == [(PLAYBACK_VERIFY_SECONDS, PLAYBACK_POLL_SECONDS, None)]
    assert fallback == []


def test_a_stopped_session_abandons_the_verification_wait(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "vlc_variant", lambda: "flatpak")
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())

    def cancel() -> bool:
        return True

    monkeypatch.setattr(media_tools, "playback_cancel", cancel)
    player = FakeVlcPlayer()
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda variant: player)
    result = _play_video_handler({"query": "lo-fi beats", "player": "vlc"})
    assert not result.ok
    assert result.speech == "VLC started, but playback didn't begin."
    assert player.wait_calls[0][2] is cancel  # the cancel callable reached the wait
    assert fallback == []  # and the browser was never touched


# --- the default path keeps its browser fallback ----------------------------------------------------


def test_default_path_falls_back_when_vlc_cannot_start(monkeypatch):
    fallback = _no_fallback(monkeypatch)
    monkeypatch.setattr(media_tools, "resolve", lambda q, **kw: _media())
    monkeypatch.setattr(media_tools, "_vlc_installed", lambda: True)
    monkeypatch.setattr(media_tools, "VlcPlayer", lambda *a, **kw: FakeVlcPlayer(started=False))
    result = _play_video_handler({"query": "lo-fi beats"})
    assert result.ok  # VLC was not required: the browser fallback is the honest answer
    assert "VLC launch failed" in result.detail
    assert fallback == [{"query": "lo-fi beats"}]


# --- VlcPlayer: the argv of each variant and the spawn result ---------------------------------------


def _spawn_capture(monkeypatch, result: bool = True):
    captured: list[list[str]] = []
    framed: list[int] = []

    def spawn(command):
        captured.append(list(command))
        return result

    monkeypatch.setattr("voxa.agent.player.spawn", spawn)
    monkeypatch.setattr("voxa.agent.tools.windows.frame_vlc_window", lambda: framed.append(1))
    return captured, framed


def test_flatpak_variant_argv(monkeypatch):
    captured, framed = _spawn_capture(monkeypatch)
    player = VlcPlayer("flatpak")
    assert player.play(_media()) is True
    argv = captured[0]
    assert argv[:4] == ["flatpak", "run", "org.videolan.VLC", "--one-instance"]
    assert argv[argv.index("--control") + 1] == "dbus"
    assert "--no-fullscreen" in argv
    assert "--no-qt-video-autoresize" in argv
    assert argv[-2:] == ["--input-slave", "a"]  # video is the main stream, audio the companion
    assert "v" in argv
    assert framed == [1]  # a started video window is framed once


def test_native_variant_argv(monkeypatch):
    captured, framed = _spawn_capture(monkeypatch)
    player = VlcPlayer("native")
    assert player.play(_media()) is True
    argv = captured[0]
    assert argv[0] == "vlc"
    assert "--one-instance" not in argv  # no single-instance plumbing on the native binary
    assert "--control" not in argv
    assert argv[-2:] == ["--input-slave", "a"]
    assert framed == [1]


def test_audio_only_gets_no_video_and_no_framing(monkeypatch):
    captured, framed = _spawn_capture(monkeypatch)
    player = VlcPlayer("flatpak")
    assert player.play(_media(video=None, audio="a")) is True
    argv = captured[0]
    assert "--no-video" in argv
    assert "--input-slave" not in argv
    assert framed == []


def test_spawn_failure_returns_false_and_frames_nothing(monkeypatch):
    captured, framed = _spawn_capture(monkeypatch, result=False)
    player = VlcPlayer("flatpak")
    assert player.play(_media()) is False
    assert framed == []


# --- which VLC this host would start -----------------------------------------------------------------


def test_vlc_variant_prefers_the_flatpak(monkeypatch):
    monkeypatch.setattr("voxa.agent.player._flatpak_app", lambda app_id: True)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/vlc")
    assert vlc_variant() == "flatpak"


def test_vlc_variant_falls_back_to_native(monkeypatch):
    monkeypatch.setattr("voxa.agent.player._flatpak_app", lambda app_id: False)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/vlc")
    assert vlc_variant() == "native"


def test_vlc_variant_without_vlc(monkeypatch):
    monkeypatch.setattr("voxa.agent.player._flatpak_app", lambda app_id: False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert vlc_variant() is None


# --- the bounded MPRIS observation -------------------------------------------------------------------


def test_wait_until_playing_watches_for_playback():
    player = ScriptedStatus(["", "", "Playing"])
    assert player.wait_until_playing(2.0, 0.01) is True


def test_wait_until_playing_counts_paused_as_playing():
    player = ScriptedStatus(["Paused"])
    assert player.wait_until_playing(2.0, 0.01) is True


def test_wait_until_playing_gives_up_at_the_deadline():
    player = ScriptedStatus([], default="")
    assert player.wait_until_playing(0.1, 0.02) is False


def test_wait_until_playing_honours_cancellation():
    player = ScriptedStatus(["Playing"])
    assert player.wait_until_playing(2.0, 0.01, cancel=lambda: True) is False