from __future__ import annotations

from voxa import apps
from voxa.agent.intents import route
from voxa.agent.tools import localmusic as lm


def test_route_play_spotify_variants():
    for phrase in (
        "play radiohead on spotify",
        "play radiohead in spotify",
        "play radiohead with spotify",
        "play radiohead using spotify",
    ):
        result = route(phrase)
        assert result is not None, phrase
        assert result.tool == "play_on_app", phrase
        assert result.args == {"query": "radiohead", "app": "spotify"}, phrase


def test_route_open_spotify_still_open_app():
    result = route("open spotify")
    assert result is not None
    assert result.tool == "open_app"
    assert result.args == {"name": "spotify"}


def test_route_other_not_an_app_members_stay_excluded():
    for phrase in ("play radiohead on youtube music", "play radiohead on radio", "play radiohead on tv"):
        result = route(phrase)
        assert result is None or result.tool != "play_on_app", phrase


def _capture_launch(monkeypatch):
    launched: list[tuple[apps.DesktopApp, tuple[str, ...]]] = []

    def fake_launch(app: apps.DesktopApp, files=()):
        launched.append((app, tuple(files)))
        return True

    monkeypatch.setattr(apps, "launch", fake_launch)
    return launched


def test_streaming_installed_launches_search_uri(monkeypatch):
    fake = apps.DesktopApp(name="Spotify", path="/fake/spotify.desktop")
    monkeypatch.setattr(apps, "list_apps", lambda: [fake])
    monkeypatch.setattr(apps, "match_app", lambda q, a: fake)
    launched = _capture_launch(monkeypatch)
    result = lm.play_on_app({"query": "boz skaggs", "app": "spotify"})
    assert result.ok
    assert len(launched) == 1
    app, files = launched[0]
    assert app is fake
    assert len(files) == 1
    uri = files[0]
    assert uri.startswith("spotify:search:")
    assert uri == "spotify:search:boz%20skaggs"
    assert result.detail == uri


def test_streaming_not_installed_fails_without_launch(monkeypatch):
    monkeypatch.setattr(apps, "list_apps", lambda: [])
    monkeypatch.setattr(apps, "match_app", lambda q, a: None)
    monkeypatch.setattr(lm, "_spotify_installed", lambda: False)
    launched = _capture_launch(monkeypatch)
    spawned: list[list[str]] = []
    monkeypatch.setattr(lm, "spawn", lambda command: spawned.append(list(command)) or True)
    result = lm.play_on_app({"query": "radiohead", "app": "spotify"})
    assert not result.ok
    assert "couldn't open Spotify" in result.speech
    assert launched == []
    assert spawned == []


def test_streaming_falls_back_to_spotify_binary(monkeypatch):
    monkeypatch.setattr(apps, "list_apps", lambda: [])
    monkeypatch.setattr(apps, "match_app", lambda q, a: None)
    monkeypatch.setattr(lm, "_spotify_installed", lambda: True)
    spawned: list[list[str]] = []
    monkeypatch.setattr(lm, "spawn", lambda command: spawned.append(list(command)) or True)
    result = lm.play_on_app({"query": "radiohead", "app": "spotify"})
    assert result.ok
    assert spawned == [["spotify", "spotify:search:radiohead"]]
    assert result.detail == "spotify:search:radiohead"


def test_streaming_binary_spawn_failure_is_reported(monkeypatch):
    monkeypatch.setattr(apps, "list_apps", lambda: [])
    monkeypatch.setattr(apps, "match_app", lambda q, a: None)
    monkeypatch.setattr(lm, "_spotify_installed", lambda: True)
    monkeypatch.setattr(lm, "spawn", lambda command: False)
    result = lm.play_on_app({"query": "radiohead", "app": "spotify"})
    assert not result.ok
    assert "couldn't open Spotify" in result.speech


def test_local_folder_play_on_app_unchanged(monkeypatch):
    fake_app = apps.DesktopApp(name="Audacious", path="/fake.desktop")
    monkeypatch.setattr(apps, "list_apps", lambda: [fake_app])
    monkeypatch.setattr(apps, "match_app", lambda q, a: fake_app)
    launched = _capture_launch(monkeypatch)
    monkeypatch.setattr(lm, "_music_files", lambda: ("/m", ["/m/Boz Skaggs/track.mp3"]))
    result = lm.play_on_app({"query": "boz skaggs", "app": "audacious"})
    assert result.ok
    assert len(launched) == 1
    assert launched[0][1] == ("/m/Boz Skaggs/track.mp3",)