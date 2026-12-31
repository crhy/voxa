from __future__ import annotations

import urllib.parse

from voxa import apps
from voxa.agent.host import spawn
from voxa.agent.localmusic import STREAMING_APPS, pick_tracks
from voxa.agent.player import AudaciousPlayer, VlcPlayer, active_player, music_player
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import windows

# The longest a step may take (crhy/voxa#161): listing the music folder runs three host
# commands, listing the installed programs and launching one are each one more.
MUSIC_SEARCH_WORK_SECONDS = 3 * windows.WINDOW_COMMAND_TIMEOUT
LIST_APPS_WORK_SECONDS = apps.LIST_APPS_TIMEOUT
LAUNCH_WORK_SECONDS = apps.LAUNCH_TIMEOUT
PLAY_ON_APP_WORK_SECONDS = LIST_APPS_WORK_SECONDS + MUSIC_SEARCH_WORK_SECONDS + LAUNCH_WORK_SECONDS
RESUME_APP_WORK_SECONDS = LIST_APPS_WORK_SECONDS + LAUNCH_WORK_SECONDS


def _music_files() -> tuple[str, list[str]]:
    from voxa.agent.tools.windows import _run

    home = _run(["sh", "-c", 'printf %s "$HOME"'], check=False).stdout.strip()
    root = _run(["xdg-user-dir", "MUSIC"], check=False).stdout.strip()
    if not root or root.rstrip("/") == home.rstrip("/"):
        root = f"{home}/Music"
    lines = _run(["find", root, "-maxdepth", "4", "-type", "f"], check=False).stdout.splitlines()
    return (root, lines)


def _spotify_search_uri(query: str) -> str:
    return "spotify:search:" + urllib.parse.quote(query.strip(), safe="")


def _spotify_installed() -> bool:
    from voxa.agent.tools.windows import _run

    probe = _run(["sh", "-c", 'command -v "$1"', "sh", "spotify"], check=False)
    return probe.returncode == 0


def _play_spotify(query: str) -> ToolResult:
    """Open the Spotify desktop player with a search URI; never the web player."""
    uri = _spotify_search_uri(query)
    app = apps.match_app("spotify", apps.list_apps())
    if app is not None:
        if apps.launch(app, (uri,)) is False:
            return ToolResult.failure("I couldn't open Spotify.")
        return ToolResult.success(f"Playing {query} on Spotify.", detail=uri)
    if not _spotify_installed():
        return ToolResult.failure(
            "I couldn't open Spotify. I couldn't find Spotify on this computer."
        )
    if not spawn(["spotify", uri]):
        return ToolResult.failure("I couldn't open Spotify.")
    return ToolResult.success(f"Playing {query} on Spotify.", detail=uri)


def play_on_app(args: dict[str, str]) -> ToolResult:
    spoken = apps.clean_spoken_app_name(args["app"])
    if spoken.casefold() in STREAMING_APPS:
        return _play_spotify(args["query"])
    app = apps.match_app(spoken, apps.list_apps())
    if app is None:
        return ToolResult.failure(f"I couldn't find an app called {args['app']}.")
    root, files = _music_files()
    tracks = pick_tracks(args["query"], root, files)
    if not tracks:
        return ToolResult.failure(f"I couldn't find {args['query']} in your Music folder.")
    if apps.launch(app, tracks) is False:
        return ToolResult.failure(f"I couldn't open {app.name}.")
    return ToolResult.success(f"Playing {args['query']} in {app.name}.", detail=f"{len(tracks)} files")


def play_local_music(query: str) -> ToolResult | None:
    """Play a matching Music-folder track, or let the caller try online media."""
    root, files = _music_files()
    tracks = pick_tracks(query, root, files)
    if not tracks:
        return None
    player = active_player() or music_player()
    player.play_files(tracks)
    return ToolResult.success(
        f"Playing {query} from your Music folder.", detail=f"{len(tracks)} files"
    )


def resume_app(args: dict[str, str]) -> ToolResult:
    """Resume the playlist already loaded in a named media player."""
    spoken = apps.clean_spoken_app_name(args["app"])
    key = spoken.casefold()
    player = None
    display_name = spoken
    if "audacious" in key:
        player = AudaciousPlayer()
        display_name = "Audacious"
    elif key == "vlc" or "vlc media player" in key:
        player = VlcPlayer()
        display_name = "VLC"
    if player is not None and player.status() in ("Playing", "Paused", "Stopped"):
        player.resume()
        return ToolResult.success(f"Playing the loaded playlist in {display_name}.")

    app = apps.match_app(spoken, apps.list_apps())
    if app is None:
        return ToolResult.failure(f"I couldn't find an app called {args['app']}.")
    if apps.launch(app) is False:
        return ToolResult.failure(f"I couldn't open {app.name}.")
    return ToolResult.success(f"Opened {app.name}. Its loaded playlist is ready.")


def local_music_tools() -> list[Tool]:
    return [
        work_tool(
            name="play_on_app",
            description="Play music from the user's Music folder in a named desktop app.",
            parameters={"query": "what to play", "app": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=play_on_app,
            required=("query", "app"),
            work_seconds=PLAY_ON_APP_WORK_SECONDS,
        ),
        work_tool(
            name="resume_app",
            description="Resume the playlist already loaded in a named music player.",
            parameters={"app": "the application name"},
            risk=RiskLevel.REVERSIBLE,
            handler=resume_app,
            required=("app",),
            work_seconds=RESUME_APP_WORK_SECONDS,
        ),
    ]
