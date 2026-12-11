from __future__ import annotations

import os
import re
from collections.abc import Callable

from voxa.agent.player import AudaciousPlayer, VlcPlayer, active_player, music_player, vlc_variant
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.agent.tools.browser import play_youtube
from voxa.agent.tools.localmusic import play_local_music
from voxa.agent.tools.typing import _press_key_handler
from voxa.agent.ytdlp import ResolveError, latest_from_channel, resolve

get_my_channel: Callable[[], str] | None = None
set_my_channel: Callable[[str], None] | None = None

# How long an explicit VLC request waits for playback to actually begin before it says so.
PLAYBACK_VERIFY_SECONDS = 20.0
PLAYBACK_POLL_SECONDS = 0.5
# Set by the demo session so a stopped session abandons the verification wait. None is fine:
# the wait is bounded anyway.
playback_cancel: Callable[[], bool] | None = None


def is_my_channel(channel: str) -> bool:
    if channel == "":
        return True
    text = channel.lower()
    for token in ("youtube", "you tube", "own", "channel", "the"):
        text = text.replace(token, "")
    text = text.replace(" ", "")
    return text in ("", "my", "mine")


def clean_channel(spoken: str) -> str:
    text = spoken.strip()
    if text.startswith("@"):
        text = text[1:]
    parts = re.split(r"[ -]+", text)
    if parts and all(len(part) == 1 and part.isalpha() for part in parts):
        text = "".join(parts)
    else:
        text = text.replace(" ", "")
    text = "".join(c for c in text if c.isalnum() or c in "_-.")
    return text.lower()


_CONTROL_KEYS = {
    "pause": "play pause",
    "resume": "play pause",
    "stop": "play pause",
    "next": "next track",
    "previous": "previous track",
    "louder": "volume up",
    "quieter": "volume down",
}


def _vlc_installed() -> bool:
    from ..player import _installed

    return _installed("org.videolan.VLC", "vlc")


def _apply_to_player(player, action: str) -> None:
    if action == "pause":
        player.pause()
    elif action == "resume":
        player.resume()
    elif action == "stop":
        player.stop()
    elif action == "next":
        player.next()
    elif action == "previous":
        player.previous()
    elif action == "forward":
        player.seek(30)
    elif action == "back":
        player.seek(-30)
    elif action == "louder":
        player.change_volume(0.1) if hasattr(player, "change_volume") else player.set_volume(0.8)
    elif action == "quieter":
        player.change_volume(-0.1) if hasattr(player, "change_volume") else player.set_volume(0.3)


def _play_video_handler(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    if (args.get("player") or "").strip().lower() == "vlc":
        return _play_video_in_vlc(query)
    try:
        media = resolve(query)
    except ResolveError as exc:
        fallback = play_youtube({"query": query})
        return ToolResult(fallback.ok, fallback.speech, detail=f"resolve failed ({exc}); browser fallback: {fallback.detail}")
    if not _vlc_installed():
        fallback = play_youtube({"query": query})
        return ToolResult(fallback.ok, fallback.speech, detail=f"VLC not installed; browser fallback: {fallback.detail}")
    launched = VlcPlayer().play(media)
    if launched is False:
        # The player could not be started at all: the browser fallback is the honest answer
        # for a request that did not explicitly require VLC.
        fallback = play_youtube({"query": query})
        return ToolResult(fallback.ok, fallback.speech, detail=f"VLC launch failed; browser fallback: {fallback.detail}")
    return ToolResult.success(f"Playing {media.title}.", detail=media.webpage_url)


def _play_video_in_vlc(query: str) -> ToolResult:
    """An explicit VLC request: never a silent browser substitution (the A06 repro).

    The installed variant is matched (Flatpak or native), launch and resolve errors are
    propagated, and playback is confirmed by a bounded MPRIS observation rather than by the
    spawn succeeding. MPRIS cannot prove picture and sound are correct; that check stays manual.
    """
    variant = vlc_variant()
    if variant is None:
        return ToolResult.failure("VLC isn't installed, so I can't play that in VLC.")
    try:
        media = resolve(query)
    except ResolveError as exc:
        return ToolResult.failure(f"I couldn't resolve {query} for VLC: {exc}.")
    player = VlcPlayer(variant)
    if player.play(media) is False:
        return ToolResult.failure("I couldn't start VLC.", detail=variant)
    wait = getattr(player, "wait_until_playing", None)
    if wait is None:
        return ToolResult.failure("VLC started, but I can't observe it to confirm playback.", detail=variant)
    if not wait(PLAYBACK_VERIFY_SECONDS, PLAYBACK_POLL_SECONDS, playback_cancel):
        return ToolResult.failure("VLC started, but playback didn't begin.", detail=variant)
    return ToolResult.success(f"Playing {media.title}.", detail=f"{variant} verified; {media.webpage_url}")


def _play_music_handler(args: dict[str, str]) -> ToolResult:
    query = args["query"]
    local = play_local_music(query)
    if local is not None:
        return local
    media = resolve(query, audio_only=True)
    music_player().play(media)
    return ToolResult.success(f"Playing {media.title}.", detail=media.webpage_url)


def _play_latest_handler(args: dict[str, str]) -> ToolResult:
    channel = args.get("channel", "")
    if is_my_channel(channel):
        handle = get_my_channel() if get_my_channel is not None else ""
        if not handle:
            handle = os.environ.get("VOXA_YOUTUBE_CHANNEL", "")
        if not handle:
            return ToolResult.failure("I don't know your channel yet. Say: my YouTube channel is, and then its name.")
        channel = handle
    # latest_from_channel adds the "@" itself; spaces are not allowed in a handle.
    channel = channel.strip().lstrip("@").replace(" ", "")
    try:
        urls = latest_from_channel(channel)
    except ResolveError:
        return ToolResult.failure(f"I could not find the YouTube channel {channel}.")
    if not urls:
        return ToolResult.failure("That channel has no recent uploads.")
    media = resolve(urls[0])
    VlcPlayer().play(media)
    return ToolResult.success(f"Playing {media.title}.", detail=media.webpage_url)


def _set_youtube_channel_handler(args: dict[str, str]) -> ToolResult:
    handle = clean_channel(args["name"])
    if not handle:
        return ToolResult.failure("I did not catch the channel name.")
    if set_my_channel is None:
        return ToolResult.failure("I cannot save that here.")
    set_my_channel(handle)
    return ToolResult.success(
        f"Got it. Your YouTube channel is {handle}. Say play the latest video from my channel."
    )


def _media_control_handler(args: dict[str, str]) -> ToolResult:
    action = args["action"]
    if action == "stop":
        stopped = False
        for player in (VlcPlayer(), AudaciousPlayer(), music_player("builtin")):
            if player.status() in ("Playing", "Paused"):
                _apply_to_player(player, "stop")
                stopped = True
        if stopped:
            return ToolResult.success("Stopped.", detail="player:stop")
        return _press_key_handler({"key": _CONTROL_KEYS["stop"]})
    if action not in _CONTROL_KEYS and action not in ("forward", "back"):
        return ToolResult.failure("I don't know that control.")
    player = active_player()
    if player is not None:
        _apply_to_player(player, action)
        return ToolResult.success("", detail=f"player:{action}")
    key = _CONTROL_KEYS.get(action)
    if key is None:
        return ToolResult.failure("I don't know that control.")
    return _press_key_handler({"key": key})


def _now_playing_handler(_args: dict[str, str]) -> ToolResult:
    player = active_player()
    metadata = player.now_playing() if player is not None else None
    if metadata is not None:
        title, artist = metadata
        if title and artist:
            return ToolResult.success(f"{title} by {artist} is playing.")
        if title:
            return ToolResult.success(f"{title} is playing.")
        return ToolResult.success(f"Music by {artist} is playing.")

    from voxa.agent.tools import radio as radio_tools

    if radio_tools.now_playing is not None:
        from voxa.agent import radio

        return ToolResult.success(radio.describe(radio_tools.now_playing))
    return ToolResult.failure("I can't find anything playing right now.")


def media_tools() -> list[Tool]:
    return [
        Tool(
            name="play_video",
            description=(
                "Play a video by resolving it with yt-dlp and starting it in VLC. With "
                "player=vlc the request must play in VLC: launch and playback are verified and "
                "a failure is reported, never swapped for the browser."
            ),
            parameters={
                "query": "what to play",
                "player": "'vlc' to require VLC playback; omit for the default VLC-or-browser choice",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=_play_video_handler,
            required=("query",),
        ),
        Tool(
            name="play_music",
            description="Play music by resolving an audio-only stream and starting the music player.",
            parameters={"query": "what music to play"},
            risk=RiskLevel.REVERSIBLE,
            handler=_play_music_handler,
            required=("query",),
        ),
        Tool(
            name="play_latest",
            description="Play the newest upload of a YouTube channel in VLC.",
            parameters={"channel": "the channel name, or empty for the saved channel"},
            risk=RiskLevel.REVERSIBLE,
            handler=_play_latest_handler,
        ),
        Tool(
            name="set_youtube_channel",
            description="Remember the user's YouTube channel handle so 'my channel' resolves to it.",
            parameters={"name": "the channel name or handle"},
            risk=RiskLevel.REVERSIBLE,
            handler=_set_youtube_channel_handler,
            required=("name",),
        ),
        Tool(
            name="media_control",
            description="Control the running media: pause, resume, stop, next, previous, forward, back, louder, quieter.",
            parameters={"action": "one of pause, resume, stop, next, previous, forward, back, louder, quieter"},
            risk=RiskLevel.REVERSIBLE,
            handler=_media_control_handler,
            required=("action",),
        ),
        Tool(
            name="now_playing",
            description="Say the title and artist currently reported by the active media player.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=_now_playing_handler,
        ),
    ]
