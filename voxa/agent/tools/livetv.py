from __future__ import annotations

from voxa.agent import livetv, player
from voxa.agent.player import VlcPlayer
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import home
from voxa.agent.ytdlp import Media

# The longest a step may take (crhy/voxa#161): stopping the television turns the room's TV
# off through Home Assistant, which lists the entities and calls the service.
STOP_TV_WORK_SECONDS = home.HOME_CALL_WORK_SECONDS

now_watching: livetv.Channel | None = None


def _ask(speech: str) -> ToolResult:
    return ToolResult.success(speech, detail=livetv.ASK_TV + "\n" + "\n".join(livetv.numbered()))


def play_tv(args: dict[str, str]) -> ToolResult:
    global now_watching
    wanted = args.get("name", "")
    if not livetv.clean_request(wanted):
        return _ask("Which channel would you like?")
    channel = livetv.find(wanted)
    if channel is None:
        return _ask(f"I do not have a channel called {livetv.clean_request(wanted)}. Which one would you like?")
    media = Media(channel.name, "live tv", 0, channel.stream, channel.stream, None, True)
    # Her "Playing …" comes first: a stream that starts at once plays over her own sentence.
    now_watching = channel
    player.start_after(player.START_DELAY_SECONDS, lambda: VlcPlayer().play(media) if now_watching is channel else None)
    return ToolResult.success(f"Playing {channel.name}.", detail=channel.stream)


def stop_tv(_args: dict[str, str]) -> ToolResult:
    """The channel that she plays; otherwise the television in the room, if she knows one."""
    global now_watching
    watching, now_watching = now_watching, None
    if watching is None and home._client() is not None:
        return home.home_turn({"name": "TV", "state": "off"})
    vlc = VlcPlayer()
    if vlc.status() in {"Playing", "Paused"}:
        vlc.stop()
    elif watching is None:
        return ToolResult.success("The TV isn't on.")
    return ToolResult.success("The TV is off.")


def list_tv(args: dict[str, str]) -> ToolResult:
    return _ask(f"I have {len(livetv.CHANNELS)} live channels. Which one would you like?")


def livetv_tools() -> list[Tool]:
    return [
        Tool(name="play_tv", description="Play a live internet television channel by name.",
             parameters={"name": "channel name; empty to be asked which one"},
             risk=RiskLevel.REVERSIBLE, handler=play_tv),
        work_tool(name="stop_tv", description="Turn the television off: the channel that Voxa plays, otherwise the TV in the room.", parameters={},
             risk=RiskLevel.REVERSIBLE, handler=stop_tv, work_seconds=STOP_TV_WORK_SECONDS),
        Tool(name="list_tv", description="Show the live television channels Voxa knows.", parameters={},
             risk=RiskLevel.READ_ONLY, handler=list_tv),
    ]
