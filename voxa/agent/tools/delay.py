"""Why did that take so long (crhy/voxa#196): the measured stages of her last spoken turn.

The action log keeps one ``route="stage"`` record per spoken turn: the stage journal's
marks joined into milliseconds. Overlapping stages - the model thinking while speech is
prepared - are never summed into durations: the adjacent spans add up to the whole turn,
so the wait to the first audible word and the wait to the end of the reply are said as
what they are. The question itself is never the turn that gets explained: a record whose
heard text is itself a delay question is skipped, so a follow-up still refers to the
original turn. Without a record she says there is no data. Only what the journal measured
is attributed. Pure Python: no GTK, no host access.
"""

from __future__ import annotations

from voxa.agent.actionlog import ActionLog
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult

#: The adjacent spans of a turn, in order. Each is a span between two marks, so the
#: whole adds up to the turn: overlapping work (generation and speech preparation) is
#: counted once, not twice.
_SPANS = (
    ("vad_endpoint_ms", "hearing the end of your words"),
    ("endpoint_stt_ms", "writing down what you said"),
    ("stt_route_ms", "finding the answer"),
    ("route_first_pcm_ms", "her voice starting"),
    ("first_pcm_sink_ms", "the sound reaching the speakers"),
)

#: A within-reply silence at least this long is worth naming (the journal's own target).
_PAUSE_S = 0.3


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.1f}"


def _is_delay_question(heard: str) -> bool:
    """True when the heard text is itself a question about why a reply was slow."""
    from voxa.agent import everyday

    target = everyday.plain_request(heard)
    return isinstance(target, tuple) and target[0] == "explain_delay"


def explain_delay(args: dict[str, str]) -> ToolResult:
    """Explain the delay of the last spoken turn from the action log's stage records."""
    records = ActionLog().read()
    subject: dict | None = None
    for record in reversed(records):
        if record.get("route") != "stage":
            continue
        if _is_delay_question(str(record.get("heard", ""))):
            continue  # the question itself is never the turn that gets explained
        subject = record
        break
    if subject is None:
        return ToolResult.success("I have no measured timings for that turn.", detail="no stage record")
    timings = subject.get("timings") or {}
    first_ms = timings.get("vad_sink_ms")
    if first_ms is None:
        first_ms = timings.get("vad_first_pcm_ms")  # no sink estimate: the software delivery
    end_ms = timings.get("vad_reply_end_ms")
    if first_ms is None and end_ms is None:
        return ToolResult.success("I have no measured timings for that turn.", detail="stage record without timings")
    parts: list[str] = []
    if first_ms is not None:
        parts.append(f"You heard the first word of that reply {_seconds(first_ms)} seconds after you stopped speaking.")
    if end_ms is not None:
        parts.append(f"The reply finished {_seconds(end_ms)} seconds after you stopped speaking.")
    else:
        parts.append("The reply was interrupted before it ended.")
    spans = [(name, int(timings[name]), phrase) for name, phrase in _SPANS if name in timings]
    if first_ms is not None and spans:
        _name, ms, phrase = max(spans, key=lambda span: span[1])
        parts.append(f"The longest part was {phrase}: {_seconds(ms)} seconds.")
    pauses = [float(gap) for gap in (subject.get("gaps") or []) if float(gap) >= _PAUSE_S]
    if pauses:
        parts.append(f"She paused for {max(pauses):.1f} seconds inside the reply.")
    return ToolResult.success(" ".join(parts), detail=f"{subject.get('detail', '')}: {timings}")


def explain_delay_tools() -> list[Tool]:
    return [
        Tool(
            name="explain_delay",
            description="Explain why the last spoken answer was slow, from the measured stage timings: "
            "time to the first word and time to the end of the reply, said separately.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=explain_delay,
            required=(),
            timeout_seconds=10.0,
        ),
    ]