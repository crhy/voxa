"""The tiny resident brain extracts the intent when the rule router misses (#69 plan item 3).

When ``intents.route_spoken`` returns None and every legacy parser passes, the utterance
is about to become a free model chat turn. This module gives the little brain (the
always-loaded local spaced:0.8b) one strict shot at the intent first: one prompt with the
fixed tool vocabulary, one JSON answer, one validation pass. Any failure - timeout, bad
JSON, unknown tool, wrong args shape, empty text, the ask raising - returns None and the
turn goes to chat exactly as before. No retries, no big brain, no network: the local
little brain only, so the fallback stays inside OFFLINE (docs/NEXT_DEVELOPMENT.md working
rules), and the tool it yields runs through the window's own generation/teardown tokens
like every other turn.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from .intents import ToolCall

__all__ = ["DEFAULT_BUDGET_SECONDS", "handle_miss", "intent_for_miss", "little_brain_ask"]

# The strict wall budget for one intent shot: the little brain answers a fixed-vocabulary
# prompt in 100-300 ms (#69 tier 1); past this the turn goes to chat without waiting.
DEFAULT_BUDGET_SECONDS = 2.5


def intent_for_miss(
    text: str,
    ask: Callable[[str], str],
    vocabulary: Sequence[str],
    budget_s: float = DEFAULT_BUDGET_SECONDS,
) -> ToolCall | None:
    """One strict shot at the intent of a missed utterance, or None on ANY failure.

    ``ask`` is the injected little-brain chat callable (``ask(text) -> str``); it runs on
    a bounded worker so the wall budget holds even when the brain stalls. Timeout, bad
    JSON, unknown tool, wrong args shape, empty text and a raising ask all return None:
    the caller then runs the free model turn exactly as before. One prompt, no retries.
    """
    if not text or not text.strip():
        return None
    names = list(vocabulary)
    if not names:
        return None
    answers: list[str | None] = []

    def run() -> None:
        try:
            answers.append(ask(_prompt_for(text.strip(), names)))
        except Exception:  # noqa: BLE001 - every failure of the little brain is no intent
            answers.append(None)

    worker = threading.Thread(target=run, name="voxa-intent-fallback", daemon=True)
    worker.start()
    worker.join(max(0.0, budget_s))
    if worker.is_alive() or not answers or answers[0] is None:
        return None
    return _tool_from_answer(answers[0], names)


def little_brain_ask(app: object) -> Callable[[str], str] | None:
    """Pull the app's little-brain chat callable, or None when there is none.

    Only the llamacpp backend is the little brain: the local llama-server with the
    configured GGUF resident (the always-loaded spaced:0.8b). Strata and cloud backends
    are never asked here (#69: no big brain), a missing model file is never downloaded
    or loaded, and the call stays on localhost - inside OFFLINE. The callable sends one
    prompt to the resident brain and returns its whole answer; it carries its own cancel
    event so the backend can stop the request like every other query.
    """
    settings = app.settings
    if settings.ai_backend != "llamacpp":
        return None
    model = settings.llamacpp_model
    if not model or not Path(model).is_file():
        return None

    def ask(text: str) -> str:
        return app._ai_client().generate_stream(
            model=app._chat_model(),
            prompt=text,
            cancel_event=threading.Event(),
            on_chunk=lambda chunk: None,
        )

    return ask


def handle_miss(app: object, prompt: str) -> bool:
    """One miss at the free-chat boundary: ask the little brain, run the intent if valid.

    True when a valid ToolCall ran instead of the free model turn. False when there is no
    little brain, the shot failed, or the session moved on while it answered (OFFLINE
    pressed, re-activated): the turn then goes to chat exactly as before.
    """
    ask = little_brain_ask(app)
    if ask is None:
        return False
    token = app.assistant.token()
    call = intent_for_miss(prompt, ask, app.tools.names())
    if call is None or not app.assistant.accepts(token):
        return False
    app._run_tool(call, prompt)
    return True


def _prompt_for(text: str, names: Sequence[str]) -> str:
    return (
        "You map one spoken request onto exactly one tool call.\n"
        "Answer with ONLY one JSON object and nothing else:\n"
        '{"tool": "<tool name>", "args": {"<argument>": "<value>"}}\n'
        "The tool name must be one of these:\n"
        + ", ".join(names)
        + "\nEvery argument value is a string; write {} when the tool takes no arguments.\n"
        'If no tool fits the request, answer exactly {"tool": null}.\n'
        f"Request: {text}"
    )


def _tool_from_answer(answer: str, names: Sequence[str]) -> ToolCall | None:
    try:
        parsed = json.loads(answer.strip())
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    tool = parsed.get("tool")
    if not isinstance(tool, str) or tool not in set(names):
        return None
    args = parsed.get("args")
    if not isinstance(args, dict):
        return None
    cleaned: dict[str, str] = {}
    for key, value in args.items():
        if not isinstance(value, str):
            return None
        cleaned[key] = value
    return ToolCall(tool, cleaned)