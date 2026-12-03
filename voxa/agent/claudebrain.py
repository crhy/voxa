"""Claude as one of the big brains of crhy/voxa#137 (task vx01).

The local big brain of #116 never leaves the machine; a corporate assistant does.
This brain talks to Anthropic's API through the official ``anthropic`` SDK, in
the exact shape the Anthropic docs give: one streaming ``beta.messages.stream``
call, all system messages joined into the ``system`` parameter, only the
user/assistant turns in ``messages`` (alternating), the reasoning effort in
``output_config`` and the documented beta + fallback of adaptive thinking. Opus
5.5 thinks adaptively by default, so no ``thinking`` parameter goes out ("dis-
abled" is a 400 there) and no temperature, top_p or top_k either.

The interface matches ``BigBrain`` so every vb03/vb04/vb06 path keeps working:
``available()`` is "the user wants claude and the keyring has the key" (cached
60 s, no network probe: the API has no /models to knock), and ``stream()``
yields the spoken text deltas or raises ``BigBrainUnavailable`` so the small
brain answers with no extra words - including when Claude ends the turn with
``stop_reason: "refusal"``.

Thinking is liveness, never speech: ``content_block_start`` for a thinking
block and ``thinking_delta`` events keep the turn alive (the 20 s window of
``big_brain_cloud_first_token_s`` and the ``big_brain_max_think_s`` cap are
watched from the request start) but never reach the chunks. A refusal is
"the big brain said nothing": same fallback, same silence.

The key lives in the system keyring (``voxa/agent/secrets.py``, the secret
named "anthropic api key"), never in a settings file. It is never logged, and
an SDK error message that somehow carries it has the value redacted first.
The SDK import is lazy like the other optional deps: without the ``anthropic``
package this brain simply is not available.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator

from .bigbrain import BigBrainUnavailable
from .secrets import SecretStore, default_store

log = logging.getLogger(__name__)

__all__ = ["ANTHROPIC_BIG_BRAIN_URL", "ANTHROPIC_SECRET", "ClaudeBrain"]

# Where claude answers from (the SDK picks it up from the client; kept so the
# settings text and the docs name one address).
ANTHROPIC_BIG_BRAIN_URL = "https://api.anthropic.com/v1"
# The keyring name of the key, spelled as Settings says: "anthropic api key".
ANTHROPIC_SECRET = "anthropic api key"
# The beta and the fallback of Anthropic's server-side-fallback docs; Opus 5.5's
# adaptive thinking needs them, and an answer that trips a content policy falls
# back instead of dying.
CLAUDE_BETAS = ["server-side-fallback-2026-07-01"]
CLAUDE_FALLBACKS = "default"
# A detailed big-brain answer; the vb06 caps decide what is actually spoken.
CLAUDE_MAX_TOKENS = 8000

try:  # the official SDK, an optional dep like onnxruntime: absent means no claude
    import anthropic
except ImportError:  # pragma: no cover - exercised by the environment, not a test
    anthropic = None  # type: ignore[assignment]


class ClaudeBrain:
    """Ask Claude for one streamed answer, or fail fast and hand the turn back."""

    def __init__(
        self,
        settings,
        *,
        secrets: SecretStore | None = None,
        availability_cache: float = 60.0,
    ) -> None:
        self.settings = settings
        self._secrets = secrets
        self.availability_cache = float(availability_cache)
        self._lock = threading.Lock()
        self._checked_at: float | None = None
        self._available = False

    # ---- availability: wanted, and the keyring holds the key (no probe) ----------

    @property
    def secrets(self) -> SecretStore:
        """The store built on first use: this brain never asks a machine for a keyring."""
        if self._secrets is None:
            self._secrets = default_store()
        return self._secrets

    def key(self) -> str:
        """The keyring's key, or "". The only path that reads it."""
        return self.secrets.lookup(ANTHROPIC_SECRET)

    @property
    def enabled(self) -> bool:
        return bool(self.settings.big_brain_enabled)

    @property
    def model(self) -> str:
        return self.settings.big_brain_claude_model

    @property
    def effort(self) -> str:
        return self.settings.big_brain_claude_effort

    def available(self) -> bool:
        """True when claude is wanted and a key is kept; cached, never probed."""
        with self._lock:
            if self._checked_at is not None and time.monotonic() - self._checked_at < self.availability_cache:
                return self._available
            self._checked_at = time.monotonic()
            self._available = bool(self.enabled and self.model and self.key())
            return self._available

    def invalidate(self) -> None:
        """Forget the cached answer: the next ``available`` reads the keyring again."""
        with self._lock:
            self._checked_at = None
            self._available = False

    # ---- the request shape the Anthropic docs give -------------------------------

    @staticmethod
    def split(messages: list[dict]) -> tuple[str, list[dict]]:
        """(all system messages joined, the user/assistant turns alternating).

        The API wants one system string and alternating turns: consecutive turns
        of one role merge into one, and a history that does not open with the
        user (an assistant ack from a stale conversation) loses its leading turns
        - claude would reject them, and the small brain would not get a better
        answer from an apology.
        """
        system = "\n\n".join(
            str(m.get("content") or "").strip() for m in messages if m.get("role") == "system"
        ).strip()
        turns: list[dict] = []
        for message in messages:
            role = str(message.get("role") or "")
            if role not in {"user", "assistant"}:
                continue
            content = str(message.get("content") or "")
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"] = f"{turns[-1]['content']}\n\n{content}"
            else:
                turns.append({"role": role, "content": content})
        while turns and turns[0]["role"] != "user":
            turns.pop(0)
        return system, turns

    # ---- one streamed answer ------------------------------------------------------

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Claude's answer to ``messages``, in text chunks, or BigBrainUnavailable.

        The wall-clock liveness of vb06, on the cloud budgets: no delta of any
        kind within ``big_brain_cloud_first_token_s`` and no text within
        ``big_brain_max_think_s`` of thinking both hand the turn back, and so
        does ``stop_reason: "refusal"`` - the small brain answers with no extra
        words either way. The checks are made as events arrive: a socket that
        never delivers any is the SDK's own read timeout to lose.
        """
        if not self.available():
            raise BigBrainUnavailable("Claude is not set up: no anthropic api key is kept in the keyring.")
        if anthropic is None:
            raise BigBrainUnavailable("The anthropic package is not installed, so claude is not a big brain.")
        system, turns = self.split(list(messages))
        if not turns:
            raise BigBrainUnavailable("There is no text to send.")
        key = self.key()
        first_token_s = float(self.settings.big_brain_cloud_first_token_s)
        max_think_s = float(self.settings.big_brain_max_think_s)
        client = anthropic.Anthropic(api_key=key)
        try:
            with client.beta.messages.stream(
                model=self.model,
                max_tokens=CLAUDE_MAX_TOKENS,
                system=system,
                messages=turns,
                output_config={"effort": self.effort},
                betas=list(CLAUDE_BETAS),
                fallbacks=CLAUDE_FALLBACKS,
            ) as stream:
                started = time.monotonic()
                alive = False  # first delta of any kind, thinking included: liveness
                spoken = False  # first text delta: the answer is speaking
                for event in stream:
                    waited = time.monotonic() - started
                    kind = getattr(event, "type", "")
                    if kind == "content_block_start" and getattr(getattr(event, "content_block", None), "type", "") == "thinking":
                        alive = True
                    elif kind == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        delta_type = getattr(delta, "type", "")
                        if delta_type == "thinking_delta":
                            alive = True  # the scratchpad: liveness only, never spoken
                        elif delta_type == "text_delta":
                            alive = spoken = True
                            text = getattr(delta, "text", "")
                            if text:
                                yield text
                    if not alive and waited > first_token_s:
                        raise BigBrainUnavailable(f"claude sent no token within {first_token_s}s.")
                    if alive and not spoken and waited > max_think_s:
                        raise BigBrainUnavailable("claude kept thinking past its wait; the small brain answers.")
                final = stream.get_final_message()
                if getattr(final, "stop_reason", "") == "refusal":
                    # Same "unavailable" as every other lost turn: vb03 speaks the
                    # small brain's answer, never a word about the refusal itself.
                    raise BigBrainUnavailable("claude refused this turn.")
        except BigBrainUnavailable:
            raise
        except Exception as exc:
            raise BigBrainUnavailable(self._hide_key(str(exc), key)) from exc
        if not spoken:
            raise BigBrainUnavailable("claude's answer was nothing but thinking.")

    @staticmethod
    def _hide_key(message: str, key: str) -> str:
        """An SDK error never carries the key, whatever the SDK did with it."""
        return message.replace(key, "(api key)") if key else message
