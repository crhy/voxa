"""The big brain of crhy/voxa#116: an OpenAI-compatible server, asked only when a
turn wants depth, and never allowed to delay a turn that it cannot start in time.

The small brain (spaced:0.8b today) keeps the conversation instant (#69); the big
brain - an OpenAI-compatible server, on this machine Strata at
``http://127.0.0.1:8080/v1`` - takes the hard, detailed or multi-step turns the
router of ``agent/brains.py`` marks "big". Speed is the whole trade, so:

* availability is one cached GET ``/models``: a 0.3 s probe, cached for 30 s, so a
  dead or off-machine big brain costs one short probe per turn at most;
* an answer whose first delta of ANY kind (thinking or content, vb06) has not arrived
  within ``big_brain_first_token_s`` gives the turn back with ``BigBrainUnavailable``;
* a thinking answer whose first CONTENT delta has not arrived within
  ``big_brain_max_think_s`` loses the turn the same way.

That is a fallback, not a refusal: nothing here blocks a request, asks for
confirmation, or says "are you sure" - the tenet of #116 is that Voxa has no
guardrails, and the small brain answers the moment the big one stops being fast.

The HTTP work is the connector task f203 added (``voxa/openai_compat.py``): the
same client, its ``/models`` verb and its streaming chat answer. No second HTTP
client, no second set of timeouts, and no key: a loopback endpoint needs none.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from ..openai_compat import OpenAICompatibleClient, OpenAICompatibleError
from .brainreview import AGREE, review_json_verdict, review_prompt

log = logging.getLogger(__name__)

__all__ = [
    "AVAILABILITY_CACHE_SECONDS",
    "AVAILABILITY_TIMEOUT_SECONDS",
    "BigBrain",
    "BigBrainUnavailable",
    "make_review_fn",
]

# The probe that says "the big brain is there": short enough that a missing server
# never shows up in a reply, long enough to survive a busy machine.
AVAILABILITY_TIMEOUT_SECONDS = 0.3
# How long a successful probe is trusted. The big brain is a resident server, so
# 30 s of trust costs one request in a long conversation.
AVAILABILITY_CACHE_SECONDS = 30.0
# A detailed answer needs far more room than Ask AI's 768; vb03 decides what is
# actually spoken, so a big number only bounds the request.
DEFAULT_MAX_TOKENS = 2048


class BigBrainUnavailable(RuntimeError):
    """The big brain is off, down, or too slow to start: this turn is the small brain's."""


class BigBrain:
    """Ask the big brain for one streamed answer, or fail fast and hand the turn back."""

    def __init__(
        self,
        settings,
        *,
        availability_timeout: float = AVAILABILITY_TIMEOUT_SECONDS,
        availability_cache: float = AVAILABILITY_CACHE_SECONDS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.settings = settings
        self.availability_timeout = float(availability_timeout)
        self.availability_cache = float(availability_cache)
        self.max_tokens = int(max_tokens)
        self._lock = threading.Lock()
        self._checked_at: float | None = None
        self._available = False
        self._models: list[str] = []

    @property
    def enabled(self) -> bool:
        """Whether the user wants a big brain at all (settings) and gave it an address."""
        return bool(self.settings.big_brain_enabled and self.settings.big_brain_url)

    def client(self) -> OpenAICompatibleClient:
        """The f203 connector pointed at the big brain: no key, base URL as configured."""
        return OpenAICompatibleClient(self.settings.big_brain_url, self.settings.big_brain_model, "")

    @property
    def models(self) -> list[str]:
        """The model ids the last probe read; empty until the first probe."""
        return list(self._models)

    @property
    def model(self) -> str:
        """The model a request names: the configured one, else the server's first."""
        return self.settings.big_brain_model or (self._models[0] if self._models else "")

    def available(self) -> bool:
        """True when the big brain answered ``/models`` recently; the result is cached."""
        with self._lock:
            if self._checked_at is not None and time.monotonic() - self._checked_at < self.availability_cache:
                return self._available
            return self._probe()

    def _probe(self) -> bool:
        """One GET /models; the only network call ``available`` ever makes."""
        self._checked_at = time.monotonic()
        self._available = False
        self._models = []
        if not self.enabled:
            return False
        try:
            self._models = self.client().list_models(timeout=self.availability_timeout)
        except OpenAICompatibleError as exc:
            # A big brain that is not there is the small brain's business; the reason
            # is logged, never spoken, and never a refusal of anything.
            log.debug("big brain is not answering at %s: %s", self.settings.big_brain_url, exc)
            return False
        self._available = True
        return True

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """The big brain's answer to ``messages``, in text chunks, or BigBrainUnavailable.

        The availability check costs its probe at once, so a dead big brain is
        known before a single token is waited on. Afterwards (vb06) the first delta
        of any kind - the thinking of a thinking big brain counts, speaking does not
        - has ``big_brain_first_token_s`` to arrive, and the first content chunk has
        ``big_brain_max_think_s``; a big brain thinking past either wait hands the
        turn back. The rest of the answer streams as it arrives, which is what lets
        speech start mid-answer (#116 §3). The scratchpad never reaches the chunks:
        they are only ever what the caller will speak.
        """
        if not self.available():
            raise BigBrainUnavailable(f"The big brain at {self.settings.big_brain_url} is not answering.")
        try:
            chunks = self.client().stream_chat(
                list(messages),
                model=self.model,
                first_token_timeout=self.settings.big_brain_first_token_s,
                max_tokens=self.max_tokens,
                thinking=self.settings.big_brain_thinking,
                max_think_timeout=self.settings.big_brain_max_think_s,
            )
        except OpenAICompatibleError as exc:
            raise BigBrainUnavailable(str(exc)) from exc
        return self._deliver(chunks)

    def _deliver(self, chunks: Iterable[str]) -> Iterator[str]:
        """Hand the connector's chunks to the caller, mapping any failure to the fallback.

        A thinking answer that ends without a single content chunk (vb06: some
        thinking completions are all scratchpad and no answer) is the same failure
        for the user as a silent one: the turn goes back to the small brain, never
        a bridge line followed by silence.
        """
        spoken = False
        try:
            for chunk in chunks:
                spoken = True
                yield chunk
        except OpenAICompatibleError as exc:
            # Mid-answer the big brain went silent: the small brain takes the turn
            # back rather than leaving a half sentence standing.
            raise BigBrainUnavailable(str(exc)) from exc
        if not spoken:
            raise BigBrainUnavailable("The big brain's answer was nothing but thinking.")

    def invalidate(self) -> None:
        """Forget the cached probe: the next ``available`` asks again (a stopped server)."""
        with self._lock:
            self._checked_at = None
            self._available = False
            self._models = []

    # ---- the big brain as reviewer of the little brain (#116 §6, task vb04) --------

    def review_verdict(self, question: str, answer: str, context: str = "") -> str:
        """One review call: does the big brain agree with the little brain's answer?

        The short fixed prompt of ``brainreview.review_prompt`` (question, the
        answer, any search snippets) and nothing else; the reply is read as the
        JSON verdict #116 §6 asks for, defensively: no JSON or no boolean says
        "agree". A big brain that cannot review (off, down, too slow) also says
        "agree": the little brain's answer already stands and nothing retries on
        the reply path.
        """
        try:
            chunks = self.stream([{"role": "user", "content": review_prompt(question, answer, context)}])
            text = "".join(chunks)
        except BigBrainUnavailable:
            return AGREE
        return review_json_verdict(text)


def make_review_fn(big_brain: BigBrain) -> Callable[[str, str, str], str]:
    """Bind one big brain's ``review_verdict`` as the Reviewer's ``review_fn``."""

    def review_fn(question: str, answer: str, context: str = "") -> str:
        return big_brain.review_verdict(question, answer, context)

    return review_fn
