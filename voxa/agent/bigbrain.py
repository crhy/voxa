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

crhy/voxa#137 (task vx01) grew ``big_brain_provider``: "local" is exactly the
behaviour above, "openai" points the same connector at https://api.openai.com/v1
with a Bearer key from the keyring, and "claude" hands the turn to
``agent/claudebrain.py``. Cloud big brains pay per token and start slower than
a loopback server: their first-delta window is ``big_brain_cloud_first_token_s``
(20 s), their /models probe waits 3 s and is trusted 60 s, and vb04's background
review asks them only when ``big_brain_review_cloud`` says so.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from ..openai_compat import OpenAICompatibleClient, OpenAICompatibleError
from .brainreview import AGREE, review_json_verdict, review_prompt
from .secrets import SecretStore, default_store

log = logging.getLogger(__name__)

__all__ = [
    "AVAILABILITY_CACHE_SECONDS",
    "AVAILABILITY_TIMEOUT_SECONDS",
    "CLOUD_AVAILABILITY_CACHE_SECONDS",
    "CLOUD_AVAILABILITY_TIMEOUT_SECONDS",
    "CUSTOM_SECRET",
    "GEMINI_BIG_BRAIN_URL",
    "GEMINI_SECRET",
    "OPENAI_BIG_BRAIN_URL",
    "BigBrain",
    "BigBrainUnavailable",
    "check_big_brain",
    "make_review_fn",
]

# The probe that says "the big brain is there": short enough that a missing server
# never shows up in a reply, long enough to survive a busy machine.
AVAILABILITY_TIMEOUT_SECONDS = 0.3
# How long a successful probe is trusted. The big brain is a resident server, so
# 30 s of trust costs one request in a long conversation.
AVAILABILITY_CACHE_SECONDS = 30.0
# vx01 (crhy/voxa#137): across the internet the same probe needs longer and is
# trusted longer: 3 s to answer, 60 s of trust, so a distant gateway costs one
# probe a minute and a turn never waits on a loopback-speed probe of a slow path.
CLOUD_AVAILABILITY_TIMEOUT_SECONDS = 3.0
CLOUD_AVAILABILITY_CACHE_SECONDS = 60.0
# The OpenAI endpoint for the "openai" provider (issue #137's "super easy"
# corporate connection); the model is a setting, the key the keyring's.
OPENAI_BIG_BRAIN_URL = "https://api.openai.com/v1"
# vc137: Google's own OpenAI-compatible address, from
# https://ai.google.dev/gemini-api/docs/openai ("base_url=...v1beta/openai/"). The
# same connector and the same Bearer key reach it; nothing new is depended on.
GEMINI_BIG_BRAIN_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# The keyring name of the ChatGPT key, spelled as Settings says: "openai api key"
# (the claude brain keeps its own, "anthropic api key", in agent/claudebrain.py).
OPENAI_SECRET = "openai api key"
# vc137: the other two keyed providers. Neither key is ever stored in Settings, a
# log or a message: only the keyring holds it.
GEMINI_SECRET = "google gemini api key"
CUSTOM_SECRET = "company ai api key"
# The providers that answer over OpenAI's language with a key of their own: their
# address setting, their model setting and their keyring name. "custom" has no
# default address: a company's endpoint is the one the user types.
KEYED_PROVIDERS = {
    "openai": (OPENAI_BIG_BRAIN_URL, "big_brain_openai_url", "big_brain_openai_model", OPENAI_SECRET),
    "gemini": (GEMINI_BIG_BRAIN_URL, "big_brain_gemini_url", "big_brain_gemini_model", GEMINI_SECRET),
    "custom": ("", "big_brain_custom_url", "big_brain_custom_model", CUSTOM_SECRET),
}
# What each provider is called in the one plain sentence a check speaks.
PROVIDER_NAMES = {
    "local": "Your local server",
    "claude": "Claude",
    "openai": "ChatGPT",
    "gemini": "Google Gemini",
    "custom": "Your company's AI",
}
# A detailed answer needs far more room than Ask AI's 768; vb03 decides what is
# actually spoken, so a big number only bounds the request.
DEFAULT_MAX_TOKENS = 2048


class BigBrainUnavailable(RuntimeError):
    """The big brain is off, down, or too slow to start: this turn is the small brain's."""


def _claude_secret() -> str:
    """The keyring name of the claude key, imported lazily to keep this module SDK-free."""
    from .claudebrain import ANTHROPIC_SECRET

    return ANTHROPIC_SECRET


def _provider_url(provider: str, settings: object | None = None) -> str:
    """What an unresponsive cloud provider is logged as; local logs its own URL."""
    if provider in KEYED_PROVIDERS:
        default_url, url_attr, _model_attr, _secret = KEYED_PROVIDERS[provider]
        return str(getattr(settings, url_attr, "") or default_url)
    return "https://api.anthropic.com/v1"


class BigBrain:
    """Ask the big brain for one streamed answer, or fail fast and hand the turn back."""

    def __init__(
        self,
        settings,
        *,
        availability_timeout: float = AVAILABILITY_TIMEOUT_SECONDS,
        availability_cache: float = AVAILABILITY_CACHE_SECONDS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        secrets: SecretStore | None = None,
    ) -> None:
        self.settings = settings
        self.availability_timeout = float(availability_timeout)
        self.availability_cache = float(availability_cache)
        self.max_tokens = int(max_tokens)
        # A cloud big brain's key (vx01): the keyring store, built on first use so a
        # local-only user never meets a keyring lookup. The value is never logged.
        self._secrets = secrets
        self._lock = threading.Lock()
        self._checked_at: float | None = None
        self._available = False
        self._models: list[str] = []

    # ---- the provider of crhy/voxa#137 (task vx01) -------------------------------

    @property
    def provider(self) -> str:
        """Which big brain answers: "local" (today), "claude", "openai", "gemini" or "custom"."""
        provider = str(getattr(self.settings, "big_brain_provider", "local") or "local")
        return provider if provider in {"local", "claude", *KEYED_PROVIDERS} else "local"

    @property
    def cloud(self) -> bool:
        """Whether this big brain answers from across the internet (and pays)."""
        return self.provider != "local"

    @property
    def reviews_answers(self) -> bool:
        """Whether vb04's background review may ask this big brain anything at all.

        A local big brain always may; a cloud one only when the user opted in with
        ``big_brain_review_cloud`` (vx01 step 5: each review sends a small-brain
        answer to a paid API). False stops the Reviewer before its probe.
        """
        return not self.cloud or bool(getattr(self.settings, "big_brain_review_cloud", False))

    @property
    def enabled(self) -> bool:
        """Whether the user wants a big brain at all (settings) and it has a way to answer."""
        return bool(self.settings.big_brain_enabled and (self.cloud or self.settings.big_brain_url))

    def secrets(self) -> SecretStore:
        """The keyring store on first use; the only path to a cloud key."""
        if self._secrets is None:
            self._secrets = default_store()
        return self._secrets

    def _secret(self, name: str) -> str:
        """The keyring's key for a cloud big brain, or "". Never logged, never stored."""
        return self.secrets().lookup(name)

    def client(self) -> OpenAICompatibleClient:
        """The f203 connector pointed at the big brain.

        "local": no key, base URL as configured, byte-identical to before vx01.
        "openai", "gemini" and "custom": the provider's own address with the keyring
        key sent as a Bearer token (the connector never keeps or logs it).
        """
        provider = self.provider
        if provider in KEYED_PROVIDERS:
            _default_url, url_attr, _model_attr, secret_name = KEYED_PROVIDERS[provider]
            url = str(getattr(self.settings, url_attr, "") or _default_url)
            return OpenAICompatibleClient(url, self.model, "", api_key=self._secret(secret_name))
        return OpenAICompatibleClient(self.settings.big_brain_url, self.settings.big_brain_model, "")

    @property
    def models(self) -> list[str]:
        """The model ids the last probe read; empty until the first probe."""
        return list(self._models)

    @property
    def model(self) -> str:
        """The model a request names: the configured one, else the server's first.

        Each provider names its own configured model: big_brain_model for the local
        server, big_brain_openai_model for ChatGPT, big_brain_claude_model for claude,
        big_brain_gemini_model for Gemini and big_brain_custom_model for a company's
        endpoint (vc137).
        """
        if self.provider in KEYED_PROVIDERS:
            _default_url, _url_attr, model_attr, _secret = KEYED_PROVIDERS[self.provider]
            return getattr(self.settings, model_attr, "") or (self._models[0] if self._models else "")
        if self.provider == "claude":
            return self.settings.big_brain_claude_model
        return self.settings.big_brain_model or (self._models[0] if self._models else "")

    def _cache_seconds(self) -> float:
        """How long a successful availability answer is trusted: 30 s local, 60 s cloud."""
        return self.availability_cache if not self.cloud else CLOUD_AVAILABILITY_CACHE_SECONDS

    def available(self) -> bool:
        """True when the big brain is answering; the result is cached its budget."""
        with self._lock:
            if self._checked_at is not None and time.monotonic() - self._checked_at < self._cache_seconds():
                return self._available
            return self._probe()

    def _probe(self) -> bool:
        """One GET /models (or, for claude, one keyring read); the only cost ``available`` has."""
        self._checked_at = time.monotonic()
        self._available = False
        self._models = []
        if not self.enabled:
            return False
        if self.provider == "claude":
            # Anthropic's API has no /models verb of ours to knock: claude is there
            # when the user set it up, and the key is the whole setup.
            self._available = bool(self._secret(_claude_secret()))
            return self._available
        if self.provider in KEYED_PROVIDERS and not self._secret(KEYED_PROVIDERS[self.provider][3]):
            # No key is kept for this provider: the endpoint will refuse, so ask nothing.
            return False
        timeout = self.availability_timeout if not self.cloud else CLOUD_AVAILABILITY_TIMEOUT_SECONDS
        try:
            self._models = self.client().list_models(timeout=timeout)
        except OpenAICompatibleError as exc:
            # A big brain that is not there is the small brain's business; the reason
            # is logged, never spoken, and never a refusal of anything.
            address = self.settings.big_brain_url if not self.cloud else _provider_url(self.provider, self.settings)
            log.debug("big brain is not answering at %s: %s", address, exc)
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
        if self.provider == "claude":
            # The SDK streams the answer itself; its own errors are already the
            # same "unavailable" the small brain answers for.
            return self._claude_brain().stream(list(messages))
        try:
            chunks = self.client().stream_chat(
                list(messages),
                model=self.model,
                first_token_timeout=(
                    self.settings.big_brain_cloud_first_token_s if self.cloud else self.settings.big_brain_first_token_s
                ),
                max_tokens=self.max_tokens,
                # vx01: chat_template_kwargs is llama.cpp-only and OpenAI rejects it
                # with a 400, so only the local server is asked to think by name; an
                # OpenAI gateway is turned off with reasoning_effort "minimal" alone.
                thinking=self.settings.big_brain_thinking if not self.cloud else None,
                reasoning_effort=("minimal" if self.provider == "openai" and not self.settings.big_brain_thinking else None),
                max_think_timeout=self.settings.big_brain_max_think_s,
            )
        except OpenAICompatibleError as exc:
            raise BigBrainUnavailable(str(exc)) from exc
        return self._deliver(chunks)

    def _claude_brain(self):
        """The claude brain of the "claude" provider, sharing this brain's keyring store."""
        from .claudebrain import ClaudeBrain

        return ClaudeBrain(self.settings, secrets=self._secrets)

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

        vx01 step 5: a cloud big brain never reviews unless the user opted in with
        ``big_brain_review_cloud`` - reviewing the little brain's answers means
        sending every one of them to a paid API, so the default asks nothing of
        the cloud and pays nothing.
        """
        if self.cloud and not getattr(self.settings, "big_brain_review_cloud", False):
            return AGREE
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


def check_big_brain(settings, *, secrets: SecretStore | None = None) -> tuple[bool, str]:
    """Whether the chosen big brain answers, as one plain sentence (vc137, #137).

    One probe, the same one a turn pays: a key that is not there is refused without
    asking the endpoint, and a company's address that answers nothing says so. The
    sentence names the provider and the result only - never the key, never a URL with
    credentials in it - so it is safe to speak, to show, and to keep in a label.
    """
    brain = BigBrain(settings, secrets=secrets)
    brain.invalidate()
    name = PROVIDER_NAMES.get(brain.provider, "The big brain")
    if brain.provider == "claude":
        # Anthropic's API has no probe of ours: the key is the whole setup.
        if brain.available():
            return True, f"{name} is set up with your key."
        return False, f"{name} has no key yet: paste one and press Enter."
    if not brain.settings.big_brain_enabled:
        return False, f"{name} is turned off."
    if not brain.settings.big_brain_url and brain.provider == "local":
        return False, f"{name} has no address yet."
    if brain.provider in KEYED_PROVIDERS and not brain._secret(KEYED_PROVIDERS[brain.provider][3]):
        return False, f"{name} has no key yet: paste one and press Enter."
    if brain.provider == "custom" and not brain.settings.big_brain_custom_url:
        return False, f"{name} has no address yet: type the address of your company's AI."
    if brain.available():
        return True, f"{name} answered with your key."
    return False, f"{name} did not answer: check the key and the address."
