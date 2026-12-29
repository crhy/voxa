"""The cloud big brains of crhy/voxa#137 (task vx01): ChatGPT and Claude.

Everything here is offline and keyless-for-real: a threaded http.server stands in
for OpenAI's gateway (and answers HTTP 400 on any field the real OpenAI would
reject, so sending llama.cpp's chat_template_kwargs can never pass unnoticed),
and the claude path runs against a fake ``anthropic`` client object. The keys
come from a fake keyring backend; nothing here touches the network, a real key
or Anthropic.

What the issue asked for is measured: the Bearer key travels, nothing
llama.cpp-specific does, the cloud probes wait 3 s and are trusted 60 s while the
local ones stay 0.3 s / 30 s, the provider "local" request body is byte-identical
to before vx01, the cloud first-delta window is 20 s of wall clock, thinking
from claude never reaches speech, a claude refusal hands the turn to the small
brain, and vb04's review asks nothing of a cloud provider it was not opted into.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from voxa.agent import claudebrain
from voxa.agent.bigbrain import BigBrain, BigBrainUnavailable, check_big_brain
from voxa.agent.brainreview import AGREE
from voxa.agent.claudebrain import ClaudeBrain
from voxa.agent.secrets import SecretStore
from voxa.config import Settings

pytestmark = pytest.mark.slow

ANSWER = "The sky is red because of Rayleigh scattering, and it was measured twice."


def _split(text: str, size: int) -> list[str]:
    """The answer as SSE deltas would send it: fixed-size pieces, in order."""
    return [text[start : start + size] for start in range(0, len(text), size)]


class FakeKeyring:
    """A stand-in keyring backend: the same three operations, an in-memory dict."""

    label = "fake"

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.values = dict(values or {})

    def get(self, key: str) -> str:
        return self.values.get(key, "")

    def set(self, key: str, value: str) -> bool:
        self.values[key] = value
        return True

    def delete(self, key: str) -> bool:
        return self.values.pop(key, None) is not None


def openai_store(key: str = "sk-fake-cloud") -> SecretStore:
    """A fake keyring holding the key SecretStore would derive from "openai api key"."""
    return SecretStore(FakeKeyring({"voxa/openai_api_key": key}))


# ---- the stand-in ChatGPT endpoint ------------------------------------------------


class _CloudHandler(BaseHTTPRequestHandler):
    """A gateway that answers 400 on any field the real OpenAI would reject.

    ``reject_unknown`` is the point: chat_template_kwargs is llama.cpp-only and
    the real OpenAI answers HTTP 400 for unknown fields (vx01 step 2), so a test
    that streams an answer proves the field was never sent. ``models_delay``
    slows GET /models to measure the probe budgets.
    """

    models_delay = 0.0
    reject_unknown = True
    chat_hits = 0
    models_hits = 0
    probe_authorization: str | None = None
    received: dict = {}

    KNOWN_FIELDS = {"model", "messages", "stream", "max_tokens", "reasoning_effort"}

    def do_GET(self):  # noqa: N802 - http.server API
        if not self.path.endswith("/models"):
            self.send_error(404)
            return
        type(self).models_hits += 1
        type(self).probe_authorization = self.headers.get("Authorization")
        if type(self).models_delay:
            time.sleep(type(self).models_delay)
        body = json.dumps(
            {"object": "list", "data": [{"id": "gpt-fake"}, {"id": "gpt-mini-fake"}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).chat_hits += 1
        body = json.loads(raw.decode("utf-8")) if raw else {}
        type(self).received = {
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "body": body,
        }
        unknown = set(body) - self.KNOWN_FIELDS
        if type(self).reject_unknown and unknown:
            # Exactly how api.openai.com treats a field it does not know.
            detail = json.dumps(
                {"error": {"message": f"Unknown field(s) {sorted(unknown)}", "type": "invalid_request_error"}}
            ).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(detail)))
            self.end_headers()
            self.wfile.write(detail)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta in _split(ANSWER, 20):
            event = json.dumps({"choices": [{"index": 0, "delta": {"content": delta}}]})
            self.wfile.write(f"data: {event}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *_args) -> None:  # silence the default stderr logging
        return


@pytest.fixture()
def cloud_server():
    """A fake corporate gateway on a loopback port; /models included, 400 on junk."""
    _CloudHandler.models_delay = 0.0
    _CloudHandler.reject_unknown = True
    _CloudHandler.chat_hits = 0
    _CloudHandler.models_hits = 0
    _CloudHandler.probe_authorization = None
    _CloudHandler.received = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CloudHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def settings_for(url: str, provider: str) -> Settings:
    """Settings as vx01 stores them: the provider names itself, the url is today's.

    Every provider keeps its own address, so the fake gateway is written into all of
    them: the test then measures which address the provider actually used.
    """
    settings = Settings(big_brain_enabled=True)
    settings.big_brain_url = url
    settings.big_brain_openai_url = url
    settings.big_brain_gemini_url = url
    settings.big_brain_custom_url = url
    settings.big_brain_provider = provider
    return settings


# ---- the settings the issue asks for ----------------------------------------------


def test_the_defaults_are_the_providers_the_issue_named() -> None:
    defaults = Settings()
    assert defaults.big_brain_provider == "local"  # "local" = today, unchanged
    assert defaults.big_brain_openai_model == "gpt-5"
    assert defaults.big_brain_claude_model == "claude-opus-5-5"  # exactly, no date suffix
    assert defaults.big_brain_claude_effort == "medium"
    assert defaults.big_brain_cloud_first_token_s == 20.0
    assert defaults.big_brain_review_cloud is False  # reviews never pay by default


def test_a_stale_provider_or_effort_falls_back_to_todays_values() -> None:
    settings = Settings()
    settings.big_brain_provider = "google-gemini"
    settings.big_brain_claude_effort = "Light"
    settings.big_brain_openai_model = "   "
    settings.normalized()
    assert settings.big_brain_provider == "local"
    assert settings.big_brain_claude_effort == "medium"
    assert settings.big_brain_openai_model == "gpt-5"
    assert settings.big_brain_claude_model == "claude-opus-5-5"


# ---- the OpenAI path (step 2) ------------------------------------------------------


def test_the_openai_big_brain_sends_the_key_and_nothing_llama_cpp(cloud_server) -> None:
    brain = BigBrain(settings_for(cloud_server, "openai"), secrets=openai_store())
    assert brain.available() is True
    assert _CloudHandler.probe_authorization == "Bearer sk-fake-cloud"  # even the probe pays

    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert chunks == _split(ANSWER, 20)  # the gateway 400s anything llama.cpp-specific
    received = _CloudHandler.received
    assert received["path"] == "/v1/chat/completions"
    assert received["authorization"] == "Bearer sk-fake-cloud"
    body = received["body"]
    assert body["model"] == "gpt-5"
    assert "chat_template_kwargs" not in body
    assert "reasoning_effort" not in body  # thinking is on by default: say nothing


def test_the_model_choice_is_the_users_editable_openai_one(cloud_server) -> None:
    settings = settings_for(cloud_server, "openai")
    settings.big_brain_openai_model = "gpt-5-mini"
    brain = BigBrain(settings, secrets=openai_store())
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert _CloudHandler.received["body"]["model"] == "gpt-5-mini"


def test_thinking_off_asks_openai_for_the_least_it_has(cloud_server) -> None:
    settings = settings_for(cloud_server, "openai")
    settings.big_brain_thinking = False
    brain = BigBrain(settings, secrets=openai_store())
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    body = _CloudHandler.received["body"]
    assert body["reasoning_effort"] == "minimal"
    assert "chat_template_kwargs" not in body  # nothing else turns thinking off at OpenAI


def test_the_cloud_probe_waits_3s_and_the_local_one_stays_at_03(cloud_server, monkeypatch) -> None:
    monkeypatch.setattr(_CloudHandler, "models_delay", 0.5)
    local = BigBrain(settings_for(cloud_server, "local"))
    started = time.monotonic()
    assert local.available() is False, "the local probe waited out its 0.3 s budget"
    assert time.monotonic() - started < 1.5
    cloud = BigBrain(settings_for(cloud_server, "openai"), secrets=openai_store())
    assert cloud.available() is True, "3 s is the cloud probe's budget, 0.3 s is not"


def test_five_availability_checks_make_one_models_request_for_60_seconds(cloud_server) -> None:
    brain = BigBrain(settings_for(cloud_server, "openai"), secrets=openai_store())
    for _ in range(5):
        assert brain.available() is True
    assert _CloudHandler.models_hits == 1
    brain.invalidate()
    assert brain.available() is True
    assert _CloudHandler.models_hits == 2


def test_no_openai_key_is_no_openai_big_brain(cloud_server) -> None:
    brain = BigBrain(settings_for(cloud_server, "openai"), secrets=SecretStore(FakeKeyring()))
    assert brain.available() is False
    assert _CloudHandler.models_hits == 0


def test_provider_local_still_sends_exactly_the_old_request_body(cloud_server, monkeypatch) -> None:
    # Step 6: byte-identical to today - the whole body, not just the fields vx01 has.
    monkeypatch.setattr(_CloudHandler, "reject_unknown", False)
    brain = BigBrain(settings_for(cloud_server, "local"))
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert _CloudHandler.received["body"] == {
        "messages": [{"role": "user", "content": "why is the sky red?"}],
        "stream": True,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": True},
        "model": "gpt-fake",
    }
    assert _CloudHandler.received["authorization"] is None  # a loopback is never sent a key


# ---- the review opt-in (step 5) -----------------------------------------------------


def test_the_cloud_big_brain_reviews_only_when_the_user_asked_for_it(cloud_server) -> None:
    settings = settings_for(cloud_server, "openai")
    brain = BigBrain(settings, secrets=openai_store())
    assert brain.reviews_answers is False
    assert brain.review_verdict("why is the sky red?", "because of rain") == AGREE
    assert _CloudHandler.chat_hits == 0, "a review nobody opted into sent a request to a paid API"

    settings.big_brain_review_cloud = True
    brain.invalidate()
    assert brain.reviews_answers is True
    brain.review_verdict("why is the sky red?", "because of rain")
    assert _CloudHandler.chat_hits == 1


def test_the_local_big_brain_keeps_reviewing_as_always(cloud_server) -> None:
    brain = BigBrain(settings_for(cloud_server, "local"))
    assert brain.reviews_answers is True


# ---- the claude path (step 3) --------------------------------------------------------


class _FakeStream:
    """The anthropic streaming context: events, then get_final_message()."""

    def __init__(self, events: list, final: object) -> None:
        self._events = events
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def __iter__(self):
        return iter(self._events)

    def get_final_message(self):
        return self._final


def _make_fake_sdk(events: list, final: object, captured: dict):
    """A stand-in for the ``anthropic`` module; the capture keeps the call kwargs."""

    class _Messages:
        def stream(self, **kwargs):
            captured["kwargs"] = kwargs
            return _FakeStream(events, final)

    class _Beta:
        messages = _Messages()

    class _Anthropic:
        def __init__(self, *, api_key: str, **kwargs) -> None:
            captured.setdefault("keys", []).append(api_key)
            self.beta = _Beta()

    return SimpleNamespace(Anthropic=_Anthropic)


def _thinking_then_text() -> list:
    return [
        SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="thinking")),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="hmm")),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="The sky ")),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="is red.")),
    ]


def claude_settings() -> Settings:
    settings = Settings(big_brain_enabled=True)
    settings.big_brain_provider = "claude"
    return settings


def claude_store(key: str = "sk-ant-fake") -> SecretStore:
    return SecretStore(FakeKeyring({"voxa/anthropic_api_key": key}))


def test_the_claude_request_is_the_shape_the_docs_give(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        claudebrain,
        "anthropic",
        _make_fake_sdk(_thinking_then_text(), SimpleNamespace(stop_reason="end_turn"), captured),
    )
    brain = ClaudeBrain(claude_settings(), secrets=claude_store())
    assert brain.available() is True

    chunks = list(
        brain.stream(
            [
                {"role": "system", "content": "You are Voxa."},
                {"role": "system", "content": "Speak warmly."},
                {"role": "user", "content": "why is the sky red?"},
                {"role": "assistant", "content": "good question."},
                {"role": "user", "content": "answer it"},
            ]
        )
    )
    # thinking deltas keep the turn alive and never speak; text deltas are the chunks.
    assert chunks == ["The sky ", "is red."]
    kwargs = captured["kwargs"]
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["max_tokens"] == 8000
    assert kwargs["system"] == "You are Voxa.\n\nSpeak warmly."
    assert kwargs["messages"] == [
        {"role": "user", "content": "why is the sky red?"},
        {"role": "assistant", "content": "good question."},
        {"role": "user", "content": "answer it"},
    ]
    assert kwargs["output_config"] == {"effort": "medium"}
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
    assert kwargs["fallbacks"] == "default"
    for absent in ("thinking", "temperature", "top_p", "top_k"):
        assert absent not in kwargs, f"claude rejects nothing, and we do not send {absent}"
    assert captured["keys"] == ["sk-ant-fake"]  # the key came from the fake SecretStore


def test_the_effort_and_model_are_the_users_editable_ones(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        claudebrain, "anthropic", _make_fake_sdk(_thinking_then_text(), SimpleNamespace(stop_reason="end_turn"), captured)
    )
    settings = claude_settings()
    settings.big_brain_claude_model = "claude-opus-5-5"
    settings.big_brain_claude_effort = "xhigh"
    chunks = list(ClaudeBrain(settings, secrets=claude_store()).stream([{"role": "user", "content": "hi"}]))
    assert captured["kwargs"]["model"] == "claude-opus-5-5"
    assert captured["kwargs"]["output_config"] == {"effort": "xhigh"}
    assert chunks == ["The sky ", "is red."]


def test_a_claude_refusal_hands_the_turn_to_the_small_brain(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        claudebrain,
        "anthropic",
        _make_fake_sdk(
            [SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="Sorry, I "))],
            SimpleNamespace(stop_reason="refusal"),
            captured,
        ),
    )
    brain = ClaudeBrain(claude_settings(), secrets=claude_store())
    with pytest.raises(BigBrainUnavailable) as exc:
        list(brain.stream([{"role": "user", "content": "draw me a map"}]))
    assert "refusal" in str(exc.value) or "refused" in str(exc.value)


def test_an_answer_that_is_nothing_but_thinking_hands_the_turn_back(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        claudebrain,
        "anthropic",
        _make_fake_sdk(
            [
                SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="thinking")),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta", thinking="mm")),
            ],
            SimpleNamespace(stop_reason="end_turn"),
            captured,
        ),
    )
    brain = ClaudeBrain(claude_settings(), secrets=claude_store())
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "hm"}]))


def test_no_key_means_no_claude_and_no_call(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(claudebrain, "anthropic", _make_fake_sdk([], SimpleNamespace(stop_reason="end_turn"), captured))
    brain = ClaudeBrain(claude_settings(), secrets=SecretStore(FakeKeyring()))
    assert brain.available() is False
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "hi"}]))
    assert captured == {}, "claude was asked although no key was kept"


def test_an_sdk_error_never_carries_the_key(monkeypatch) -> None:
    class _Boom:
        def stream(self, **kwargs):
            raise RuntimeError("invalid api key sk-ant-fake given")

    class _Beta:
        messages = _Boom()

    class _Anthropic:
        def __init__(self, *, api_key: str, **kwargs) -> None:
            self.beta = _Beta()

    monkeypatch.setattr(claudebrain, "anthropic", SimpleNamespace(Anthropic=_Anthropic))
    brain = ClaudeBrain(claude_settings(), secrets=claude_store())
    with pytest.raises(BigBrainUnavailable) as exc:
        list(brain.stream([{"role": "user", "content": "hi"}]))
    assert "sk-ant-fake" not in str(exc.value)
    assert "api key" in str(exc.value)


# ---- the provider wiring through the vb03/vb04/vb06 paths ----------------------------


def test_the_big_brain_dispatches_claude_and_never_opens_the_gateway(cloud_server, monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        claudebrain,
        "anthropic",
        _make_fake_sdk(_thinking_then_text(), SimpleNamespace(stop_reason="end_turn"), captured),
    )
    brain = BigBrain(settings_for(cloud_server, "claude"), secrets=claude_store())
    assert brain.available() is True
    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert chunks == ["The sky ", "is red."]
    assert _CloudHandler.chat_hits == 0 and _CloudHandler.models_hits == 0


def test_the_cloud_first_delta_window_is_the_20s_setting(cloud_server, monkeypatch) -> None:
    # A gateway that sends nothing is handed back at the cloud budget, not the local
    # 2.5 s: at 4 s of silence the turn is still alive, at 20.5 s it is lost.
    class _Silent(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"object": "list", "data": [{"id": "gpt-fake"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for _ in range(60):
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    time.sleep(0.5)
            except OSError:
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Silent)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        brain = BigBrain(settings_for(f"http://{host}:{port}/v1", "openai"), secrets=openai_store())
        assert brain.available() is True
        started = time.monotonic()
        with pytest.raises(BigBrainUnavailable):
            list(brain.stream([{"role": "user", "content": "explain the weather"}]))
        elapsed = time.monotonic() - started
        assert 19.5 <= elapsed < 23.0, f"the cloud first-token window was {elapsed:.1f}s, not ~20s"
    finally:
        server.shutdown()
        server.server_close()


# ---- Google Gemini and a company's own AI (task vc137, issue #137) -------------------


GEMINI_KEY = "AIzaSy-fake-gemini-key"
COMPANY_KEY = "corp-token-abc"


def gemini_store(key: str = GEMINI_KEY) -> SecretStore:
    """A fake keyring holding the key SecretStore derives from "google gemini api key"."""
    return SecretStore(FakeKeyring({"voxa/google_gemini_api_key": key}))


def company_store(key: str = COMPANY_KEY) -> SecretStore:
    return SecretStore(FakeKeyring({"voxa/company_ai_api_key": key}))


def test_google_gemini_is_one_of_the_big_brains_with_googles_own_address() -> None:
    defaults = Settings()
    assert defaults.big_brain_gemini_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert defaults.big_brain_gemini_model == "gemini-4-carbon"
    assert defaults.big_brain_custom_url == ""
    assert defaults.big_brain_custom_model == ""


def test_gemini_answers_over_the_openai_way_with_googles_model(cloud_server) -> None:
    brain = BigBrain(settings_for(cloud_server, "gemini"), secrets=gemini_store())
    assert brain.available() is True
    assert _CloudHandler.probe_authorization == f"Bearer {GEMINI_KEY}"

    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert chunks == _split(ANSWER, 20)
    received = _CloudHandler.received
    assert received["path"] == "/v1/chat/completions"
    assert received["authorization"] == f"Bearer {GEMINI_KEY}"
    body = received["body"]
    assert body["model"] == "gemini-4-carbon"
    assert "chat_template_kwargs" not in body  # nothing llama.cpp-specific reaches Google
    assert "reasoning_effort" not in body


def test_the_gemini_model_is_the_users_editable_one(cloud_server) -> None:
    settings = settings_for(cloud_server, "gemini")
    settings.big_brain_gemini_model = "gemini-helium"
    brain = BigBrain(settings, secrets=gemini_store())
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert _CloudHandler.received["body"]["model"] == "gemini-helium"


def test_a_company_ai_is_an_address_and_a_key_over_the_same_way(cloud_server) -> None:
    settings = settings_for(cloud_server, "custom")
    settings.big_brain_custom_model = "acme-gpt"
    brain = BigBrain(settings, secrets=company_store())
    assert brain.available() is True

    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert chunks == _split(ANSWER, 20)
    assert _CloudHandler.received["body"]["model"] == "acme-gpt"
    assert _CloudHandler.received["authorization"] == f"Bearer {COMPANY_KEY}"


def test_the_company_address_is_the_one_typed(cloud_server) -> None:
    settings = settings_for(cloud_server, "custom")
    settings.big_brain_custom_url = f"{cloud_server}/openai"
    settings.big_brain_custom_model = "acme-gpt"
    brain = BigBrain(settings, secrets=company_store())
    assert brain.available() is True
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert _CloudHandler.received["path"] == "/v1/openai/chat/completions"


def test_no_key_means_no_gemini_and_no_company_brain(cloud_server) -> None:
    empty = SecretStore(FakeKeyring())
    assert BigBrain(settings_for(cloud_server, "gemini"), secrets=empty).available() is False
    assert BigBrain(settings_for(cloud_server, "custom"), secrets=empty).available() is False
    assert _CloudHandler.models_hits == 0, "a provider with no key was asked anyway"


def test_gemini_and_the_company_ai_are_cloud_brains_that_pay(cloud_server) -> None:
    for provider in ("gemini", "custom"):
        settings = settings_for(cloud_server, provider)
        brain = BigBrain(settings, secrets=gemini_store())
        assert brain.cloud is True
        assert brain.reviews_answers is False  # vb04 never pays by default
        settings.big_brain_review_cloud = True
        assert brain.reviews_answers is True


def test_choices_already_saved_stay_valid() -> None:
    for provider in ("local", "claude", "openai"):
        settings = Settings(big_brain_enabled=True, big_brain_provider=provider)
        settings.normalized()
        assert settings.big_brain_provider == provider


def test_the_check_of_a_key_is_one_plain_sentence_that_hides_the_key(cloud_server) -> None:
    settings = settings_for(cloud_server, "gemini")
    ok, sentence = check_big_brain(settings, secrets=gemini_store())
    assert ok is True
    assert sentence.endswith(".")
    assert len(sentence.split(". ")) == 1  # one plain sentence, not a paragraph
    assert GEMINI_KEY not in sentence


def test_a_big_brain_that_is_not_there_says_so_in_one_sentence(cloud_server) -> None:
    settings = settings_for(cloud_server, "gemini")
    settings.big_brain_gemini_url = "http://127.0.0.1:9/v1"  # nothing listens there
    ok, sentence = check_big_brain(settings, secrets=gemini_store())
    assert ok is False
    assert sentence.endswith(".")
    assert GEMINI_KEY not in sentence


def test_a_pasted_key_lives_only_in_the_keyring(tmp_path: Path, cloud_server, caplog) -> None:
    """Step 4: the key is in the keyring and nowhere else - not in settings, the config
    file, the sentence Voxa speaks, or a log line of a failed check."""
    key = "AIzaSy-never-written-down"
    settings = settings_for(cloud_server, "gemini")
    settings.big_brain_gemini_url = "http://127.0.0.1:9/v1"
    with caplog.at_level(logging.DEBUG):
        check_big_brain(settings, secrets=gemini_store(key))
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(asdict(settings)), encoding="utf-8")
    text = config_file.read_text(encoding="utf-8") + caplog.text
    assert key not in text
    assert "voxa/google_gemini_api_key" in gemini_store(key).backend.values  # the keyring holds it
