"""The big-brain client of crhy/voxa#116: available, streaming, and never late.

A threaded http.server stands in for the OpenAI-compatible big brain (Strata on
this machine), so nothing here touches a real model, the network or a GPU. The
things speed (#69) depends on are each measured: an up server streams its text in
order, a down server is known in well under half a second, and a server that
starts its answer too late loses the turn at its own first-token budget.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voxa.agent.bigbrain import BigBrain, BigBrainUnavailable
from voxa.config import ConfigStore, Settings
from voxa.openai_compat import OpenAICompatibleClient

pytestmark = pytest.mark.slow

CANNED_MODELS = {"object": "list", "data": [{"id": "fake-big"}, {"id": "other-model"}]}
ANSWER = "The sky is red because of Rayleigh scattering, and it was measured twice."


def _split(text: str, size: int) -> list[str]:
    """The answer as SSE deltas would send it: fixed-size pieces, in order."""
    return [text[start : start + size] for start in range(0, len(text), size)]


class _Handler(BaseHTTPRequestHandler):
    """A stand-in OpenAI-compatible server: a /models list, then SSE chat completions.

    vb06 knobs on top of vb05's: ``reasoning_seconds`` streams a thinking scratchpad
    (delta.reasoning_content, like Strata) before the content, and
    ``keep_alive_seconds`` streams only comments and empty role deltas (the lines the
    vb05 report found never trip a socket-timeout deadline) before the content.
    """

    first_token_delay = 0.0
    reasoning_seconds = 0.0
    keep_alive_seconds = 0.0
    send_content = True
    models_hits = 0
    chat_hits = 0
    received: dict = {}

    def do_GET(self):  # noqa: N802 - http.server API
        if not self.path.endswith("/models"):
            self.send_error(404)
            return
        type(self).models_hits += 1
        body = json.dumps(CANNED_MODELS).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).chat_hits += 1
        type(self).received = {
            "path": self.path,
            "accept": self.headers.get("Accept"),
            "authorization": self.headers.get("Authorization"),
            "body": json.loads(raw.decode("utf-8")) if raw else None,
        }
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if type(self).first_token_delay:
            # Late enough to blow the caller's first-token budget, and still talking.
            time.sleep(type(self).first_token_delay)
        self._stream_answer()

    def _stream_answer(self) -> None:
        try:
            for seconds, delta in (
                (type(self).reasoning_seconds, {"reasoning_content": "thinking out loud"}),
                (type(self).keep_alive_seconds, {"role": "assistant", "content": ""}),
            ):
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    self._write_delta(delta)
                    if seconds >= 3.0:  # a keep-alive server also sends comments
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    time.sleep(0.3)
            if type(self).send_content:
                for delta in _split(ANSWER, 20):
                    self._write_delta({"content": delta})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:  # the caller gave up on the turn partway through
            return

    def _write_delta(self, delta: dict) -> None:
        event = json.dumps({"choices": [{"index": 0, "delta": delta}]})
        self.wfile.write(f"data: {event}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *_args) -> None:  # silence the default stderr logging
        return


@pytest.fixture()
def brain_server():
    """A fake big brain on a loopback port, URL including its /v1 base."""
    _Handler.first_token_delay = 0.0
    _Handler.reasoning_seconds = 0.0
    _Handler.keep_alive_seconds = 0.0
    _Handler.send_content = True
    _Handler.models_hits = 0
    _Handler.chat_hits = 0
    _Handler.received = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def dead_url() -> str:
    """A URL with nothing behind it: the big brain's server never started."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return f"http://127.0.0.1:{port}/v1"


def settings_for(url: str) -> Settings:
    settings = Settings(big_brain_enabled=True)
    settings.big_brain_url = url
    return settings


def test_the_defaults_are_the_two_brains_plan_numbered() -> None:
    defaults = Settings()
    assert defaults.big_brain_enabled is False
    assert defaults.big_brain_url == "http://127.0.0.1:8080/v1"
    assert defaults.big_brain_model == ""
    assert defaults.big_brain_first_token_s == 2.5
    assert defaults.big_brain_thinking is True  # rhY 2026-12-02: thinking on by default
    assert defaults.big_brain_max_think_s == 45.0


def test_fresh_install_never_probes_a_big_brain_until_enabled(tmp_path, brain_server) -> None:
    store = ConfigStore(tmp_path / "config.json")
    settings = store.load(migrate=False)
    settings.big_brain_url = brain_server
    assert BigBrain(settings).available() is False
    assert _Handler.models_hits == _Handler.chat_hits == 0

    settings.big_brain_enabled = True
    store.save(settings)
    assert BigBrain(store.load(migrate=False)).available() is True
    assert _Handler.models_hits == 1


def test_an_up_big_brain_streams_its_answer_in_order(brain_server) -> None:
    brain = BigBrain(settings_for(brain_server))
    assert brain.available() is True

    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert chunks == _split(ANSWER, 20)
    assert len(chunks) > 1, "the answer arrived as one block, not streamed"

    received = _Handler.received
    assert received["path"] == "/v1/chat/completions"
    assert received["accept"] == "text/event-stream"
    assert received["authorization"] is None  # a loopback endpoint is never sent a key
    body = received["body"]
    assert body["stream"] is True
    # Nothing is configured, so the server's first /models entry was taken.
    assert body["model"] == "fake-big"
    assert body["messages"][0]["content"] == "why is the sky red?"
    assert _Handler.models_hits == 1 and _Handler.chat_hits == 1


def test_the_configured_model_outranks_the_servers_own_first_one(brain_server) -> None:
    settings = settings_for(brain_server)
    settings.big_brain_model = "other-model"
    brain = BigBrain(settings)
    assert brain.available() is True
    assert brain.models == ["fake-big", "other-model"]
    assert brain.model == "other-model"
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert _Handler.received["body"]["model"] == "other-model"


def test_a_down_big_brain_is_known_false_in_under_half_a_second(dead_url) -> None:
    brain = BigBrain(settings_for(dead_url))
    started = time.monotonic()
    assert brain.available() is False
    elapsed = time.monotonic() - started
    assert elapsed < 0.4, f"the availability probe took {elapsed:.3f}s"


def test_a_down_big_brain_never_keeps_a_turn_waiting(dead_url) -> None:
    brain = BigBrain(settings_for(dead_url))
    started = time.monotonic()
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    assert time.monotonic() - started < 0.4


def test_a_late_first_token_gives_the_turn_back_at_its_own_budget(brain_server, monkeypatch) -> None:
    monkeypatch.setattr(_Handler, "first_token_delay", 4.0)
    brain = BigBrain(settings_for(brain_server))
    assert brain.available() is True  # the server is up; only its answer is late
    started = time.monotonic()
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "explain the weather like a physicist"}]))
    elapsed = time.monotonic() - started
    assert 2.3 <= elapsed < 3.5, f"the first-token budget was {elapsed:.2f}s, not the settings' ~2.5s"


def test_five_availability_checks_make_one_models_request(brain_server) -> None:
    brain = BigBrain(settings_for(brain_server))
    for _ in range(5):
        assert brain.available() is True
    assert _Handler.models_hits == 1
    assert brain.available() is True
    assert _Handler.models_hits == 1
    brain.invalidate()
    assert brain.available() is True
    assert _Handler.models_hits == 2


def test_a_disabled_big_brain_is_never_asked(brain_server) -> None:
    settings = settings_for(brain_server)
    settings.big_brain_enabled = False
    brain = BigBrain(settings)
    assert brain.available() is False
    assert _Handler.models_hits == 0
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "explain the weather"}]))
    assert _Handler.chat_hits == 0


# ---- vb06: a thinking big brain (crhy/voxa#116) ----------------------------------


def test_the_request_carries_the_users_thinking_choice(brain_server) -> None:
    brain = BigBrain(settings_for(brain_server))
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    body = _Handler.received["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "reasoning_effort" not in body


def test_thinking_off_sends_the_strata_disable_shape(brain_server) -> None:
    settings = settings_for(brain_server)
    settings.big_brain_thinking = False
    brain = BigBrain(settings)
    list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    body = _Handler.received["body"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["reasoning_effort"] == "none"  # exactly as the Strata small-brain client


def test_a_minute_of_the_big_brain_thinking_stops_at_its_cap_and_hands_the_turn_back(
    brain_server, monkeypatch
) -> None:
    # vb05 measured 1.0-18.6 s to the first content token with thinking on; the
    # shipped cap is 45 s (tested at the Settings default), here shortened to keep
    # the test honest but quick: the server thinks for 6 s and never reaches content
    # before the cap, so the small brain must get the turn at ~3 s, not at 6.
    monkeypatch.setattr(_Handler, "reasoning_seconds", 6.0)
    settings = settings_for(brain_server)
    settings.big_brain_max_think_s = 3.0
    brain = BigBrain(settings)
    assert brain.available() is True
    started = time.monotonic()
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "plan a week in japan"}]))
    elapsed = time.monotonic() - started
    assert 2.8 <= elapsed < 5.0, f"the think cap was enforced at {elapsed:.2f}s, not at ~3s"


def test_five_seconds_of_reasoning_keep_the_turn_alive_and_never_reach_speech(
    brain_server, monkeypatch
) -> None:
    monkeypatch.setattr(_Handler, "reasoning_seconds", 5.0)
    brain = BigBrain(settings_for(brain_server))
    started = time.monotonic()
    chunks = list(brain.stream([{"role": "user", "content": "why is the sky red?"}]))
    elapsed = time.monotonic() - started
    assert elapsed >= 4.5, "the reasoning stream ended early, not 5 s of thinking"
    assert chunks == _split(ANSWER, 20), "the spoken chunks must be the content deltas only"
    assert not any("thinking out loud" in chunk for chunk in chunks)


def test_keep_alives_are_no_delta_and_hand_the_turn_back_at_the_budget(
    brain_server, monkeypatch
) -> None:
    # vb05 bug (b): a llama.cpp-style server keeps lines coming (comments, empty role
    # deltas) while it has no word yet. As a socket timeout that never trips; as the
    # wall-clock liveness deadline of vb06 the turn is handed back at ~2.5 s.
    monkeypatch.setattr(_Handler, "keep_alive_seconds", 5.0)
    brain = BigBrain(settings_for(brain_server))
    assert brain.available() is True
    started = time.monotonic()
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "explain the weather like a physicist"}]))
    elapsed = time.monotonic() - started
    assert 2.3 <= elapsed < 4.0, f"the liveness budget was {elapsed:.2f}s, not the settings' ~2.5s"


def test_an_answer_that_is_nothing_but_thinking_hands_the_turn_back(
    brain_server, monkeypatch
) -> None:
    # Measured in the vb06 bench: a thinking completion can end with its scratchpad
    # and no answer at all. Speaking a bridge and then silence is not an option.
    monkeypatch.setattr(_Handler, "reasoning_seconds", 0.7)
    monkeypatch.setattr(_Handler, "send_content", False)
    brain = BigBrain(settings_for(brain_server))
    assert brain.available() is True
    with pytest.raises(BigBrainUnavailable):
        list(brain.stream([{"role": "user", "content": "what is the smallest planet?"}]))


def test_the_reasoning_callback_records_the_scratchpad_the_stream_does_not_speak_it(
    brain_server, monkeypatch
) -> None:
    # The bench (step 5) records first reasoning and first content deltas apart;
    # this is the connector verb it rides on.
    monkeypatch.setattr(_Handler, "reasoning_seconds", 1.2)
    client = OpenAICompatibleClient(brain_server, "", "")
    scratch: list[str] = []
    chunks = list(
        client.stream_chat(
            [{"role": "user", "content": "why is the sky red?"}],
            first_token_timeout=2.5,
            thinking=True,
            on_reasoning=scratch.append,
        )
    )
    assert chunks == _split(ANSWER, 20)
    assert scratch and all("thinking out loud" in part for part in scratch)
