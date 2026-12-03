"""The two brains wired into the reply path (crhy/voxa#116, task vb03).

The decision point is the query controller's own worker - the place where a
free-form (non-tool) reply is generated and streamed to speech - so these
tests drive that controller with fake small and big backends and fake hooks:
no GTK, no display, no model and no network. What the wiring must do is
measured, not asserted in passing:

* easy text answers on the small brain and never touches the big one;
* hard text streams from the big brain and that text is spoken;
* a big brain whose first token needs 2 s still speaks its first thing within
  0.9 s (the bridge line) while the answer keeps streaming behind it;
* a big brain that is down answers with the small brain with under 0.5 s extra
  and no extra words;
* every turn records which brain answered into the opt-in turn log.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from voxa.agent.bigbrain import BigBrain, BigBrainUnavailable
from voxa.agent.turnlog import TurnLog
from voxa.config import Settings
from voxa.conversation import ConversationHistory
from voxa.query_controller import BRIDGE_LINES, THINKING_STATUS_LINE, QueryController


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class FakeHooks:
    """Every hook the controller may reach; spoken text and batches carry a timestamp."""

    def __init__(self, generation: int = 1) -> None:
        self.calls: list[tuple] = []
        self.generation = generation
        self.web_enabled_flag = False
        self.managed = False
        self.conversation = True
        self._clock_start = time.monotonic()

    def _now(self) -> float:
        return time.monotonic() - self._clock_start

    def schedule(self, fn, *args):
        return fn(*args)

    def current(self, generation, cancel_event):
        return generation == self.generation

    def query_generation(self):
        return self.generation

    def current_cancel(self):
        return threading.Event()

    def new_query(self, cancel_previous=True):
        self.generation += 1
        return self.generation, threading.Event()

    def status(self, text):
        self.calls.append(("status", text))

    def status_busy(self, text):
        self.calls.append(("status_busy", text))

    def toast(self, text):
        self.calls.append(("toast", text))

    def assistant_state(self, state, detail):
        self.calls.append(("state", state, detail))

    def idle_status(self):
        return "Ready."

    def set_busy(self, sensitive):
        self.calls.append(("set_busy", sensitive))

    def show_reply(self, text):
        self.calls.append(("show_reply", text))

    def show_answer(self, text):
        self.calls.append(("answer", text))

    def append_batch(self, batch, generation, cancel_event):
        self.calls.append(("batch", batch, self._now()))

    def task_end(self, *args):
        self.calls.append(("task_end", *args))

    def assistant_active(self):
        return True

    def reply_finished(self, waiting):
        self.calls.append(("reply_finished", waiting))

    def fail_assistant(self, reason):
        self.calls.append(("fail", reason))

    def conversation_active(self):
        return self.conversation

    def waiting_for_prompt(self):
        return False

    def speak(self, text):
        self.calls.append(("speak", text, self._now()))

    def early_speech_finish(self, spoken, generation):
        return False

    def reset_early_speech(self):
        self.calls.append(("reset_early",))

    def auto_speak_enabled(self):
        return False

    def auto_speak(self):
        self.calls.append(("auto_speak",))

    def log_action(self, *args, **kwargs):
        self.calls.append(("log", args, kwargs))

    def cmd_timings(self, when):
        return {}

    def tool_ran(self):
        return False

    def web_enabled(self):
        return self.web_enabled_flag

    def web_mode(self):
        return "auto"

    def web_search_started(self, query, generation, cancel_event):
        self.calls.append(("web", query))

    def web_unavailable(self, generation, cancel_event):
        self.calls.append(("web_unavailable",))

    def ticker_start(self, callback):
        return 1

    def ticker_stop(self, source):
        self.calls.append(("ticker_stop", source))

    def managed_backend(self):
        return self.managed

    def restart_backend(self):
        self.calls.append(("restart",))

    def models_refreshed(self):
        self.calls.append(("models",))

    def backend_label(self):
        return "Ollama"

    def chat_model(self):
        return "m"

    def tools(self):
        return None

    def browser_step(self, detail, generation, cancel_event):
        self.calls.append(("browser_step", detail))

    def open_url(self, url, original):
        self.calls.append(("open_url", url, original))


class FakeSmallBrain:
    """Today's path: a streamed answer from the small (Ollama) client."""

    def __init__(self, chunks=("the ", "small ", "brain ", "answers."), answer="the small brain answers.") -> None:
        self.chunks = list(chunks)
        self.answer = answer
        self.asked = 0

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str = ""):
        return True

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.asked += 1
        for chunk in self.chunks:
            on_chunk(chunk)
        return self.answer


class NeverAnsweringSmallBrain(FakeSmallBrain):
    """The small path must be untouchable while the big brain answers."""

    def generate_stream(self, **kwargs):  # noqa: D401 - a trap, not a feature
        raise AssertionError("the small brain was asked although the big brain had this turn")


class FakeBigBrain:
    """A stand-in for the vb02 BigBrain: stream(messages) yields text chunks."""

    def __init__(self, chunks=(), first_token_delay: float = 0.0, answer="", down: bool = False) -> None:
        self.chunks = list(chunks)
        self.answer = answer or "".join(chunks)
        self.first_token_delay = first_token_delay
        self.down = down
        self.seen_messages: list[list[dict]] = []

    def stream(self, messages):
        if self.down:
            raise BigBrainUnavailable("fake big brain is down")
        self.seen_messages.append(list(messages))

        def produce():
            if self.first_token_delay:
                time.sleep(self.first_token_delay)
            yield from self.chunks

        return produce()

    @property
    def calls(self) -> int:
        return len(self.seen_messages)


def make_controller(hooks, small, big=None, turn_log=None) -> QueryController:
    return QueryController(
        backend=lambda: small,
        ui=hooks,
        history=ConversationHistory("system", 8),
        big_brain=big,
        turn_log=turn_log,
    )


def ask(controller, hooks, prompt, generation=1):
    controller.ask(
        model="m",
        prompt=prompt,
        messages=[{"role": "user", "content": prompt}],
        heard=prompt,
        generation=generation,
        cancel_event=threading.Event(),
    )


EASY = "what time is it"
HARD = "explain why the sky is red, in detail"
BIG_TEXT = "Rayleigh scattering sends the blue part of sunlight down first, and it was measured twice."


def _finished(hooks) -> bool:
    return any(call[0] == "task_end" and call[1] == "done" for call in hooks.calls)


def _spoken_times(hooks) -> list[float]:
    """When the ear heard anything: bridge lines (speak) and streamed batches."""
    return [call[2] for call in hooks.calls if call[0] in ("speak", "batch")]


def test_easy_text_answers_on_the_small_brain_never_touching_the_big_one() -> None:
    hooks = FakeHooks()
    small, big = FakeSmallBrain(), FakeBigBrain(chunks=["should never stream"])
    controller = make_controller(hooks, small, big)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: ("answer", "the small brain answers.") in hooks.calls)
    assert big.calls == 0, "the big brain was asked although the router said small"
    assert small.asked == 1


def test_hard_text_streams_from_the_big_brain_and_that_text_is_spoken() -> None:
    hooks = FakeHooks()
    small, big = (
        NeverAnsweringSmallBrain(),
        FakeBigBrain(chunks=[BIG_TEXT[i : i + 12] for i in range(0, len(BIG_TEXT), 12)]),
    )
    controller = make_controller(hooks, small, big)
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", BIG_TEXT) in hooks.calls)
    assert big.calls == 1
    assert big.seen_messages[0][-1]["content"] == HARD
    streamed = "".join(call[1] for call in hooks.calls if call[0] == "batch")
    assert streamed == BIG_TEXT, "the big brain's answer did not reach the sentence streamer"
    assert controller.last_brain == "big"


def test_a_big_brain_slow_to_start_speaks_a_bridge_line_within_half_a_second_more() -> None:
    hooks = FakeHooks()
    small, big = NeverAnsweringSmallBrain(), FakeBigBrain(chunks=[BIG_TEXT], first_token_delay=2.0)
    controller = make_controller(hooks, small, big)
    started = time.monotonic()
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", BIG_TEXT) in hooks.calls)
    total = time.monotonic() - started
    assert total > 1.5, "the fake big brain answered before its 2 s first token"
    first_spoken = min(_spoken_times(hooks), default=99.0)
    assert first_spoken <= 0.9, f"nothing was spoken for {first_spoken:.2f} s"
    bridges = [call[1] for call in hooks.calls if call[0] == "speak" and call[1] in BRIDGE_LINES]
    assert len(bridges) == 1, "exactly one bridge line must speak while the big brain keeps streaming"
    # the answer itself still follows the bridge
    assert "".join(call[1] for call in hooks.calls if call[0] == "batch") == BIG_TEXT


def test_a_down_big_brain_answers_with_the_small_brain_with_no_extra_words() -> None:
    hooks = FakeHooks()
    small, big = FakeSmallBrain(), FakeBigBrain(down=True)
    controller = make_controller(hooks, small, big)
    started = time.monotonic()
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", "the small brain answers.") in hooks.calls)
    extra = time.monotonic() - started
    assert extra < 0.5, f"the fallback cost {extra:.2f} s, over the 0.5 s budget"
    assert small.asked == 1 and big.calls == 0
    spoken = [call[1] for call in hooks.calls if call[0] == "speak"]
    assert spoken == ["the small brain answers."], "the fallback added words of its own"
    assert not any(call[0] == "speak" and call[1] in BRIDGE_LINES for call in hooks.calls)
    assert not any("Sorry" in str(call) for call in hooks.calls)


def test_the_turn_log_records_which_brain_answered(tmp_path) -> None:
    log = TurnLog(tmp_path / "turns.jsonl", enabled=True)
    hooks = FakeHooks()
    small, big = FakeSmallBrain(), FakeBigBrain(chunks=[BIG_TEXT])
    controller = make_controller(hooks, small, big, turn_log=log)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: ("answer", "the small brain answers.") in hooks.calls)
    hooks.generation = 2
    ask(controller, hooks, HARD, generation=2)
    assert _wait_for(lambda: big.calls == 1)
    assert _wait_for(lambda: len(log.read()) == 2)
    records = log.read()
    assert records[0]["brain"] == "little" and records[0]["escalated"] is False
    assert records[1]["brain"] == "big" and records[1]["escalated"] is True
    assert records[1]["kind"] == "model"


def test_a_fallen_back_turn_logs_the_escalation_and_the_small_brain_together(tmp_path) -> None:
    log = TurnLog(tmp_path / "turns.jsonl", enabled=True)
    hooks = FakeHooks()
    small, big = FakeSmallBrain(), FakeBigBrain(down=True)
    controller = make_controller(hooks, small, big, turn_log=log)
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", "the small brain answers.") in hooks.calls)
    assert _wait_for(lambda: len(log.read()) == 1)
    (record,) = log.read()
    assert record["brain"] == "little"
    assert record["escalated"] is True and record["escalate_reason"] == "rules"


def test_a_follow_up_on_a_big_answer_stays_on_the_big_brain() -> None:
    hooks = FakeHooks()
    small, big = NeverAnsweringSmallBrain(), FakeBigBrain(chunks=[BIG_TEXT, BIG_TEXT])
    controller = make_controller(hooks, small, big)
    ask(controller, hooks, HARD, generation=1)
    hooks.generation = 2
    assert _wait_for(lambda: big.calls == 1)
    assert _wait_for(lambda: controller.last_brain == "big")
    ask(controller, hooks, "what about the moon?", generation=2)
    assert _wait_for(lambda: big.calls == 2), "the follow-up left the brain that just answered"


# ---- vb06: a big brain that thinks, out loud to itself (crhy/voxa#116) -----------


def test_a_big_brain_still_writing_at_eight_seconds_speaks_the_bridge_and_one_status_line() -> None:
    hooks = FakeHooks()
    small, big = NeverAnsweringSmallBrain(), FakeBigBrain(chunks=[BIG_TEXT], first_token_delay=9.0)
    controller = make_controller(hooks, small, big)
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", BIG_TEXT) in hooks.calls, timeout=14.0)
    statuses = [call for call in hooks.calls if call[0] == "speak" and len(call) > 1 and call[1] == THINKING_STATUS_LINE]
    assert len(statuses) == 1, "one status line, never a second one, while the big brain keeps writing"
    assert 7.5 <= statuses[0][2] <= 9.5, f"the status line spoke at {statuses[0][2]:.2f}s, not at ~8s"
    assert not any("?" in call[1] for call in hooks.calls if call[0] == "speak" and len(call) > 1)
    bridges = [call for call in hooks.calls if call[0] == "speak" and call[1] in BRIDGE_LINES]
    assert len(bridges) == 1, "the bridge line still speaks once at 0.8 s"
    assert bridges[0][2] <= 0.9
    assert "".join(call[1] for call in hooks.calls if call[0] == "batch") == BIG_TEXT


def test_a_big_brain_that_starts_writing_by_eight_seconds_never_says_the_status_line() -> None:
    hooks = FakeHooks()
    small, big = NeverAnsweringSmallBrain(), FakeBigBrain(chunks=[BIG_TEXT], first_token_delay=5.0)
    controller = make_controller(hooks, small, big)
    ask(controller, hooks, HARD)
    assert _wait_for(lambda: ("answer", BIG_TEXT) in hooks.calls, timeout=9.0)
    assert not any(
        call[0] == "speak" and len(call) > 1 and call[1] == THINKING_STATUS_LINE for call in hooks.calls
    ), "content arrived by 8 s: the status line has no business speaking"
    assert sum(1 for call in hooks.calls if call[0] == "speak" and call[1] in BRIDGE_LINES) == 1


class _ThinkingOnlyHandler(BaseHTTPRequestHandler):
    """A big brain that only ever thinks: reasoning deltas, forever, no content."""

    def do_GET(self):  # noqa: N802 - http.server API
        if not self.path.endswith("/models"):
            self.send_error(404)
            return
        body = json.dumps({"object": "list", "data": [{"id": "fake-big"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server API
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                event = json.dumps({"choices": [{"index": 0, "delta": {"reasoning_content": "hmm"}}]})
                self.wfile.write(f"data: {event}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.3)
        except OSError:  # the caller gave up on the turn
            return

    def log_message(self, *_args) -> None:  # noqa: D401 - silence the default stderr logging
        return


class WebCapableSmallBrain(FakeSmallBrain):
    """The real Ollama client advertises capabilities(), and the web path of the
    worker only runs for a client that does; this one does too."""

    def capabilities(self):
        from voxa.backend import BackendCapabilities

        return BackendCapabilities(managed=True, serves_one_at_a_time=False, installs_by_pull=False)


def test_a_price_question_forces_a_web_lookup_before_answering(monkeypatch) -> None:
    """Office holder, price, weather: the answer goes stale, so Voxa looks it up (vb07)."""
    from voxa import websearch

    searched: list[str] = []

    def fake_search(query: str):
        searched.append(query)
        return [
            websearch.SearchResult(
                "Coffee prices", "https://example.com/coffee", "A cup of coffee costs about 2.50 euros."
            )
        ]

    monkeypatch.setattr(websearch, "search", fake_search)
    asked: list[str] = []

    class Answerer(WebCapableSmallBrain):
        def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None) -> str:
            self.asked += 1
            asked.append(messages[-1]["content"] if messages else prompt)
            on_chunk("A cup of coffee costs 2.50 euros.")
            return "A cup of coffee costs 2.50 euros."

    hooks = FakeHooks()
    hooks.web_enabled_flag = True
    controller = make_controller(hooks, Answerer())
    ask(controller, hooks, "How much does a cup of coffee cost?")
    assert _wait_for(lambda: ("answer", "A cup of coffee costs 2.50 euros.") in hooks.calls)
    assert searched, "the price question reached the model without a lookup"
    assert "search results" in asked[0], "the answer was not grounded in the search results"


def test_a_small_brain_that_offers_to_search_answers_with_a_lookup_of_its_own(monkeypatch) -> None:
    """No question back to the user: Voxa searches and answers (vb07, #116)."""
    from voxa import websearch

    def fake_search(query: str):
        return [
            websearch.SearchResult(
                "Demographics of Portugal", "https://example.com/pop", "Portugal has about 10.4 million people."
            )
        ]

    monkeypatch.setattr(websearch, "search", fake_search)

    class OfferingBrain(WebCapableSmallBrain):
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None) -> str:
            content = messages[-1]["content"] if messages else prompt
            self.prompts.append(content)
            if len(self.prompts) == 1:
                text = "I can search for it if you tell me where to look."
            else:
                text = "Portugal has about 10.4 million people."
            on_chunk(text)
            return text

    brain = OfferingBrain()
    hooks = FakeHooks()
    hooks.web_enabled_flag = True
    controller = make_controller(hooks, brain)
    ask(controller, hooks, "I want the number of people that live in Portugal.")
    assert _wait_for(lambda: ("answer", "Portugal has about 10.4 million people.") in hooks.calls), hooks.calls
    assert len(brain.prompts) == 2, "Voxa did not run the lookup the small brain only offered"
    assert "search results" in brain.prompts[1], "the lookup reached the model without its results"
    final = [call[1] for call in hooks.calls if call[0] == "answer"]
    assert all("where to look" not in text for text in final), hooks.calls


def test_sixty_seconds_of_thinking_hands_the_turn_to_the_small_brain_at_the_cap() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ThinkingOnlyHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        settings = Settings()
        settings.big_brain_url = f"http://{host}:{port}/v1"
        settings.big_brain_max_think_s = 3.0  # the shipped default is 45 s
        hooks = FakeHooks()
        small, big = FakeSmallBrain(), BigBrain(settings)
        controller = make_controller(hooks, small, big)
        started = time.monotonic()
        ask(controller, hooks, HARD)
        assert _wait_for(lambda: ("answer", "the small brain answers.") in hooks.calls, timeout=8.0)
        elapsed = time.monotonic() - started
        assert elapsed < 6.0, f"the think cap handed the turn back at {elapsed:.2f}s, not at ~3s"
        assert small.asked == 1, "the small brain did not take the turn the thinking cap freed"
    finally:
        server.shutdown()
        server.server_close()
