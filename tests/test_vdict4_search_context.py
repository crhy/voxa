"""A new search question never gets the previous search's answer (task vdict4, crhy/voxa#188).

The field report (actions.jsonl 2026-12-19 11:03-11:04): "how many Jews died in the
Holocaust" was answered correctly. Then "How many Mongolians died during World War II"
and "How many Germans died during World Two" fetched fresh results but were both spoken
as "around six million Jews were killed during World War II" - the previous search's
answer, carried through the conversation - and the answer kept the Wikipedia footnote
markers "[b]" and "[c]". These tests drive the real QueryController with a fake
web-capable brain and a fake search: back-to-back searches each answer from their own
results, a pronoun follow-up still searches with its own results, and footnote markers
never reach the spoken text.
"""

from __future__ import annotations

import re
import threading
import time

import pytest

from voxa import websearch
from voxa.backend import BackendCapabilities
from voxa.conversation import ConversationHistory
from voxa.query_controller import QueryController

HOLOCAUST = websearch.SearchResult(
    "Holocaust",
    "https://en.wikipedia.org/wiki/Holocaust",
    "About six million Jews were killed during World War II [b] [citation needed].",
)
MONGOLIA = websearch.SearchResult(
    "Mongolia in World War II",
    "https://en.wikipedia.org/wiki/Mongolia_in_World_War_II",
    "Mongolia and its allies lost about one million people during World War II.",
)
GERMANY = websearch.SearchResult(
    "Germany in World War II",
    "https://en.wikipedia.org/wiki/Germany_in_World_War_II",
    "Germany and its allies lost about eight million people during World War II.",
)

FOOTNOTE = re.compile(r"\[[a-z]{1,3}\]|\[\d{1,3}\]|\[citation needed\]", re.IGNORECASE)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class FakeHooks:
    """Every hook the controller may reach; the spoken answers are recorded."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.generation = 1
        self.web_enabled_flag = False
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
        return False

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

    def spoken(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "speak"]

    def searches(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "web"]


class FieldBrain:
    """The field's small brain: it answers from the search context of its own turn,
    but when an earlier assistant answer sits in the messages it repeats that one -
    exactly what #188 measured (the previous search's answer came back)."""

    def __init__(self) -> None:
        self.seen_messages: list[list[dict[str, str]]] = []

    def capabilities(self):
        return BackendCapabilities(managed=True, serves_one_at_a_time=False, installs_by_pull=False)

    def is_busy(self) -> bool:
        return False

    def is_model_loaded(self, model: str = ""):
        return True

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None) -> str:
        self.seen_messages.append([dict(message) for message in (messages or [])])
        earlier = [message["content"] for message in (messages or [])[:-1] if message.get("role") == "assistant"]
        last = messages[-1]["content"] if messages else prompt
        if earlier:
            text = earlier[-1]
        else:
            text = self._from_results(last)
        on_chunk(text)
        return text

    @staticmethod
    def _from_results(context: str) -> str:
        """Answer from the search context of this turn: the first numbered result."""
        match = re.search(r"1\.\s*(?P<title>[^\n]+?)\s*—\s*(?P<snippet>[^\n(]*)", context)
        if match is None:
            return "I don't know."
        return f"{match.group('title').strip()}: {match.group('snippet').strip()[:80]}"


def _fake_search_factory(searched: list[str]):
    def fake_search(query: str):
        searched.append(query)
        lowered = query.lower()
        if "mongolia" in lowered:
            return [MONGOLIA]
        if "german" in lowered:
            return [GERMANY]
        if "jew" in lowered or "holocaust" in lowered or "civilians" in lowered:
            return [HOLOCAUST]
        return []

    return fake_search


def _ask(controller, hooks, history, prompt: str, generation: int, spoken_before: int) -> str:
    """One heard turn through the controller, waited out until its answer was spoken."""
    hooks.generation = generation
    controller.pending_user_generation = generation
    history.add_user(prompt)
    controller.ask(
        model="m",
        prompt=prompt,
        messages=history.messages(),
        heard=prompt,
        generation=generation,
        cancel_event=threading.Event(),
    )
    assert _wait_for(lambda: len(hooks.spoken()) > spoken_before), hooks.calls
    return hooks.spoken()[-1]


def _make(history, hooks, brain):
    return QueryController(backend=lambda: brain, ui=hooks, history=history)


def test_back_to_back_searches_each_answer_from_their_own_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """#188: the second and third questions fetched fresh results but were spoken
    with the first search's answer. Each search turn must carry only its own."""
    searched: list[str] = []
    monkeypatch.setattr(websearch, "search", _fake_search_factory(searched))
    hooks = FakeHooks()
    hooks.web_enabled_flag = True
    brain = FieldBrain()
    history = ConversationHistory("system", 8)
    controller = _make(history, hooks, brain)

    first_spoken = _ask(controller, hooks, history, "how many Jews died in the Holocaust", 1, 0)
    assert "six million" in first_spoken.lower(), first_spoken

    second_spoken = _ask(controller, hooks, history, "How many Mongolians died during World War II", 2, 1)
    assert "six million jews" not in second_spoken.lower(), (
        f"the second search was answered with the first search's answer: {second_spoken!r}"
    )
    assert "mongolia" in second_spoken.lower(), f"the second answer is not about its own results: {second_spoken!r}"
    # The model saw only the second result set in its turn's context.
    last_user = brain.seen_messages[-1][-1]["content"]
    assert "Mongolia in World War II" in last_user
    assert "Holocaust" not in last_user
    # And the previous search's answer was not carried into the turn either.
    assert not any(
        message.get("role") == "assistant"
        for message in brain.seen_messages[-1][:-1]
    ), "an earlier answer reached the model on a fresh search turn"

    third_spoken = _ask(controller, hooks, history, "How many Germans died during World War II", 3, 2)
    assert "germany" in third_spoken.lower(), f"the third answer is not about its own results: {third_spoken!r}"
    assert "mongolia" not in third_spoken.lower(), third_spoken


def test_search_answers_never_spread_footnote_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The field answer kept the Wikipedia footnote markers '[b]' and '[c]'."""
    monkeypatch.setattr(websearch, "search", _fake_search_factory([]))
    hooks = FakeHooks()
    hooks.web_enabled_flag = True
    brain = FieldBrain()
    history = ConversationHistory("system", 8)
    controller = _make(history, hooks, brain)

    spoken = _ask(controller, hooks, history, "how many Jews died in the Holocaust", 1, 0)
    assert FOOTNOTE.search(spoken) is None, f"footnote markers reached the spoken answer: {spoken!r}"
    assert "[b]" not in spoken and "[citation needed]" not in spoken


def test_footnote_markers_never_reach_the_prompt_or_the_spoken_fallback() -> None:
    """strip_footnote_markers takes out the markers Wikipedia search text carries,
    and both the prompt and the ungrounded spoken fallback are clean without them."""
    text = "About six million Jews were killed during World War II [b] [12] [citation needed] [note 1]."
    assert websearch.strip_footnote_markers(text) == "About six million Jews were killed during World War II."
    prompt = websearch.format_for_prompt("q", [websearch.SearchResult("T [b]", "https://u", "S [12]")])
    assert "[b]" not in prompt and "[12]" not in prompt
    answer = websearch.grounded_answer(
        "completely different words here",
        [websearch.SearchResult("T", "https://u", "About six million Jews were killed during World War II [citation needed].")],
        "how many jews died",
    )
    assert FOOTNOTE.search(answer) is None, answer


def test_pronoun_followup_still_searches_and_answers_from_its_own_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """"how many of them were civilians" after a search keeps working: the merged
    query searches again and the answer is grounded in those fresh results."""
    searched: list[str] = []
    monkeypatch.setattr(websearch, "search", _fake_search_factory(searched))
    hooks = FakeHooks()
    hooks.web_enabled_flag = True
    brain = FieldBrain()
    history = ConversationHistory("system", 8)
    controller = _make(history, hooks, brain)

    _ask(controller, hooks, history, "how many Jews died in the Holocaust", 1, 0)
    spoken = _ask(controller, hooks, history, "how many of them were civilians", 2, 1)

    followup_queries = [query for query in searched if "civilians" in query]
    assert followup_queries, f"the follow-up did not search: {searched}"
    assert "holocaust" in followup_queries[0].lower() or "jew" in followup_queries[0].lower(), followup_queries
    assert "six million" in spoken.lower(), f"the follow-up lost the topic of its own results: {spoken!r}"