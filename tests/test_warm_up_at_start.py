"""The small brain is loaded and has read her instructions before the first question (#230)."""

from __future__ import annotations

import threading
import time

import pytest

from voxa.conversation import ConversationHistory
from voxa.query_controller import QueryController


class Hooks:
    """Only what a warm-up and one short answer reach; everything else does nothing."""

    def __init__(self, history: ConversationHistory) -> None:
        self.conversation_messages, self.generation, self.busy_notes = history.messages, 1, []

    def schedule(self, callback, *args):
        return callback(*args)

    def current(self, generation, _cancel_event):
        return generation == self.generation

    def new_query(self, _cancel_previous=True):
        self.generation += 1
        return self.generation, threading.Event()

    def status_busy(self, text):
        self.busy_notes.append(text)

    def query_generation(self):
        return self.generation

    def web_enabled(self):
        return False

    read_notes_aloud = conversation_active = waiting_for_prompt = auto_speak_enabled = managed_backend = web_enabled
    tool_ran = web_enabled

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


class Brain:
    def __init__(self, loaded: bool | None = True, loads_by_itself: bool = False) -> None:
        self.loaded, self.loads_by_itself = loaded, loads_by_itself
        self.asked: list[tuple[list[dict[str, str]], int]] = []
        self.free = threading.Event()
        self.free.set()

    def is_model_loaded(self, _model):
        return self.loaded

    def is_busy(self):
        return not self.free.is_set()

    def generate_stream(self, *, messages, num_predict=768, on_chunk, cancel_event, **_kwargs):
        self.asked.append((messages, num_predict))
        assert self.free.wait(5)
        return "Hello."


@pytest.fixture
def history() -> ConversationHistory:
    history = ConversationHistory("You are Voxa.", 24)
    history.add_user("My dog is called Biscuit.")
    history.add_assistant("What a good name.")
    return history


def controller(history, brain) -> QueryController:
    return QueryController(backend=lambda: brain, ui=Hooks(history), history=history)


def until(condition) -> bool:
    end = time.monotonic() + 5
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return bool(condition())


def test_it_reads_the_real_beginning_of_a_question_also_when_the_model_is_loaded(history) -> None:
    brain = Brain(loaded=True, loads_by_itself=True)
    controller(history, brain).warm_up_once("tiny")
    assert until(lambda: brain.asked)
    messages, words = brain.asked[0]
    assert messages[:-1] == history.messages()  # what the next question begins with, word for word
    assert messages[-1]["role"] == "user" and words == 1


def test_a_restarted_server_is_warmed_again_and_another_one_only_once_per_model(history) -> None:
    for by_itself, times in ((True, 3), (False, 1)):
        brain = Brain(loads_by_itself=by_itself)
        query = controller(history, brain)
        for _ in range(3):  # every live model list calls it
            query.warm_up_once("tiny")
            assert until(lambda q=query: q._warming is None)
        assert len(brain.asked) == times
    query.warm_up_once("")
    query.warm_up_once("other")
    assert until(lambda: len(brain.asked) == 2)


@pytest.mark.parametrize("brain", [Brain(loaded=None), Brain(loaded=False, loads_by_itself=True)], ids=["down", "still loading"])
def test_a_server_that_is_not_ready_is_left_alone(history, brain) -> None:
    query = controller(history, brain)
    query.warm_up_once("tiny")
    assert until(lambda: query._warming is None)
    assert brain.asked == []


def test_nothing_is_warmed_while_she_works_on_a_question(history) -> None:
    brain = Brain()
    query = controller(history, brain)
    query.pending_user_generation = 1
    query.warm_up("tiny")
    assert query._warming is None and brain.asked == []


def test_a_question_waits_for_the_warm_up_and_is_not_told_that_the_server_is_busy(history) -> None:
    brain = Brain(loads_by_itself=True)
    query = controller(history, brain)
    brain.free.clear()
    query.warm_up("tiny")
    assert until(lambda: brain.asked)
    history.add_user("What is my dog called?")
    query.pending_user_generation = 1
    query.ask(model="tiny", prompt="What is my dog called?", messages=history.messages(), heard="What is my dog called?",
              generation=1, cancel_event=threading.Event())
    time.sleep(0.15)
    assert len(brain.asked) == 1  # not a second time, next to the warm-up
    brain.free.set()
    assert until(lambda: len(brain.asked) == 2)
    assert brain.asked[1][0] == history.messages()[: len(brain.asked[1][0])]
    assert not any("busy with another request" in note for note in query._ui.busy_notes)


def test_old_turns_go_in_blocks_so_the_beginning_stays_the_same(history) -> None:
    """The brain keeps what it read only while a request begins with the same words."""
    beginnings = []
    for number in range(40):
        history.add_user(f"question {number}")
        beginnings.append(history.messages()[1]["content"])
        history.add_assistant(f"answer {number}")
        assert len(history.messages()) <= 25
    changes = sum(before != after for before, after in zip(beginnings, beginnings[1:], strict=False))
    assert changes <= 10  # it was 29: one for every question
    assert history.messages()[1]["role"] == "user"
