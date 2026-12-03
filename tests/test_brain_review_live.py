"""The wiring of the background review (crhy/voxa#116 §6, task vb04).

Everything the two-brains tests fake stands in here: no GTK, no model, no GPU,
no network. What is under test is the wiring itself: the big brain checking each
spoken little-brain answer in the background, the "Correction: …" line reaching
the ear only when Voxa is idle (never over the user, never mid-reply), the
disagreement case landing in the JSONL training data of spaced-0.8b, and - the
point of the whole design - the review NEVER delaying the reply it reviews.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from test_two_brains_path import FakeHooks, FakeSmallBrain, _wait_for, ask  # noqa: E402

from voxa import websearch
from voxa.agent import bigbrain as bigbrain_module
from voxa.agent.bigbrain import BigBrain, make_review_fn
from voxa.agent.brainreview import (
    ReviewCase,
    ReviewCaseLog,
    Reviewer,
    default_review_case_path,
    review_json_verdict,
    review_prompt,
)
from voxa.conversation import ConversationHistory
from voxa.openai_compat import OpenAICompatibleError
from voxa.query_controller import QueryController

EASY = "what time is it"
SMALL_ANSWER = "the small brain answers."
AGREED = '{"agree": true, "better": ""}'
DISAGREED = '{"agree": false, "better": "the station closed in 1974"}'


class LiveHooks(FakeHooks):
    """FakeHooks plus the one hook vb04 adds: is a reply running right now?"""

    def __init__(self, generation: int = 1) -> None:
        super().__init__(generation)
        self.reply_running_flag = False

    def reply_running(self):
        return self.reply_running_flag


class SmallWithWeb(FakeSmallBrain):
    """A real-contract small brain: the controller web-searches around it."""

    def capabilities(self) -> dict:
        return {}


def make_big_brain(monkeypatch, verdicts, seen_prompts, review_times, down: bool = False) -> BigBrain:
    """The real BigBrain reviewer over a fake OpenAI-compatible connector: the
    /models probe answers (or fails), and every review call yields one verdict JSON."""

    class FakeConnector:
        def __init__(self) -> None:
            self.models_calls = 0

        def list_models(self, timeout: float = 5.0) -> list[str]:
            self.models_calls += 1
            if down:
                raise OpenAICompatibleError("the big brain is not answering")
            return ["bigmodel"]

        def stream_chat(self, messages, *, model, first_token_timeout, max_tokens, thinking=None, max_think_timeout=None, on_reasoning=None, reasoning_effort=None):
            seen_prompts.append(str(messages[-1]["content"]))
            review_times.append(time.monotonic())
            verdict = verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]
            yield verdict

    monkeypatch.setattr(bigbrain_module, "OpenAICompatibleClient", lambda url, model, key: FakeConnector())
    settings = SimpleNamespace(
        big_brain_enabled=True,
        big_brain_url="http://127.0.0.1:9/v1",
        big_brain_model="",
        big_brain_first_token_s=2.5,
        big_brain_thinking=True,
        big_brain_max_think_s=45.0,
    )
    return BigBrain(settings)


def make_live(hooks, small, big, tmp_path=None, review_fn=None):
    """The controller exactly as vb04 wires it: the big brain, a Reviewer over
    its review_fn, and the disagreement case log inside tmp."""
    case_logger = ReviewCaseLog(tmp_path / "review_cases.jsonl") if tmp_path is not None else None
    reviewer = Reviewer(
        review_fn if review_fn is not None else make_review_fn(big),
        sample_rate=1.0,
        case_logger=case_logger,
    )
    controller = QueryController(
        backend=lambda: small, ui=hooks, history=ConversationHistory("system", 8), big_brain=big, reviewer=reviewer
    )
    return controller, reviewer


def corrections(hooks) -> list[str]:
    return [call[1] for call in hooks.calls if call[0] == "speak" and str(call[1]).startswith("Correction: ")]


def test_agree_means_nothing_more_is_said(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    seen: list[str] = []
    big = make_big_brain(monkeypatch, [AGREED], seen, [])
    controller, reviewer = make_live(hooks, FakeSmallBrain(), big, tmp_path)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: ("answer", SMALL_ANSWER) in hooks.calls)
    assert _wait_for(lambda: len(seen) == 1), "the review never reached the big brain"
    cases = reviewer.join(timeout=5)
    assert len(cases) == 1 and cases[0].verdict == "agree"
    assert corrections(hooks) == [], "an agreed answer must not be corrected out loud"
    assert not (tmp_path / "review_cases.jsonl").exists()


def test_the_review_never_delays_the_reply_it_reviews(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    reply_done_at: list[float] = []

    def task_end(*args):
        if "done" in args:
            reply_done_at.append(time.monotonic())
        return hooks_task_end(*args)

    hooks_task_end = hooks.task_end
    hooks.task_end = task_end

    review_times: list[float] = []
    big = make_big_brain(monkeypatch, [AGREED], [], review_times)
    controller, reviewer = make_live(hooks, FakeSmallBrain(), big)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: bool(reply_done_at)), "the reply never finished"
    assert _wait_for(lambda: bool(review_times)), "the review never started"
    assert min(review_times) > max(reply_done_at), "the review started before the reply was already done"
    reviewer.join(timeout=5)


def test_disagreement_speaks_the_correction_and_writes_the_case(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    big = make_big_brain(monkeypatch, [DISAGREED], [], [])
    controller, reviewer = make_live(hooks, FakeSmallBrain(), big, tmp_path)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: corrections(hooks) != [])
    assert corrections(hooks) == ["Correction: the station closed in 1974."]
    answer_at = max(index for index, call in enumerate(hooks.calls) if call[0] == "answer")
    correction_at = min(
        index
        for index, call in enumerate(hooks.calls)
        if call[0] == "speak" and str(call[1]).startswith("Correction: ")
    )
    assert correction_at > answer_at, "the correction is queued after the reply ends, never spoken over it"
    lines = (tmp_path / "review_cases.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    case = json.loads(lines[0])
    assert set(case) == {"question", "small", "better", "time"}
    assert case["question"] == EASY
    assert case["small"] == SMALL_ANSWER
    assert case["better"] == "the station closed in 1974"
    reviewer.join(timeout=5)


def test_a_disagreement_while_a_reply_runs_waits_until_she_is_idle(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    hooks.reply_running_flag = True
    seen: list[str] = []
    big = make_big_brain(monkeypatch, [DISAGREED, AGREED], seen, [])
    controller, reviewer = make_live(hooks, FakeSmallBrain(), big, tmp_path)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: (tmp_path / "review_cases.jsonl").exists()), "the review never landed"
    assert corrections(hooks) == [], "she was mid-reply: the correction waits, it does not talk over her"
    # idle again, one more heard question: the correction rides out at its end
    hooks.reply_running_flag = False
    hooks.generation = 2
    ask(controller, hooks, "and the weather?", generation=2)
    assert _wait_for(lambda: corrections(hooks) != [])
    assert corrections(hooks) == ["Correction: the station closed in 1974."]
    # every review of this test reached the connector before the test ends
    assert _wait_for(lambda: len(seen) == 2), "the second review never ran"
    reviewer.join(timeout=5)


def test_no_review_without_big_brain_answering(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    seen: list[str] = []
    big = make_big_brain(monkeypatch, [AGREED], seen, [], down=True)
    calls: list[str] = []

    def spy(q, a, c):
        calls.append("ran")
        return "agree"

    controller, reviewer = make_live(hooks, FakeSmallBrain(), big, tmp_path, review_fn=spy)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: ("answer", SMALL_ANSWER) in hooks.calls)
    reviewer.join(timeout=2)
    assert calls == [], "a big brain that is not answering must not be asked to review"
    assert seen == []


def test_no_review_when_the_big_brain_is_switched_off(tmp_path, monkeypatch) -> None:
    hooks = LiveHooks()
    seen: list[str] = []
    big = make_big_brain(monkeypatch, [AGREED], seen, [])
    big.settings.big_brain_enabled = False
    calls: list[str] = []

    def spy(q, a, c):
        calls.append("ran")
        return "agree"

    controller, reviewer = make_live(hooks, FakeSmallBrain(), big, tmp_path, review_fn=spy)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: ("answer", SMALL_ANSWER) in hooks.calls)
    reviewer.join(timeout=2)
    assert calls == [], "the user switched the big brain off: nobody reviews in the background"


def test_the_review_prompt_carries_the_fixed_text_and_any_snippets(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        websearch, "search_query_for", lambda prompt, mode="auto", previous_query=None: "station closing year"
    )
    monkeypatch.setattr(
        websearch,
        "search",
        lambda query: [
            websearch.SearchResult(title="Rail archive", url="https://ra.example", snippet="Closed in 1974.")
        ],
    )
    hooks = LiveHooks()
    hooks.web_enabled_flag = True
    seen: list[str] = []
    big = make_big_brain(monkeypatch, [AGREED], seen, [])
    controller, reviewer = make_live(hooks, SmallWithWeb(), big, tmp_path)
    ask(controller, hooks, EASY)
    assert _wait_for(lambda: len(seen) == 1)
    prompt = seen[0]
    assert "Check the tiny model's answer" in prompt
    assert f"Question: {EASY}" in prompt
    assert f"Answer to check: {SMALL_ANSWER}" in prompt
    assert "Closed in 1974." in prompt, "the snippets the answer used belong in the review"
    reviewer.join(timeout=5)


def test_bad_review_json_is_an_agreement_not_a_correction() -> None:
    assert review_json_verdict("agree: looks right to me") == "agree"
    assert review_json_verdict("") == "agree"
    assert review_json_verdict(None) == "agree"
    assert review_json_verdict('```json\n{"agree": false, "better": "1974, not 1979"}\n```') == (
        "disagree: 1974, not 1979"
    )
    assert review_json_verdict('{"agree": false}') == "agree"  # disagreeing with nothing to say = nothing to correct
    assert review_json_verdict('{"yes": true}') == "agree"
    assert review_json_verdict('{"agree": "maybe", "better": "x"}') == "agree"


def test_the_prompt_and_case_path_are_the_ones_the_task_names(tmp_path, monkeypatch) -> None:
    prompt = review_prompt("what year did it close", "1979", context="")
    assert "Question: what year did it close" in prompt
    assert "Answer to check: 1979" in prompt
    assert "snippets" not in prompt.lower()
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert default_review_case_path() == tmp_path / "voxa" / "review_cases.jsonl"
    ReviewCaseLog()(
        ReviewCase(
            kind="model",
            escalated=False,
            verdict="disagree",
            note="the price is 3",
            correction="Correction: the price is 3.",
            question="what is the price",
            answer="4",
        )
    )
    (line,) = (tmp_path / "voxa" / "review_cases.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert record["question"] == "what is the price"
    assert record["small"] == "4"
    assert record["better"] == "the price is 3"
    assert record["time"]
