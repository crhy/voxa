"""The AI query pipeline, outside the window (crhy/voxa#138 part 1).

The rule: UI -> controller -> services. MainWindow keeps the GTK glue - the
status line, the model picker, the toasts, the buttons, the response buffer -
and drives every model request through this controller. The controller owns
the request itself: it runs the bounded worker thread, waits for and restarts
a managed backend that was stopped under us, batches the streamed answer,
writes the action record every heard request must leave behind, and reports
finished/error/cancelled through callbacks tagged with the generation the
request started under. It never imports Gtk, gi or voxa.window.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import factsdb, websearch
from .agent import intents, planner, research
from .agent.bigbrain import BigBrainUnavailable
from .agent.brainreview import ReviewCase, Reviewer
from .agent.brains import choose_brain, needs_lookup, spoken_override
from .agent.claims import claims_action, first_sentences
from .agent.result import ToolResult
from .agent.tools.browser import remember_domain
from .agent.tools.web import get_session
from .agent.turnlog import BIG_BRAIN, LITTLE_BRAIN, TurnLog, TurnRecord
from .backend import DOWN, OUT_OF_MEMORY, SERVER_ERROR, BackendError, BrainRestartError
from .conversation import ConversationHistory
from .ollama import OllamaError, strip_reasoning
from .spellings import quote as spelling_quote
from .ui.state import AssistantState

# A heard question is worth waiting briefly for a stopped managed backend
# (ollama serve / llama-server) to come back before the request fails.
AI_SERVER_WAIT_SECONDS = 30.0
AI_SERVER_WAIT_DELAY = 0.1  # she answers this much later than she could, at most
# Task vdict10 (crhy/voxa#188): the ceiling on a request that has said NOTHING. The
# field run's brain sat on "Thinking" for the whole three-minute read timeout before
# anything was heard, and nothing told the user a stuck model from a slow one. A turn
# with no first word this long is not coming: the request is cancelled and the wait
# reported - from a thread that is not the one that is stuck.
THINKING_CAP_SECONDS = 45.0
THINKING_WATCH_DELAY = 0.25
THINKING_TIMEOUT_REPLY = "I couldn't get an answer in time. I'm listening again."
# Hands-free users cannot see the toast, so a failed request must also say why out loud.
AI_APOLOGY = "Sorry, I could not get an answer from the model."
FALSE_CLAIM_REPLY = (
    "I couldn't do that. Try saying it as a direct command, like “close Brutal Chess”."
)
# Batch streamed chunks so the main loop schedules at most one idle callback
# per batch instead of one per token chunk.
CHUNK_BATCH_SIZE = 8
# Not for the start of a reply: her first words wait for this text, and on a slow computer
# a batch of 8 held them back by up to a second (#69).
UNBATCHED_CHUNKS = 40
# How long one heard question may still reuse the last web search.
SEARCH_REUSE_SECONDS = 180.0
# "Open the website" after a web search: the site of the last searched URL, remembered this long.
WEBSITE_MEMORY_SECONDS = 600.0

# #116 §3 + vx11: when the router picks the big brain, the SMALL brain answers
# first and the big brain continues or corrects that answer out loud - there is
# no bridge line and no silence before her first word. A short answer is on its
# way to the ear within the small brain's own budget; the deep answer follows
# it streamed, exactly like any answer written while she talks.
BIG_CONTINUATION = (
    "Continue or correct that answer for the ear: say only what you add or fix, "
    "never repeat it, and never ask a question back. Add the depth the short "
    "answer lacked, in one or two spoken sentences."
)

# crhy/voxa#116 §5: a research turn hands the big brain every side of the question
# (research.gather) and asks for the full range of views, not one or two sentences.
RESEARCH_CONTINUATION = (
    "Now give the full picture for the ear, following the rules above. You already "
    "gave a short answer: never repeat it, never ask a question back."
)


def site_of_url(url: str) -> str:
    """Scheme and host only: https://spacedlinux.com/posts/x -> https://spacedlinux.com."""
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url
    return f"{scheme}{sep}{rest.split('/', 1)[0]}"


def website_fresh(stored_at: float, now: float) -> bool:
    """True while a website URL stored at stored_at is still remembered at now."""
    return now - stored_at <= WEBSITE_MEMORY_SECONDS


def short_model_name(model: str) -> str:
    """The part after the last '/', truncated to 28 characters with an ellipsis."""
    name = model.rsplit("/", 1)[-1]
    if len(name) > 28:
        return name[:27] + "…"
    return name


@dataclass(frozen=True)
class QueryHooks:
    """What MainWindow hands the controller: the glue the controller must not do itself.

    The completion notes (status/toast/button/buffer/picker) run on the UI thread;
    the worker reaches them through ``schedule`` exactly like ``idle`` did.
    """

    # marshalling and the query-generation registry (which OFFLINE and the other
    # request paths share, so MainWindow owns it)
    schedule: Callable[..., None]
    current: Callable[[int, threading.Event], bool]
    query_generation: Callable[[], int]
    current_cancel: Callable[[], threading.Event]
    new_query: Callable[[bool], tuple[int, threading.Event]]
    # status line, toasts, the assistant state model
    status: Callable[[str], None]
    status_busy: Callable[[str], None]
    toast: Callable[[str], None]
    assistant_state: Callable[[AssistantState, str], None]
    idle_status: Callable[[], str]
    # the legacy UI's query controls and the response buffer
    set_busy: Callable[[bool], None]
    show_reply: Callable[[str], None]
    show_answer: Callable[[str], None]
    append_batch: Callable[[str, int, threading.Event], None]
    # the task card and the assistant controller
    task_end: Callable[[str, str], None]
    assistant_active: Callable[[], bool]
    reply_finished: Callable[[bool], None]
    fail_assistant: Callable[[str], None]
    # speech-facing callbacks: how an answer or an apology reaches the ear
    conversation_active: Callable[[], bool]
    waiting_for_prompt: Callable[[], bool]
    speak: Callable[[str], None]
    early_speech_finish: Callable[[str, int], bool]
    reset_early_speech: Callable[[], None]
    auto_speak_enabled: Callable[[], bool]
    auto_speak: Callable[[], None]
    # the action log the request must leave a record in
    log_action: Callable[..., None]
    cmd_timings: Callable[[float | None], dict[str, int]]
    tool_ran: Callable[[], bool]
    # web search augmentation and the model-loading note's one-second ticker
    web_enabled: Callable[[], bool]
    web_mode: Callable[[], str]
    web_search_started: Callable[[str, int, threading.Event], None]
    web_unavailable: Callable[[int, threading.Event], None]
    ticker_start: Callable[[Callable[[], bool]], int]
    ticker_stop: Callable[[int], None]
    # a managed backend stopped under us: restart it, then refill the picker
    managed_backend: Callable[[], bool]
    restart_backend: Callable[[], None]
    models_refreshed: Callable[[], None]
    backend_label: Callable[[], str]
    # the page-aware browser task: the chat model, the tool registry, the step caption
    chat_model: Callable[[], str]
    tools: Callable[[], object]
    browser_step: Callable[[str, int, threading.Event], None]
    # opening the site of the last searched web result
    open_url: Callable[[str, str], None]
    # vb04 §2: is the user talking or a reply mid-flight? A background review's
    # correction waits for her to be idle, so it is never said over anyone.
    reply_running: Callable[[], bool] = lambda: False
    # vx21: "Read my notes aloud when they match" (Preferences, on by default).
    # A fake without the hook never reads notes: exactly the old query.
    read_notes_aloud: Callable[[], bool] = lambda: False
    # vxr2 (crhy/voxa#9): a brain that ran out of memory is moved off the full
    # card and asked again, so a full card is reported and fixed instead of only
    # blamed. Returns the plain sentence to say and show, or "" when there is
    # nothing to move; a fake without the hook never moves anything.
    recover_memory_error: Callable[[], str] = lambda: ""
    # True when the managed server cannot come: not installed, or it ended right after its start.
    backend_gave_up: Callable[[], bool] = lambda: False
    # What every request begins with: her instructions and the conversation so far (#230).
    conversation_messages: Callable[[], list[dict[str, str]]] = lambda: []


class _WarmUp:
    """One warm-up of the brain. ``shown`` is the request the "Loading…" note belongs to, once there is one."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.cancel, self.done = threading.Event(), threading.Event()
        self.shown: tuple[int, threading.Event] | None = None
        self.error = ""


class QueryController:
    """Runs one AI query start to finish: wait/restart, stream, record, report."""

    def __init__(
        self,
        backend: Callable[[], object],
        ui: QueryHooks,
        clock: Callable[[], float] = time.monotonic,
        history: ConversationHistory | None = None,
        big_brain: object | None = None,
        turn_log: TurnLog | None = None,
        reviewer: Reviewer | None = None,
    ) -> None:
        self._backend = backend
        self._ui = ui
        self._clock = clock
        self._history = history
        # The two brains of crhy/voxa#116: the vb02 BigBrain client (None = this
        # checkout has no big brain configured, exactly one brain answers) and the
        # opt-in local turn log the reply path records every free-form turn into.
        self._big_brain = big_brain
        self._turn_log = turn_log
        # vb04 §2: the big brain reviewing the small brain's answers in the
        # background. A real disagreement is queued and spoken when she is idle;
        # _pending_correction holds that queue (one latest correction per turn).
        self._reviewer = reviewer
        if reviewer is not None:
            reviewer.add_case_handler(self._on_review_case)
        self._pending_correction = ""
        # The brain that answered the LAST free-form turn; the follow-up rules of
        # brains.py keep a short "what about ..." on the brain that just answered.
        self.last_brain: str | None = None
        # The conversation turn whose user message has not been answered yet, so
        # a stale finish/error callback cannot untangle a newer turn.
        self.pending_user_generation: int | None = None
        # Web search bookkeeping: what the last request searched for, what it
        # found, and the site it should not have to search for again.
        self.last_search_query: str | None = None
        self.last_search_at = 0.0
        self.search_record: dict | None = None
        self.search_source = ""
        self.search_results: list = []
        self.last_site_url: tuple[float, str] | None = None
        # heard/route/monotonic-start of the model request whose pre-call action
        # record was written, so its final record can carry ok/speech/ms.
        self._action_pending: tuple[str, str, float, int] | None = None
        self._warming: _WarmUp | None = None
        self._warmed: set[str] = set()
        # The "Loading tiny… 3s" note while a cold model warms up.
        self._loading_model_since: float | None = None
        self._loading_model_name: str = ""
        self._loading_source: int = 0
        self._loading_generation: int = -1
        self._loading_cancel: threading.Event | None = None

    # ---- the heard question itself -------------------------------------------------

    def ask(self, *, model: str, prompt: str, messages: list[dict[str, str]],
            heard: str, generation: int, cancel_event: threading.Event,
            system_suffix: str = "") -> None:
        """One heard question: keep one bounded thread for it and report at the end.

        Typed questions and spoken conversation use the same model, so
        follow-ups must see the same earlier turns regardless of how the user
        entered them.

        ``system_suffix`` is appended to the leading system message after the
        fact-base context is injected (the reply-language instruction); the
        injection and the read-aloud lookup both happen in the worker, off the
        UI thread, sharing one scan (vrel22).
        """
        self.search_record = None
        self.search_source = ""
        self.search_results = []

        pending_chunks: list[str] = []
        received = 0
        # When the first text of this turn reached the UI (the first chunk) or the
        # bridge line was spoken: the turn log's time-to-first-spoken-word (#116 §6).
        first_batch_at: list[float] = []
        turn_started = self._clock()
        # Task vdict10 (issue #188): the worker below is the thread that can be stuck,
        # so the ceiling on its silence is watched from a second thread that is not.
        worker_done = threading.Event()

        def flush_chunks() -> None:
            if pending_chunks:
                batch = "".join(pending_chunks)
                pending_chunks.clear()
                self._ui.schedule(self._ui.append_batch, batch, generation, cancel_event)

        def on_chunk(chunk: str) -> None:
            nonlocal received
            if not first_batch_at:
                first_batch_at.append(self._clock())
            pending_chunks.append(chunk)
            received += 1
            if received <= UNBATCHED_CHUNKS or len(pending_chunks) >= CHUNK_BATCH_SIZE:
                flush_chunks()

        def worker() -> None:
            try:
                nonlocal messages, prompt
                # vrel22 (issue #148): the fact base used to be scanned twice per heard turn -
                # once to inject the system message and once to read his notes aloud - and both
                # scans ran on the UI thread. The lookup happens once here, off the UI thread;
                # the memo in factsdb.context makes the injection and the read-aloud share it.
                messages = factsdb.inject(messages, prompt)
                if system_suffix and messages:
                    messages[0] = {**messages[0], "content": messages[0]["content"] + system_suffix}
                # vx21: when his own notes answer the question, she first reads them out as his, before
                # the model gets started on it. If the setting is off, this is exactly the query it was.
                notes_prefix = ""
                if getattr(self._ui, "read_notes_aloud", lambda: False)():
                    notes_prefix = factsdb.notes_prefix(prompt)
                if notes_prefix and self._ui.conversation_active():
                    first_batch_at.append(self._clock())  # his notes are the first words spoken in this turn
                    self._ui.schedule(self._ui.speak, notes_prefix)
                client = self._backend()
                # Web search only augments the question of a real AI backend:
                # the contract marks the real ones with capabilities(); a
                # client that predates the contract gets the question as
                # asked, exactly like the old isinstance guard did (#138).
                context = ""
                if self._ui.web_enabled() and hasattr(client, "capabilities"):
                    context = self.web_context(prompt, generation, cancel_event, needs_lookup(heard))
                    if context:
                        prompt, messages = self._with_search_context(messages, prompt, context)
                rec = self.search_record
                if rec is not None:
                    route = rec["route"]
                    self._ui.log_action(heard, route, args=rec["args"], detail=rec["detail"], timings=self._ui.cmd_timings(None))
                else:
                    route = "model"
                    self._ui.log_action(heard, route, timings=self._ui.cmd_timings(None))
                if self._ui.current(generation, cancel_event):
                    # vf04: the record carries its query generation. A slow worker
                    # from an old query used to overwrite (or get read as) the
                    # pending record of the query that replaced it.
                    self._action_pending = (heard, route, self._clock(), generation)
                # crhy/voxa#116 §2: which of the two resident brains takes this turn.
                # vx11: even a "big" turn starts exactly like the path below - the
                # probes, the busy note and the "Loading …" note only ever concern
                # the small brain, and the small brain ALWAYS answers first; the big
                # brain CONTINUES or corrects that answer in the same stream, so the
                # ear never waits on a bridge line or on a thinking big brain.
                # #116 §5: a research turn ("both sides", "the debate", "conspiracy
                # theories about ...") always gets the big brain, unless the user
                # asked for a quick answer.
                research_turn = research.is_research(heard) and spoken_override(heard) != "small"
                wants_big = self._big_brain is not None and (
                    research_turn
                    or choose_brain(
                        heard,
                        tool_hit=False,
                        last_brain=self.last_brain,
                        search_results=bool(context),
                    )
                    == "big"
                )
                # The sources are gathered while the small brain answers, so the big
                # brain's part waits on the slower of the two, never on both.
                research_box: dict[str, str] = {}
                research_thread: threading.Thread | None = None
                if wants_big and research_turn and self._ui.web_enabled():
                    topic = research.topic_of(heard)

                    def _gather_research() -> None:
                        camps = self._research_perspectives(topic, cancel_event)
                        findings = research.gather(topic, cancel=cancel_event, perspectives=camps)
                        research_box["context"] = research.format_context(topic, findings)

                    research_thread = threading.Thread(target=_gather_research, name="voxa-research", daemon=True)
                    research_thread.start()
                warming = self._warming if self._warming is not None and self._warming.model == model else None
                # Behavior differs: only llama.cpp/Strata servers serve one request
                # at a time, so a heard question can queue behind a coding agent;
                # Ollama answers both at once and must not pay for that probe.
                if warming is None and hasattr(client, "is_busy") and client.is_busy():
                    self._ui.schedule(self._on_server_busy, generation, cancel_event)
                loaded = client.is_model_loaded(model) if hasattr(client, "is_model_loaded") else None
                if loaded is False:
                    # A reachable backend that has not got the model in memory: say so
                    # ("Loading tiny… 3s") while the first request warms it up.
                    self._ui.schedule(self._on_model_loading, model, generation, cancel_event)
                # Behavior differs: only the backends Voxa manages itself can have
                # been stopped under us; a heard question is worth restarting those
                # and waiting briefly for them instead of silently answering with
                # nothing. (Strata is the user's server: Voxa never starts it.)
                if loaded is None and hasattr(client, "is_model_loaded") and self._ui.managed_backend():
                    # The managed backend was stopped (or never started) under us: a
                    # heard question is worth restarting it and waiting briefly for
                    # it instead of silently answering with nothing.
                    self._ui.schedule(self._on_ai_server_starting, generation, cancel_event)
                    loaded = self._restarted(client, model, generation, cancel_event)
                    if loaded is not None:
                        # The restarted backend is reachable again: fill the picker with
                        # the real model list so it stops saying "not running".
                        self._ui.schedule(self._ui.models_refreshed)
                    if loaded is False:
                        self._ui.schedule(self._on_model_loading, model, generation, cancel_event)
                # What the warm-up reads is the beginning of this question too: wait for it, or it is read twice.
                while warming is not None and not warming.done.wait(0.02) and not cancel_event.is_set():
                    pass
                answer = self._generate_stream(
                    client,
                    model=model,
                    prompt=prompt,
                    cancel_event=cancel_event,
                    on_chunk=on_chunk,
                    messages=messages,
                    generation=generation,
                )
                if (
                    not cancel_event.is_set()
                    and not context
                    and self._ui.web_enabled()
                    and websearch.offer_to_search(answer)
                ):
                    # vb07 (#116): the small brain offered to search instead of
                    # answering. Search it ourselves and answer from what we
                    # find: no question back to the user.
                    context = self.web_context(prompt, generation, cancel_event, True)
                    if context:
                        prompt, messages = self._with_search_context(messages, prompt, context)
                        answer = self._generate_stream(
                            client,
                            model=model,
                            prompt=prompt,
                            cancel_event=cancel_event,
                            on_chunk=on_chunk,
                            messages=messages,
                            generation=generation,
                        )
                continuation = ""
                if wants_big:
                    # vx11: she has already answered and is on her way to the ear;
                    # now the deep brain continues or corrects that answer, streamed
                    # through the same batcher, or says nothing at all.
                    if research_thread is not None:
                        research_thread.join(research.GATHER_SECONDS + 1.0)
                    continuation = self._big_continuation(
                        prompt, messages, answer, generation, cancel_event, on_chunk,
                        research_context=research_box.get("context", ""),
                    )
                    if continuation:
                        answer = f"{answer} {continuation}".strip()
                flush_chunks()
                self._ui.schedule(self._on_query_finished, answer, generation, cancel_event, heard, notes_prefix)
                if not cancel_event.is_set():
                    self.last_brain = BIG_BRAIN if continuation else LITTLE_BRAIN
                    self._record_turn(
                        self.last_brain, escalated=wants_big, first_batch_at=first_batch_at, turn_started=turn_started
                    )
                    if not continuation:
                        # vb04 §2: the reply is finished and on its way to the ear, so
                        # the big brain may start checking it now - on its own worker,
                        # never delaying anything this thread still does. (When the big
                        # brain continued live, its correction has already been heard.)
                        self._review_small_answer(heard, answer, escalated=wants_big, context=context)
            except BackendError as exc:
                # vf02/vf04: every client now says the same normalized thing for a
                # dead backend, a missing model, an out-of-memory or a too-long
                # question (#138); the kind's sentence is what gets heard aloud.
                flush_chunks()
                self._ui.schedule(self._on_query_error, str(exc), generation, cancel_event, exc.message)
            except Exception as exc:  # noqa: BLE001 - a dead query thread must never be silent
                flush_chunks()
                logging.exception("the AI query thread crashed")
                self._ui.schedule(self._on_query_error, f"{type(exc).__name__}: {exc}", generation, cancel_event)
            finally:
                worker_done.set()

        threading.Thread(target=worker, name=f"ollama-query-{generation}", daemon=True).start()
        threading.Thread(
            target=self._watch_thinking,
            name=f"thinking-cap-{generation}",
            args=(generation, cancel_event, first_batch_at, worker_done, turn_started),
            daemon=True,
        ).start()

    def _watch_thinking(self, generation: int, cancel_event: threading.Event, first_batch_at: list[float],
                        worker_done: threading.Event, started: float) -> None:
        """Give up on a request that has produced no first word within the ceiling.

        Task vdict10 (issue #188). The worker is the thread that is stuck - a model
        that has not started answering holds it inside one blocking read, where the
        per-line cancel check never runs - so the ceiling has to be watched from
        outside it. When it fires, the request is cancelled and the wait reported
        from here; the generation is retired by that report, so the worker's late
        completion - whenever that socket finally answers - is dropped rather than
        reported over it.
        """
        deadline = started + THINKING_CAP_SECONDS
        while not first_batch_at and not worker_done.is_set() and not cancel_event.is_set():
            if not self._ui.current(generation, cancel_event):
                return  # a newer request, or a spoken "stop": that turn is owned elsewhere now
            if self._clock() >= deadline:
                break
            cancel_event.wait(THINKING_WATCH_DELAY)
        if first_batch_at or worker_done.is_set() or cancel_event.is_set():
            return  # it answered, or the user ended it: neither of those is the ceiling
        cancel_event.set()
        self._ui.schedule(self._on_query_timeout, generation, cancel_event)

    def _with_search_context(
        self, messages: list[dict[str, str]] | None, prompt: str, context: str
    ) -> tuple[str, list[dict[str, str]] | None]:
        """The request of a turn whose search found results.

        vdict4 (#188): the answer is grounded in these results only. The earlier
        answers in the conversation - the previous search's answer above all -
        must not reach the model as a pattern to repeat, so they stay out of what
        is sent; the user's own earlier questions remain for continuity.
        """
        if not messages:
            return f"{context}\n\nQuestion: {prompt}", messages
        earlier = [message for message in messages[:-1] if message.get("role") != "assistant"]
        last = {**messages[-1], "content": f"{context}\n\n{messages[-1]['content']}"}
        return prompt, [*earlier, last]

    def web_context(self, prompt: str, generation: int, cancel_event: threading.Event, force: bool = False) -> str:
        self.search_record = None
        self.search_source = ""
        self.search_results = []
        previous = self.last_search_query
        if previous is not None and time.time() - self.last_search_at > SEARCH_REUSE_SECONDS:
            previous = None
        query = websearch.search_query_for(prompt, self._ui.web_mode(), previous)
        if not query and force:
            # vb07 (#116): an office holder, a price, the weather: the answer goes stale,
            # so look it up even though auto mode would not have searched for the question.
            query = websearch.forced_query(prompt)
        if query:
            query = spelling_quote(query)
        if not query:
            return ""
        self.last_search_query = query
        self.last_search_at = time.time()
        self._ui.schedule(self._ui.web_search_started, query, generation, cancel_event)
        try:
            results = websearch.search(query)
        except Exception:  # noqa: BLE001 - offline or blocked: answer without the web
            self._ui.schedule(self._ui.web_unavailable, generation, cancel_event)
            self.search_record = websearch.search_record_fields(query, [], True)
            return ""
        self.search_record = websearch.search_record_fields(query, results, False)
        if results:
            self.last_site_url = (time.time(), results[0].url)
            # vx20: what she searched becomes the recent history a later spoken
            # site address matches against ("open rhye music com" -> rhymusic.com).
            for result in results[:5]:
                remember_domain(result.url)
            self.search_source = websearch.source_line(results)
            self.search_results = results
            return websearch.format_for_prompt(query, results)
        return ""

    # ---- the big brain of crhy/voxa#116: depth that follows her first words ----

    def _big_continuation(
        self,
        prompt: str,
        messages: list[dict[str, str]] | None,
        answer: str,
        generation: int,
        cancel_event: threading.Event,
        on_chunk: Callable[[str], None],
        research_context: str = "",
    ) -> str:
        """Let the big brain continue or correct the small brain's answer, streamed as it writes.

        vx11 (crhy/voxa#116 §3): the router marked this turn "big", so the small
        brain's answer above already reached the ear; this asks the big brain,
        with that answer in front of it, for the depth it missed - the chunks
        run through the SAME batcher the answer used, so the correction is
        spoken sentence by sentence, exactly like the answer. No bridge line,
        no status line, no long silence: the deep half arrives when it arrives
        or the turn simply ends with what she said. The big brain's own budget
        (``big_brain_first_token_s`` to the first delta, ``big_brain_max_think_s``
        to content) still decides whether it gets that far; a big brain that is
        off, down or too slow adds NOTHING - the answer already stands.

        Returns the continuation actually streamed, or "" when there was none.
        """
        big = self._big_brain
        if big is None or not hasattr(big, "stream") or not answer or cancel_event.is_set():
            return ""
        chat: list[dict] = list(messages) if messages else [{"role": "user", "content": (prompt or "").strip()}]
        chat.append({"role": "assistant", "content": answer})
        if research_context:
            # #116 §5: every side of the question, then the instruction to lay it out.
            chat.append({"role": "user", "content": f"{research_context}\n\n{RESEARCH_CONTINUATION}"})
        else:
            chat.append({"role": "user", "content": BIG_CONTINUATION})
        try:
            chunks = big.stream(chat)
        except BigBrainUnavailable:
            # The cached /models probe says the big brain is not answering: the
            # small brain's answer stands, no apology, no notice (#116 §3).
            return ""
        parts: list[str] = []
        try:
            for chunk in chunks:
                if cancel_event.is_set():
                    break
                if chunk:
                    parts.append(chunk)
                    on_chunk(chunk)
        except BigBrainUnavailable:
            # Mid-continuation the big brain went silent: what it said of itself
            # stands with the answer; the rest is not coming and needs no words.
            pass
        return "".join(parts).strip()

    def _research_perspectives(self, topic: str, cancel_event: threading.Event, seconds: float = 3.0) -> list[str]:
        """The camps that disagree about ``topic``, named by the big brain (STORM, #116 §5).

        The big brain is idle while the small one answers, so this costs the spoken answer
        nothing; a big brain that is down or slow gives no camps and the fixed angles still run.
        """
        big = self._big_brain
        if big is None or not hasattr(big, "stream"):
            return []
        deadline = time.monotonic() + seconds
        parts: list[str] = []
        try:
            for chunk in big.stream([{"role": "user", "content": research.perspectives_prompt(topic)}]):
                if chunk:
                    parts.append(chunk)
                if cancel_event.is_set() or time.monotonic() > deadline:
                    break
        except Exception:  # noqa: BLE001 - BigBrainUnavailable or a transport error: no camps
            return []
        return research.parse_perspectives("".join(parts))

    def _record_turn(self, brain: str, *, escalated: bool, first_batch_at: list[float], turn_started: float) -> None:
        """Write this turn into the opt-in local log (#116 §6): brain, decision, timing."""
        if self._turn_log is None:
            return
        first_ms = 0
        if first_batch_at:
            first_ms = max(0, int((first_batch_at[0] - turn_started) * 1000))
        self._turn_log.record(
            TurnRecord(
                time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                kind="model",
                brain=brain,
                first_spoken_ms=first_ms,
                escalated=escalated,
                escalate_reason="rules" if escalated else "",
            )
        )

    # ---- the big brain reviewing the little brain (crhy/voxa#116 §6, task vb04) ----

    def _review_small_answer(self, question: str, answer: str, *, escalated: bool, context: str) -> None:
        """Start the background check of a spoken small-brain answer.

        Only when the user wants a big brain and it answers (vb04 §2); the review
        runs on the Reviewer's own worker thread, so this reply thread never
        waits for it and a dead big brain costs nothing here but the cached probe.
        """
        if self._reviewer is None or not answer:
            return
        big = self._big_brain
        # vx01 step 5: a cloud big brain reviews only when the user opted in
        # (big_brain_review_cloud); reviews_answers is True for brains that say
        # nothing about it, so every vb04 fake keeps working.
        if (
            big is None
            or not getattr(big, "enabled", False)
            or not getattr(big, "reviews_answers", True)
            or not big.available()
        ):
            return
        self._reviewer.request(
            question=question,
            answer=answer,
            kind="model",
            escalated=escalated,
            key=question,
            context=context,
        )

    def _on_review_case(self, case: ReviewCase) -> None:
        """A real disagreement landed off the reply path (the Reviewer's thread).

        Queue the correction; ``_say_pending_correction`` says it the moment Voxa
        is idle, and never over the user or mid-reply.
        """
        if case.correction:
            self._pending_correction = case.correction
            self._ui.schedule(self._say_pending_correction)

    def _say_pending_correction(self) -> bool:
        """Speak the queued correction when (only when) nobody is talking."""
        correction = self._pending_correction
        if not correction:
            return False
        if self._ui.reply_running():
            return False  # over the user or mid-reply: she waits, this can hold
        self._pending_correction = ""
        if self._ui.conversation_active():
            self._ui.speak(correction)
        else:
            self._ui.show_answer(correction)
        return False

    # ---- one-shot model requests whose result is an action -------------------------

    def draft(self, *, cold_check: str, model: str, user_prompt: str, messages: list[dict[str, str]],
              finish: Callable[[str], str | None], generation: int, cancel_event: threading.Event) -> None:
        def worker() -> None:
            try:
                client = self._backend()
                if hasattr(client, "is_model_loaded") and client.is_model_loaded(cold_check) is False:
                    self._ui.schedule(self._on_model_loading, cold_check, generation, cancel_event)
                answer = client.generate_stream(
                    model=model,
                    prompt=user_prompt,
                    cancel_event=cancel_event,
                    on_chunk=lambda chunk: None,
                    messages=messages,
                )
                self._ui.schedule(self.draft_finished, answer, generation, cancel_event, finish)
            except OllamaError as exc:
                self._ui.schedule(self.draft_error, str(exc), generation, cancel_event)
            except Exception as exc:  # noqa: BLE001 - a dead draft thread must never be silent either
                logging.exception("the AI draft thread crashed")
                self._ui.schedule(self.draft_error, f"{type(exc).__name__}: {exc}", generation, cancel_event)

        threading.Thread(target=worker, name=f"draft-{generation}", daemon=True).start()

    def draft_finished(self, answer: str, generation: int, cancel_event: threading.Event,
                           finish: Callable[[str], str | None]) -> bool:
        if not self._ui.current(generation, cancel_event):
            return False
        self._ui.set_busy(True)
        if cancel_event.is_set():
            self._ui.task_end("cancelled")
            self._ui.status("AI request stopped.")
            return False
        try:
            reply = finish(strip_reasoning(answer))
        except Exception as exc:  # noqa: BLE001 - the mail client or LibreOffice may not be installed
            self._ui.task_end("failed", str(exc))
            logging.warning("AI draft failed: %s", exc)
            self._ui.toast(f"Could not complete that: {exc}")
            self._ui.status("Draft failed.")
            return False
        if reply is None:
            return False  # another answer to the same words is on its way
        self._ui.task_end("done")
        display = f"{reply}\n{self.search_source}" if self.search_source else reply
        self._ui.show_answer(display)
        if not self._ui.assistant_active():
            self._ui.toast(reply)
        elif self._ui.conversation_active():
            self._ui.speak(reply)
        else:
            self._ui.reply_finished(False)
            self._ui.toast(reply)
        self._ui.status(reply)
        return False

    def carry_out(self, work: Callable[[], str], generation: int, cancel_event: threading.Event) -> None:
        """Do what a draft decided on in a thread of its own, then say its sentence like any other answer (#242)."""
        def worker() -> None:
            try:
                self._ui.schedule(self.draft_finished, work(), generation, cancel_event, lambda said: said)
            except Exception as exc:  # noqa: BLE001 - a tool touches the host, and a dead thread must never be silent
                logging.exception("a plan crashed")
                self._ui.schedule(self.draft_error, f"{type(exc).__name__}: {exc}", generation, cancel_event)

        threading.Thread(target=worker, name=f"plan-{generation}", daemon=True).start()

    def draft_error(self, error: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        self._ui.set_busy(True)
        self._ui.task_end("failed", error)
        logging.warning("AI request failed: %s", error)
        if self._ui.conversation_active():
            self._ui.fail_assistant("The AI request failed")
        self._ui.toast(error)
        self._ui.status(self._ui.idle_status() if self._ui.conversation_active() else "AI request failed.")
        return False

    # ---- the page-aware browser task --------------------------------------------------

    def browse(self, prompt: str, generation: int, cancel_event: threading.Event) -> None:
        """Run the page-aware planner in one worker thread and speak the result."""

        def on_step(call: intents.ToolCall, result: ToolResult, ms: int) -> None:
            self._ui.log_action(
                prompt,
                "browser",
                tool=call.tool,
                args=call.args,
                ok=result.ok,
                speech=result.speech,
                detail=result.detail,
                ms=ms,
            )

        def on_caption(call: intents.ToolCall) -> None:
            if call.tool == "click_on":
                detail = f"Clicking {call.args.get('text', '')}…"
            else:
                detail = "Reading the page…"
            self._ui.schedule(self._ui.browser_step, detail, generation, cancel_event)

        def worker() -> None:
            try:
                def ask_model(messages: list[dict]) -> str:
                    return self._backend().generate_stream(
                        model=self._ui.chat_model(),
                        prompt=messages[-1]["content"],
                        messages=messages,
                        cancel_event=cancel_event,
                        on_chunk=lambda chunk: None,
                    )

                answer = planner.run_browser_task(
                    prompt,
                    ask_model,
                    get_session(),
                    self._ui.tools(),
                    on_step=on_step,
                    should_stop=cancel_event.is_set,
                    on_caption=on_caption,
                )
                self._ui.schedule(self.draft_finished, answer, generation, cancel_event, lambda text: text)
            except OllamaError as exc:
                self._ui.schedule(self.draft_error, str(exc), generation, cancel_event)
            except Exception:
                self._ui.schedule(
                    self.draft_error,
                    "I lost contact with my browser. Say that again and I'll reopen it.",
                    generation,
                    cancel_event,
                )

        threading.Thread(target=worker, name=f"browse-{generation}", daemon=True).start()

    # ---- "open the website" after a web search --------------------------------------------

    def open_website(self, kind: str, words: str | None, original: str) -> None:
        """Open the site of the last searched URL; with words, search for them first."""
        if words:
            threading.Thread(
                target=self.search_for_website,
                args=(kind, words, original, self._ui.query_generation(), self._ui.current_cancel()),
                name="website-search",
                daemon=True,
            ).start()
            return
        self.open_stored_website(kind, original)

    def search_for_website(self, kind: str, words: str, original: str,
                           generation: int, cancel_event: threading.Event) -> None:
        query = spelling_quote(websearch.search_query_for(words, self._ui.web_mode(), None) or words)
        try:
            results = websearch.search(query)
        except Exception:  # noqa: BLE001 - offline or blocked: fall back to what is stored
            results = []
        if results:
            self.last_site_url = (time.time(), results[0].url)
            remember_domain(results[0].url)
        self._ui.schedule(self.open_stored_website, kind, original, generation, cancel_event)

    def open_stored_website(self, kind: str, original: str, generation: int | None = None,
                            cancel_event: threading.Event | None = None) -> None:
        if generation is not None and not self._ui.current(generation, cancel_event):
            return
        stored = self.last_site_url
        if stored is None or not website_fresh(stored[0], time.time()):
            self._ui.toast("Which website? Tell me its name.")
            return
        url = site_of_url(stored[1]) if kind == "site" else stored[1]
        self._ui.open_url(url, original)

    # ---- warming a picked model up --------------------------------------------------

    def warm_up_once(self, model: str) -> None:
        """Called each time a brain's server answers. A server that Voxa starts is warmed again, because a restart
        forgets everything; another one only once per model, so a model that was unloaded on purpose stays out."""
        if model and (model not in self._warmed or getattr(self._backend(), "loads_by_itself", False)):
            self._warmed.add(model)
            self.warm_up(model)

    def warm_up(self, model: str) -> None:
        """Load the brain and let it read her instructions, so the first question waits for neither (#230).

        The brain keeps what it read: a request that begins with the same text costs only its own few words. So this
        sends the real beginning of a request, also when the model is loaded already. It needs no microphone and runs
        while OFFLINE too.
        """
        running = self._warming
        if not model or self.pending_user_generation is not None or (running is not None and running.model == model):
            return
        client = self._backend()
        if not hasattr(client, "is_model_loaded"):
            return
        if running is not None:
            running.cancel.set()  # another brain was picked meanwhile
        warming = self._warming = _WarmUp(model)
        messages = [*self._ui.conversation_messages(), {"role": "user", "content": "hi"}]

        def worker() -> None:
            try:
                loaded = client.is_model_loaded(model)
                if loaded is None or (loaded is False and getattr(client, "loads_by_itself", False)):
                    return  # not up yet: this is called again when it answers
                if loaded is False:
                    self._ui.schedule(self._show_warm_up, warming)
                    # One brain resident (issue #188 requirement 5): the previous
                    # Ollama model leaves memory before the new one is asked to
                    # load, so a 4 GB card is not left holding two of them.
                    if hasattr(client, "unload_others"):
                        client.unload_others(model)
                client.generate_stream(model=model, prompt="hi", messages=messages, cancel_event=warming.cancel,
                                       on_chunk=lambda chunk: None, num_predict=1)
            except OllamaError as exc:
                warming.error = str(exc)
            except Exception as exc:  # noqa: BLE001 - the loading spinner must not stick forever
                logging.exception("the AI warm-up thread crashed")
                warming.error = f"{type(exc).__name__}: {exc}"
            finally:
                warming.done.set()
                self._ui.schedule(self._warm_up_ended, warming)

        threading.Thread(target=worker, name="brain-warm-up", daemon=True).start()

    def _show_warm_up(self, warming: _WarmUp) -> bool:
        """The model has to be loaded first: say so ("Loading tiny… 3s")."""
        if not warming.done.is_set() and self.pending_user_generation is None:
            warming.shown = self._ui.new_query(False)
            self._on_model_loading(warming.model, *warming.shown)
        return False

    def _warm_up_ended(self, warming: _WarmUp) -> bool:
        if self._warming is warming:
            self._warming = None
        if warming.shown is not None and self._ui.current(*warming.shown):
            self.stop_model_loading()
            if warming.error:
                self._ui.toast(warming.error)
            self._ui.status("Ready")
        return False

    # ---- the notes the worker sends while it waits ----------------------------------

    def _on_server_busy(self, generation: int, cancel_event: threading.Event) -> bool:
        if self._ui.current(generation, cancel_event) and not cancel_event.is_set():
            note = "The AI server is busy with another request. Voxa will answer as soon as it is free."
            self._ui.status_busy(note)
            self._ui.toast(note)
            self._ui.assistant_state(AssistantState.THINKING, "AI server busy — waiting in line")
        return False

    def _generate_stream(self, client: object, *, model: str, prompt: str, messages: list[dict],
                         cancel_event: threading.Event, on_chunk, generation: int) -> str:
        """One streamed answer, asked again once when the card ran out of memory.

        Task vxr2 (crhy/voxa#9): an out-of-memory answer means the brain is on a
        card with no room left. The engine is moved to the chosen card and the
        question asked again, so a full card is fixed instead of only blamed; when
        there is nothing to move, the failure stands and is reported as it was.

        vfix6: a dead engine answers HTTP 500 ("llama-server process has
        terminated") before a single chunk. When Voxa owns the engine, restart it
        once and ask again; a retry that still fails says the brain restarted and
        failed, not just that the server did.
        """
        streamed: list[str] = []

        def track(chunk: str) -> None:
            streamed.append(chunk)
            on_chunk(chunk)

        def ask() -> str:
            return client.generate_stream(
                model=model, prompt=prompt, cancel_event=cancel_event, on_chunk=track, messages=messages
            )

        try:
            return ask()
        except BackendError as exc:
            if exc.kind == OUT_OF_MEMORY and self._ui.managed_backend():
                if not self._recover_memory_error(generation, cancel_event):
                    raise
                return ask()
            if exc.kind in (SERVER_ERROR, DOWN) and not streamed and self._ui.managed_backend():
                if not self._restart_engine(client, model, generation, cancel_event):
                    raise BrainRestartError(exc.detail, kind=exc.kind) from exc
                try:
                    return ask()
                except BackendError as retry_exc:
                    raise BrainRestartError(retry_exc.detail, kind=retry_exc.kind) from retry_exc
            raise

    def _recover_memory_error(self, generation: int, cancel_event: threading.Event) -> str:
        """Move the brain off a full card, and say so in words the user hears."""
        recover = getattr(self._ui, "recover_memory_error", None)
        if recover is None:
            return ""
        note = recover()
        if not note or not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return ""
        self._ui.schedule(self._on_memory_recovery, note, generation, cancel_event)
        return note

    def _on_memory_recovery(self, note: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        self._ui.status_busy(note)
        self._ui.toast(note)
        self._ui.assistant_state(AssistantState.WORKING, note)
        if self._ui.conversation_active():
            self._ui.speak(note)
        return False

    def _restart_engine(self, client: object, model: str, generation: int,
                        cancel_event: threading.Event) -> bool:
        """Restart the engine Voxa owns and wait briefly for it to answer again.

        True when the engine is reachable afterwards; False when the request has
        to stand failed (stale generation, cancel, or it never comes back).
        """
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        self._ui.schedule(self._on_brain_restarting, generation, cancel_event)
        return self._restarted(client, model, generation, cancel_event) is not None

    def _restarted(self, client: object, model: str, generation: int, cancel_event: threading.Event) -> bool | None:
        """Restart the engine and wait until it answers: whether the model is loaded, or None if the engine does not come.

        An engine that is not installed, or that ends at once, is not waited for (#250).
        """
        gave_up = getattr(self._ui, "backend_gave_up", lambda: False)
        self._ui.restart_backend()
        deadline = self._clock() + AI_SERVER_WAIT_SECONDS
        while self._clock() < deadline and self._ui.current(generation, cancel_event) and not cancel_event.is_set():
            loaded = client.is_model_loaded(model) if hasattr(client, "is_model_loaded") else None
            if loaded is not None or gave_up():
                return loaded
            time.sleep(AI_SERVER_WAIT_DELAY)
        return None

    def _on_brain_restarting(self, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        note = "My AI server failed, so I'm restarting it…"
        self._ui.status_busy(note)
        self._ui.toast(note)
        self._ui.assistant_state(AssistantState.WORKING, note)
        if self._ui.conversation_active():
            self._ui.speak(note)
        return False

    def _on_model_loading(self, model: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        self._loading_model_since = self._clock()
        self._loading_model_name = short_model_name(model)
        self._loading_generation = generation
        self._loading_cancel = cancel_event
        self.show_model_loading()
        self._loading_source = self._ui.ticker_start(self._model_loading_tick)
        return False

    @property
    def loading_model_since(self) -> float | None:
        """When the current "Loading … Ns" note started, or None if none is showing."""
        return self._loading_model_since

    def show_model_loading(self) -> None:
        seconds = int(self._clock() - self._loading_model_since) if self._loading_model_since is not None else 0
        detail = f"Loading {self._loading_model_name}… {seconds}s"
        self._ui.status_busy(detail)
        self._ui.assistant_state(AssistantState.WORKING, detail)

    def _model_loading_tick(self) -> bool:
        if self._loading_model_since is None:
            return False
        if self._loading_cancel is not None and self._loading_cancel.is_set():
            self.stop_model_loading()
            return False
        if self._loading_generation != self._ui.query_generation():
            self.stop_model_loading()
            return False
        self.show_model_loading()
        return True

    def stop_model_loading(self) -> None:
        if self._loading_source:
            self._ui.ticker_stop(self._loading_source)
            self._loading_source = 0
        self._loading_model_since = None
        self._loading_model_name = ""
        self._loading_generation = -1
        self._loading_cancel = None

    def _on_ai_server_starting(self, generation: int, cancel_event: threading.Event) -> bool:
        """A stopped managed backend is being restarted: say so instead of failing silent."""
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        detail = f"Starting {self._ui.backend_label()}…"
        self._ui.status_busy(detail)
        self._ui.assistant_state(AssistantState.WORKING, detail)
        return False

    # ---- the generation-tagged reports MainWindow reacts to -------------------------

    def _on_query_finished(self, answer: str, generation: int, cancel_event: threading.Event,
                           heard: str = "", notes_prefix: str = "") -> bool:
        if not self._ui.current(generation, cancel_event):
            return False
        self.stop_model_loading()
        self._ui.set_busy(True)
        if cancel_event.is_set():
            if self._history and self.pending_user_generation == generation:
                self._history.drop_last()
            self.pending_user_generation = None
            self._ui.task_end("cancelled")
            self.finish_action_record(generation, ok=False, detail="cancelled")
            self._ui.status("AI request stopped.")
            return False
        self._ui.task_end("done")
        self._ui.status("AI response complete.")
        # A thinking model streams its scratchpad in with the reply. Replace
        # what was streamed with just the answer, so the chain of thought is
        # neither left on screen nor read aloud in conversation mode.
        spoken = strip_reasoning(answer)
        if claims_action(spoken) and not self._ui.tool_ran():
            # The model talked as if it had acted, but no tool ran: answer honestly.
            self._ui.log_action(heard, "false_claim", detail=first_sentences(answer, 1))
            spoken = FALSE_CLAIM_REPLY
        if spoken and spoken != FALSE_CLAIM_REPLY and self.search_results:
            query = ((self.search_record or {}).get("args") or {}).get("query", "")
            spoken = websearch.grounded_answer(spoken, self.search_results, query)
        # vx21: what was read out as the user's own notes rides in front of the
        # answer on screen too; the answer itself is kept and remembered as hers.
        display = f"{notes_prefix} {spoken}" if notes_prefix and spoken else spoken
        if display != answer:
            self._ui.show_reply(display)
        self._ui.show_answer(display)
        replaced = spoken == FALSE_CLAIM_REPLY
        if spoken:
            self._history.add_assistant(spoken)
        elif self._history and self.pending_user_generation == generation:
            # Do not leave a question without an answer in the model thread.
            self._history.drop_last()
        self.pending_user_generation = None
        if spoken and self._ui.conversation_active():
            if replaced:
                self._ui.reset_early_speech()  # what was said early is being corrected: say the honest answer in full
                self._ui.speak(spoken)
            elif not self._ui.early_speech_finish(spoken, generation):
                self._ui.speak(spoken)
        else:
            if self._ui.conversation_active():  # nothing to say: back to waiting
                self._ui.reply_finished(self._ui.waiting_for_prompt())
            if answer and self._ui.auto_speak_enabled():
                self._ui.auto_speak()
        self.finish_action_record(generation, speech=spoken)
        # vb04 §2: a review that disagreed while this reply was running gets its
        # chance now, when she has just finished speaking.
        self._say_pending_correction()
        return False

    def _on_query_timeout(self, generation: int, cancel_event: threading.Event) -> bool:
        """Task vdict10 (issue #188): the thinking ceiling fired - say so, listen again.

        Unlike the other reports this one does not check ``cancel_event``: cancelling
        the request IS what fired it. A user-initiated cancel is told apart by the
        generation the cancelling path bumps, which makes ``current`` False here.
        """
        if not self._ui.current(generation, cancel_event):
            return False
        self.stop_model_loading()
        self._ui.set_busy(True)
        if self._history and self.pending_user_generation == generation:
            # The turn produced no answer, so it must not sit in the conversation
            # history as a question with nothing following it.
            self._history.drop_last()
        self.pending_user_generation = None
        self._ui.task_end("cancelled")
        self.finish_action_record(generation, ok=False, detail="thinking timed out")
        logging.warning("AI request timed out after %ss of thinking", THINKING_CAP_SECONDS)
        self._ui.status(f"The model did not answer within {int(THINKING_CAP_SECONDS)} seconds.")
        if self._ui.conversation_active():
            self._ui.speak(THINKING_TIMEOUT_REPLY)
        # Retire the request: the worker is still blocked on a silent socket and its
        # late completion must not report over this one.
        self._ui.new_query(False)
        return False

    def _on_query_error(self, error: str, generation: int, cancel_event: threading.Event,
                        spoken: str = "") -> bool:
        if not self._ui.current(generation, cancel_event) or cancel_event.is_set():
            return False
        self.stop_model_loading()
        self._ui.set_busy(True)
        if self._history and self.pending_user_generation == generation:
            # The turn produced no usable answer, so it must not sit in the
            # conversation history as an unanswered question with no reply.
            self._history.drop_last()
        self.pending_user_generation = None
        self._ui.task_end("failed", error)
        self.finish_action_record(generation, ok=False, detail=error)
        logging.warning("AI request failed: %s", error)
        if self._ui.conversation_active():
            self._ui.fail_assistant("The AI request failed")
            self._ui.speak(self.apology(spoken))
        self._ui.toast(error)
        self._ui.status(self._ui.idle_status() if self._ui.conversation_active() else "AI request failed.")
        return False

    def apology(self, kind_message: str = "") -> str:
        """Hands-free users cannot see the toast: the failed request must be heard too.

        vf04: it goes through the SAME path as a normal reply. A bare
        ``speech.speak`` never mutes the conversation and own_speech never
        hears it, so inside an open follow-up window Voxa took her own
        "Sorry, I could not get an answer" as a new request and apologised
        on and on.

        #138: when the failure is a normalized BackendError, its kind's plain
        sentence rides along ("... The AI server ran out of memory while it
        was answering."), so the user hears WHY and not just the old blanket
        apology for every failure.
        """
        return f"{AI_APOLOGY} {kind_message}" if kind_message else AI_APOLOGY

    def finish_action_record(self, generation: int, ok: bool = True, speech: str = "", detail: str = "") -> None:
        """Write the final record of a model request the pre-call record was logged for.

        Without it the action log only ever shows the pre-call line (ok null, empty
        speech, ms 0) for every heard request, healthy or broken alike. vf04: only a
        record written by THIS query generation is finished; a stale worker's tuple
        is dropped instead of stamping the wrong request.
        """
        pending, self._action_pending = self._action_pending, None
        if pending is None or pending[3] != generation:
            return
        heard, route, started = pending[:3]
        self._ui.log_action(
            heard,
            route,
            ok=ok,
            speech=speech,
            detail=detail,
            ms=max(0, int((self._clock() - started) * 1000)),
            timings=self._ui.cmd_timings(self._clock()),
        )
