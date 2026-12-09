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
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import websearch
from .agent import intents, planner
from .agent.bigbrain import BigBrainUnavailable
from .agent.brainreview import ReviewCase, Reviewer
from .agent.brains import choose_brain, needs_lookup
from .agent.claims import claims_action, first_sentences
from .agent.result import ToolResult
from .agent.tools.web import get_session
from .agent.turnlog import BIG_BRAIN, LITTLE_BRAIN, TurnLog, TurnRecord
from .backend import BackendError
from .conversation import ConversationHistory
from .ollama import OllamaError, strip_reasoning
from .spellings import quote as spelling_quote
from .ui.state import AssistantState

# A heard question is worth waiting briefly for a stopped managed backend
# (ollama serve / llama-server) to come back before the request fails.
AI_SERVER_WAIT_SECONDS = 30.0
AI_SERVER_WAIT_DELAY = 0.5
# Hands-free users cannot see the toast, so a failed request must also say why out loud.
AI_APOLOGY = "Sorry, I could not get an answer from the model."
FALSE_CLAIM_REPLY = (
    "I couldn't do that. Try saying it as a direct command, like “close Brutal Chess”."
)
# Batch streamed chunks so the main loop schedules at most one idle callback
# per batch instead of one per token chunk.
CHUNK_BATCH_SIZE = 8
# How long one heard question may still reuse the last web search.
SEARCH_REUSE_SECONDS = 180.0
# "Open the website" after a web search: the site of the last searched URL, remembered this long.
WEBSITE_MEMORY_SECONDS = 600.0

# #116 §3: the small brain's bridge line for a deep answer that has not started talking
# yet. 0.8 s is well inside the big brain's own first-token budget (settings), and the
# bridge is what the user hears while the big brain keeps streaming behind it.
BRIDGE_SECONDS = 0.8
# vb06 #116: a thinking big brain can hold the turn for a while after its first delta.
# If no content has arrived 8 s in, one short status line is spoken (never a question,
# never repeated, and never a second one); past Settings.big_brain_max_think_s the
# request stops and the small brain answers.
THINKING_STATUS_SECONDS = 8.0
THINKING_STATUS_LINE = "Still working on it."
# Short, spoken once per turn, chosen per request so the same words do not own every
# hard question. Never a refusal and never a question back (core tenet of #116).
BRIDGE_LINES = (
    "Let me think about that.",
    "Let me look into that properly.",
    "Good question - one moment.",
    "That one needs some thought, one moment.",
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
        # The "Loading tiny… 3s" note while a cold model warms up.
        self._loading_model_since: float | None = None
        self._loading_model_name: str = ""
        self._loading_source: int = 0
        self._loading_generation: int = -1
        self._loading_cancel: threading.Event | None = None

    # ---- the heard question itself -------------------------------------------------

    def ask(self, *, model: str, prompt: str, messages: list[dict[str, str]],
            heard: str, generation: int, cancel_event: threading.Event) -> None:
        """One heard question: keep one bounded thread for it and report at the end.

        Typed questions and spoken conversation use the same model, so
        follow-ups must see the same earlier turns regardless of how the user
        entered them.
        """
        self.search_record = None
        self.search_source = ""
        self.search_results = []

        pending_chunks: list[str] = []
        # When the first text of this turn reached the UI (the first chunk) or the
        # bridge line was spoken: the turn log's time-to-first-spoken-word (#116 §6).
        first_batch_at: list[float] = []
        turn_started = self._clock()

        def flush_chunks() -> None:
            if pending_chunks:
                batch = "".join(pending_chunks)
                pending_chunks.clear()
                self._ui.schedule(self._ui.append_batch, batch, generation, cancel_event)

        def on_chunk(chunk: str) -> None:
            if not first_batch_at:
                first_batch_at.append(self._clock())
            pending_chunks.append(chunk)
            if len(pending_chunks) >= CHUNK_BATCH_SIZE:
                flush_chunks()

        def worker() -> None:
            try:
                client = self._backend()
                nonlocal messages, prompt
                # Web search only augments the question of a real AI backend:
                # the contract marks the real ones with capabilities(); a
                # client that predates the contract gets the question as
                # asked, exactly like the old isinstance guard did (#138).
                context = ""
                if self._ui.web_enabled() and hasattr(client, "capabilities"):
                    context = self.web_context(prompt, generation, cancel_event, needs_lookup(heard))
                    if context:
                        if messages:
                            messages = [*messages[:-1], {**messages[-1], "content": f"{context}\n\n{messages[-1]['content']}"}]
                        else:
                            prompt = f"{context}\n\nQuestion: {prompt}"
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
                # "small" is exactly today's path below; "big" streams the big brain
                # into the SAME chunk batcher and sentence streamer, and the small
                # brain probes (busy note, "Loading …", backend restart) only run
                # when the small brain actually answers.
                wants_big = (
                    self._big_brain is not None
                    and choose_brain(heard, tool_hit=False, last_brain=self.last_brain) == "big"
                )
                if wants_big and self._answer_big_brain(
                    prompt,
                    messages,
                    heard,
                    generation,
                    cancel_event,
                    on_chunk,
                    flush_chunks,
                    pending_chunks,
                    first_batch_at,
                    turn_started,
                ):
                    return
                # Behavior differs: only llama.cpp/Strata servers serve one request
                # at a time, so a heard question can queue behind a coding agent;
                # Ollama answers both at once and must not pay for that probe.
                if hasattr(client, "is_busy") and client.is_busy():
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
                    self._ui.restart_backend()
                    deadline = self._clock() + AI_SERVER_WAIT_SECONDS
                    while (
                        self._clock() < deadline
                        and self._ui.current(generation, cancel_event)
                        and not cancel_event.is_set()
                    ):
                        loaded = client.is_model_loaded(model)
                        if loaded is not None:
                            break
                        time.sleep(AI_SERVER_WAIT_DELAY)
                    if loaded is not None:
                        # The restarted backend is reachable again: fill the picker with
                        # the real model list so it stops saying "not running".
                        self._ui.schedule(self._ui.models_refreshed)
                    if loaded is False:
                        self._ui.schedule(self._on_model_loading, model, generation, cancel_event)
                answer = client.generate_stream(
                    model=model,
                    prompt=prompt,
                    cancel_event=cancel_event,
                    on_chunk=on_chunk,
                    messages=messages,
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
                        if messages:
                            messages = [
                                *messages[:-1],
                                {**messages[-1], "content": f"{context}\n\n{messages[-1]['content']}"},
                            ]
                        else:
                            prompt = f"{context}\n\nQuestion: {prompt}"
                        answer = client.generate_stream(
                            model=model,
                            prompt=prompt,
                            cancel_event=cancel_event,
                            on_chunk=on_chunk,
                            messages=messages,
                        )
                flush_chunks()
                self._ui.schedule(self._on_query_finished, answer, generation, cancel_event, heard)
                if not cancel_event.is_set():
                    self.last_brain = LITTLE_BRAIN
                    self._record_turn(
                        LITTLE_BRAIN, escalated=wants_big, first_batch_at=first_batch_at, turn_started=turn_started
                    )
                    # vb04 §2: the reply is finished and on its way to the ear, so
                    # the big brain may start checking it now - on its own worker,
                    # never delaying anything this thread still does.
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

        threading.Thread(target=worker, name=f"ollama-query-{generation}", daemon=True).start()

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
            self.search_source = websearch.source_line(results)
            self.search_results = results
            return websearch.format_for_prompt(query, results)
        return ""

    # ---- the big brain of crhy/voxa#116: depth without making anyone wait ---------

    def _answer_big_brain(
        self,
        prompt: str,
        messages: list[dict[str, str]] | None,
        heard: str,
        generation: int,
        cancel_event: threading.Event,
        on_chunk: Callable[[str], None],
        flush_chunks: Callable[[], None],
        pending_chunks: list[str],
        first_batch_at: list[float],
        turn_started: float,
    ) -> bool:
        """Let the big brain answer one free-form turn, streamed into speech as it writes.

        The chunks go through the SAME batcher and sentence streamer the small brain
        uses, so speaking starts at the first complete sentence (#116 §3). While the
        big brain has not said anything after 0.8 s one short bridge line is spoken,
        while the stream keeps running and the answer follows it; a big brain still
        writing no content after 8 s of thinking (vb06) adds one short status line,
        never a second one, and past ``Settings.big_brain_max_think_s`` the request
        stops here as a hand-back and the small brain answers. A big brain that cannot
        answer at all (down, or too slow by its own first-token budget, or silent
        mid-answer with nothing spoken) hands the turn to the small path with no
        extra words; with a half-spoken sentence the early-speech state is retired
        first, exactly like the false-claim replacement in ``_on_query_finished``.

        True when the turn was handled (answered or retired); False when the small
        brain must take the turn.
        """
        big = self._big_brain
        if big is None or not hasattr(big, "stream"):
            return False
        chat: list[dict] = list(messages) if messages else [{"role": "user", "content": (prompt or "").strip()}]
        try:
            chunks = big.stream(chat)
        except BigBrainUnavailable:
            # The cached /models probe says the big brain is not answering: the small
            # brain takes the turn immediately, no apology, no notice (#116 §3).
            return False
        bridge_line = random.choice(BRIDGE_LINES)
        first_chunk = threading.Event()

        def speak_bridge() -> None:
            if first_chunk.is_set() or cancel_event.is_set() or not self._ui.conversation_active():
                return
            if not first_batch_at:
                first_batch_at.append(self._clock())  # this line is the turn's first spoken word
            self._ui.schedule(self._ui.speak, bridge_line)

        timer = threading.Timer(BRIDGE_SECONDS, speak_bridge)
        timer.daemon = True
        timer.start()

        def speak_status() -> None:
            if first_chunk.is_set() or cancel_event.is_set() or not self._ui.conversation_active():
                return
            if not first_batch_at:
                first_batch_at.append(self._clock())  # this line is the turn's first spoken word
            self._ui.schedule(self._ui.speak, THINKING_STATUS_LINE)

        status_timer = threading.Timer(THINKING_STATUS_SECONDS, speak_status)
        status_timer.daemon = True
        status_timer.start()
        parts: list[str] = []
        try:
            for chunk in chunks:
                timer.cancel()
                status_timer.cancel()
                first_chunk.set()
                if cancel_event.is_set():
                    break
                parts.append(chunk)
                on_chunk(chunk)
        except BigBrainUnavailable:
            timer.cancel()
            status_timer.cancel()
            if not parts:
                return False
            # Half an answer was already spoken: do not let the small brain's answer
            # continue from a fragment of the big one.
            pending_chunks.clear()
            self._ui.schedule(self._ui.reset_early_speech)
            self._ui.schedule(self._ui.show_reply, "")
            parts.clear()
            first_batch_at.clear()
            return False
        timer.cancel()
        status_timer.cancel()
        first_chunk.set()
        flush_chunks()
        self._ui.schedule(self._on_query_finished, "".join(parts), generation, cancel_event, heard)
        if not cancel_event.is_set():
            self.last_brain = BIG_BRAIN
            self._record_turn(BIG_BRAIN, escalated=True, first_batch_at=first_batch_at, turn_started=turn_started)
        return True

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
              finish: Callable[[str], str], generation: int, cancel_event: threading.Event) -> None:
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
                           finish: Callable[[str], str]) -> bool:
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
        """Load the small brain the first time its server answers, so the first question
        never waits for the model (rhY 2026-12-04: "it should load immediately when she boots")."""
        warmed = self.__dict__.setdefault("_warmed_models", set())
        if model and model not in warmed:
            warmed.add(model)
            self.warm_up(model)

    def warm_up(self, model: str) -> None:
        # Loading a model into memory does not need the microphone, so this runs
        # whether the assistant is ACTIVE or OFFLINE. A 1-token request makes the
        # cold-start wait happen the moment the user picks the model.
        if not model:
            return
        client = self._backend()
        if not hasattr(client, "is_model_loaded") or client.is_model_loaded(model) is not False:
            return
        generation, cancel_event = self._ui.new_query(False)
        self._ui.schedule(self._on_model_loading, model, generation, cancel_event)

        def worker() -> None:
            try:
                client.generate_stream(
                    model=model,
                    prompt="hi",
                    cancel_event=cancel_event,
                    on_chunk=lambda chunk: None,
                    num_predict=1,
                )
                if not cancel_event.is_set():
                    self._ui.schedule(self._warm_up_finished, generation, cancel_event)
            except OllamaError as exc:
                if not cancel_event.is_set():
                    self._ui.schedule(self._warm_up_failed, str(exc), generation, cancel_event)
            except Exception as exc:  # noqa: BLE001 - the loading spinner must not stick forever
                logging.exception("the AI warm-up thread crashed")
                if not cancel_event.is_set():
                    self._ui.schedule(self._warm_up_failed, f"{type(exc).__name__}: {exc}", generation, cancel_event)

        threading.Thread(target=worker, name=f"warm-up-{generation}", daemon=True).start()

    def _warm_up_finished(self, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event):
            return False
        self.stop_model_loading()
        self._ui.status("Ready")
        return False

    def _warm_up_failed(self, error: str, generation: int, cancel_event: threading.Event) -> bool:
        if not self._ui.current(generation, cancel_event):
            return False
        self.stop_model_loading()
        self._ui.toast(error)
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
                           heard: str = "") -> bool:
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
        if spoken != answer:
            self._ui.show_reply(spoken)
        self._ui.show_answer(spoken)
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
