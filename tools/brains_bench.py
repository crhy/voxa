#!/usr/bin/env python3
"""Measure the two brains of crhy/voxa#116 on real model servers (task vb05).

Four modes answer every question of tests/fixtures/brains_bench.jsonl:

    small   the little brain alone (Ollama, spaced:0.8b-rel else spaced:0.8b-lora);
    big     the big brain alone (OpenAI-compatible server, http://127.0.0.1:8080/v1),
            thinking ON as in production (vb06);
    routed  production routing: voxa.agent.brains.choose_brain picks, and the turn is
            handed back when no delta of any kind arrives within
            Settings.big_brain_first_token_s or the first content delta is slower
            than Settings.big_brain_max_think_s, exactly as query_controller does;
    voxa    the real Voxa turn path in-process (vb07): intents.route_spoken sends the
            question to a tool when one answers it, web_context looks factual questions
            up before answering (forced for office-holder/price/weather questions),
            and QueryController picks the brain and streams the answer through the
            real OllamaClient/BigBrain with the production settings. Tools that would
            touch the desktop (type_text, find_nearby, briefing, trip_plan) are not run
            here; those turns fall through to the model exactly like a failed tool does
            in production. Web lookups are live: the network is allowed.

Per mode it prints the line the vb05 gate reads, first_ms counting the first
CONTENT delta, and an extra line for the first REASONING delta (vb06):

    <mode> correct: N/40 median_first_ms: X p90_first_ms: Y
    <mode> reasoning_first: seen N/40 median_first_ms: X p90_first_ms: Y

correct = every "must contain" keyword group of the question matched in the answer.
The servers are the ones Voxa talks to; this tool never starts or stops them.

    /usr/bin/python3 tools/brains_bench.py [--modes small,big,routed,voxa] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxa.agent import intents  # noqa: E402
from voxa.agent.bigbrain import DEFAULT_MAX_TOKENS, BigBrain  # noqa: E402
from voxa.agent.brains import choose_brain  # noqa: E402
from voxa.agent.tools import default_registry  # noqa: E402
from voxa.config import Settings  # noqa: E402
from voxa.conversation import ConversationHistory  # noqa: E402
from voxa.ollama import OllamaClient, open_url  # noqa: E402
from voxa.openai_compat import OpenAICompatibleClient, OpenAICompatibleError  # noqa: E402
from voxa.query_controller import QueryController  # noqa: E402

# Tools the voxa mode runs for real: exact answers the desktop never touches.
# Everything else intents.route finds is a desktop action a bench must not
# perform (typing, opening windows, briefing) - those turns fall through to
# the model, exactly as they do when the tool itself fails.
VOXA_SAFE_TOOLS = {"calculate", "local_weather", "tell_time"}

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "brains_bench.jsonl"

OLLAMA_BASE = "http://127.0.0.1:11434"
BIG_BASE = "http://127.0.0.1:8080/v1"
# Settings.big_brain_first_token_s is the production hand-back deadline: wall clock
# from request start to the FIRST DELTA OF ANY KIND (vb06 - reasoning or content).
# The routed mode must fall back at exactly this wait, no sooner and no later.
BIG_FIRST_TOKEN_S = float(Settings().big_brain_first_token_s)
# Settings.big_brain_max_think_s caps the whole wait for the first content delta;
# past it the thinking big brain loses the turn to the small brain.
BIG_MAX_THINK_S = float(Settings().big_brain_max_think_s)
# The big mode measures raw big-brain latency, so it waits instead of handing back.
BIG_PROBE_FIRST_TOKEN_S = 60.0
# Spoken answers (num_predict) stay short on the small brain, as in production.
SMALL_NUM_PREDICT = 512
# voxa/window.py CONVERSATION_SYSTEM_PROMPT, copied so this tool needs no GTK;
# both brains answer the real conversation prompt in Voxa, so both answer it here.
SYSTEM_PROMPT = (
    "You are Voxa, a hands-free voice assistant on the user's desktop. Keep "
    "answers short and conversational — one or two sentences — since they are spoken aloud. "
    "Answer only from what you actually know; if you are not sure, say so plainly rather than "
    "guessing or inventing a confident-sounding fact. "
    "You cannot perform actions in this reply: never say you opened, closed, sent, played, "
    "saved, deleted, booked or changed anything. If the user asked for an action you cannot "
    "perform, say you could not do it and suggest how to phrase it as a direct command. "
    "Never use emoji or Markdown in a spoken reply."
)


class Answer:
    def __init__(self) -> None:
        self.text = ""
        self.first_ms: int | None = None  # first CONTENT delta (what the user hears)
        self.first_reasoning_ms: int | None = None  # first REASONING delta (vb06)
        self.total_ms = 0
        self.brain = ""
        self.error = ""


def ollama_model() -> str:
    """spaced:0.8b-rel (the s01e release build) when present, else spaced:0.8b-lora."""
    request = urllib.request.Request(f"{OLLAMA_BASE}/api/tags", method="GET")
    with open_url(request, timeout=5.0) as response:
        names = [m.get("name", "") for m in json.load(response).get("models", [])]
    for tag in ("spaced:0.8b-rel", "spaced:0.8b-lora"):
        if tag in names:
            return tag
    raise SystemExit(f"neither spaced:0.8b-rel nor spaced:0.8b-lora is in Ollama: {names}")


def answer_small(model: str, question: str) -> Answer:
    """One streamed Ollama chat reply, the same request shape voxa/ollama.py sends."""
    out = Answer()
    out.brain = "small"
    body = json.dumps(
        {
            "model": model,
            "stream": True,
            "think": False,
            "options": {"num_predict": SMALL_NUM_PREDICT, "temperature": 0.2},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat", data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    started = time.perf_counter()
    try:
        with open_url(request, timeout=180) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    continue
                if line.startswith("data:"):
                    line = line.removeprefix("data:").strip()
                    if not line:
                        continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict) or event.get("error"):
                    continue
                message = event.get("message")
                chunk = message.get("content", "") if isinstance(message, dict) else ""
                if chunk:
                    if out.first_ms is None:
                        out.first_ms = int((time.perf_counter() - started) * 1000)
                    out.text += chunk
    except Exception as exc:  # a failed answer is a wrong answer, not a crash
        out.error = str(exc)
    out.total_ms = int((time.perf_counter() - started) * 1000)
    return out


class BigAnswerer:
    """One cached OpenAI-compatible client for the big brain (Strata on this machine)."""

    def __init__(self) -> None:
        self.client = OpenAICompatibleClient(BIG_BASE, "", "")
        self.model = ""
        try:
            models = self.client.list_models(timeout=5.0)
            self.model = models[0] if models else ""
        except OpenAICompatibleError as exc:
            print(f"big brain /models probe failed: {exc}", flush=True)

    def answer(self, question: str, first_token_s: float, max_think_s: float | None = None) -> Answer:
        out = Answer()
        out.brain = "big"
        started = time.perf_counter()

        def note_reasoning(_text: str) -> None:
            if out.first_reasoning_ms is None:
                out.first_reasoning_ms = int((time.perf_counter() - started) * 1000)

        try:
            chunks = self.client.stream_chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                model=self.model,
                first_token_timeout=first_token_s,
                max_tokens=DEFAULT_MAX_TOKENS,
                thinking=True,  # vb06: production's big brain thinks (rhY 2026-12-02)
                max_think_timeout=max_think_s,
                on_reasoning=note_reasoning,
            )
            for chunk in chunks:
                if chunk:
                    if out.first_ms is None:
                        out.first_ms = int((time.perf_counter() - started) * 1000)
                    out.text += chunk
        except OpenAICompatibleError as exc:
            out.error = str(exc)
        except Exception as exc:
            out.error = str(exc)
        out.total_ms = int((time.perf_counter() - started) * 1000)
        return out


def answer_big(big: BigAnswerer, question: str, first_token_s: float, max_think_s: float | None = None) -> Answer:
    return big.answer(question, first_token_s, max_think_s)


def answer_routed(big: BigAnswerer, small_model: str, question: str) -> Answer:
    """The production path: choose_brain picks, an unhanded wait hands the turn back."""
    if choose_brain(question, tool_hit=False, last_brain=None) == "small":
        return answer_small(small_model, question)
    out = answer_big(big, question, BIG_FIRST_TOKEN_S, BIG_MAX_THINK_S)
    if out.error or not out.text:
        fallback = answer_small(small_model, question)
        fallback.error = f"big unavailable ({out.error[:80]}); fell back to small"
        return fallback
    return out


class BenchHooks:
    """QueryHooks for the bench: collect what a turn says, no GTK, no speech."""

    def __init__(self) -> None:
        self.answer = ""
        self.error = ""
        self.web_queries: list[str] = []
        self.done = threading.Event()
        self.generation = 1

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
        pass

    def status_busy(self, text):
        pass

    def toast(self, text):
        pass

    def assistant_state(self, state, detail):
        pass

    def idle_status(self):
        return "Ready."

    def set_busy(self, sensitive):
        pass

    def show_reply(self, text):
        pass

    def show_answer(self, text):
        self.answer = text

    def append_batch(self, batch, generation, cancel_event):
        pass

    def task_end(self, *args):
        if args and args[0] == "failed":
            self.error = str(args[1]) if len(args) > 1 else "failed"
        self.done.set()

    def assistant_active(self):
        return True

    def reply_finished(self, waiting):
        pass

    def fail_assistant(self, reason):
        self.error = str(reason)
        self.done.set()

    def conversation_active(self):
        return False

    def waiting_for_prompt(self):
        return False

    def speak(self, text):
        pass

    def early_speech_finish(self, spoken, generation):
        return False

    def reset_early_speech(self):
        pass

    def auto_speak_enabled(self):
        return False

    def auto_speak(self):
        pass

    def log_action(self, *args, **kwargs):
        pass

    def cmd_timings(self, when):
        return {}

    def tool_ran(self):
        return False

    def web_enabled(self):
        return True

    def web_mode(self):
        return "auto"

    def web_search_started(self, query, generation, cancel_event):
        self.web_queries.append(query)

    def web_unavailable(self, generation, cancel_event):
        pass

    def ticker_start(self, callback):
        return 1

    def ticker_stop(self, source):
        pass

    def managed_backend(self):
        return False

    def restart_backend(self):
        pass

    def models_refreshed(self):
        pass

    def backend_label(self):
        return "Ollama"

    def chat_model(self):
        return ""

    def tools(self):
        return None

    def browser_step(self, detail, generation, cancel_event):
        pass

    def open_url(self, url, original):
        pass


class TimedSmall:
    """Delegates to the real OllamaClient; marks when the first chunk arrived."""

    def __init__(self, inner, when: list) -> None:
        self.inner = inner
        self.when = when

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None):
        def timed(chunk):
            if self.when[0] is None:
                self.when[0] = time.perf_counter()
            return on_chunk(chunk)

        return self.inner.generate_stream(
            model=model, prompt=prompt, cancel_event=cancel_event, on_chunk=timed, messages=messages
        )


class TimedBig:
    """Delegates to the real BigBrain; marks when the first content chunk arrived."""

    def __init__(self, inner, when: list) -> None:
        self.inner = inner
        self.when = when

    def stream(self, messages):
        for chunk in self.inner.stream(messages):
            if chunk and self.when[0] is None:
                self.when[0] = time.perf_counter()
            yield chunk


class VoxaTurnPath:
    """One question through the real turn path: route -> tool, web lookup,
    choose_brain, the QueryController worker answering with both brains."""

    def __init__(self) -> None:
        self.registry = default_registry()
        self.settings = Settings()

    def answer(self, small_model: str, question: str) -> Answer:
        out = Answer()
        started = time.perf_counter()

        call, _said = intents.route_spoken(question)
        if call is not None and call.tool in VOXA_SAFE_TOOLS:
            try:
                result = self.registry.get(call.tool).handler(dict(call.args))
            except Exception as exc:  # a failed tool falls through to the model, as in production
                result = None
                out.error = f"tool {call.tool}: {exc}"
            if result is not None and result.ok and result.speech:
                out.brain = f"tool:{call.tool}"
                out.text = result.speech
                out.first_ms = int((time.perf_counter() - started) * 1000)
                out.total_ms = out.first_ms
                return out

        hooks = BenchHooks()
        when: list = [None]
        history = ConversationHistory(SYSTEM_PROMPT, 8)
        controller = QueryController(
            backend=lambda: TimedSmall(OllamaClient(OLLAMA_BASE), when),
            ui=hooks,
            history=history,
            big_brain=TimedBig(BigBrain(self.settings), when),
        )
        generation = 1
        history.add_user(question)
        controller.pending_user_generation = generation
        controller.ask(
            model=small_model,
            prompt=question,
            messages=history.messages(),
            heard=question,
            generation=generation,
            cancel_event=threading.Event(),
        )
        if not hooks.done.wait(timeout=180.0):
            out.error = "turn timed out after 180 s"
        if hooks.error:
            out.error = hooks.error
        out.text = hooks.answer
        out.brain = controller.last_brain or "small"
        if when[0] is not None:
            out.first_ms = int((when[0] - started) * 1000)
        out.total_ms = int((time.perf_counter() - started) * 1000)
        return out


def grade(row: dict, text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return all(any(word in lowered for word in group) for group in row["groups"])


def pct(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="small,big,routed")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only (smoke run)")
    parser.add_argument("--fixture", default=str(FIXTURE))
    args = parser.parse_args()

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    with Path(args.fixture).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    small_model = ollama_model()
    print(f"small brain: {small_model} at {OLLAMA_BASE}", flush=True)
    big = BigAnswerer()
    print(f"big brain: {big.model or '?'} at {BIG_BASE}", flush=True)
    voxa_path = VoxaTurnPath() if "voxa" in modes else None
    if voxa_path is not None:
        print("voxa mode: real turn path (route -> tool, web lookup, choose_brain, QueryController)", flush=True)
    print(
        f"router hand-back at {BIG_FIRST_TOKEN_S}s to the first delta of any kind, "
        f"{BIG_MAX_THINK_S}s to the first content delta (Settings.big_brain_max_think_s); "
        f"thinking ON for the big brain; {len(rows)} questions x {len(modes)} modes",
        flush=True,
    )
    for row in rows:
        want = choose_brain(row["text"], tool_hit=False, last_brain=None)
        expect = "small" if row["kind"] == "easy" else "big"
        flag = "ok" if want == expect else "MISMATCH"
        print(f"route {row['id']}: router={want} fixture-expects={expect} {flag}", flush=True)

    for mode in modes:
        correct = 0
        first_ms: list[int] = []
        reasoning_ms: list[int] = []
        for row in rows:
            if mode == "small":
                out = answer_small(small_model, row["text"])
            elif mode == "big":
                out = answer_big(big, row["text"], BIG_PROBE_FIRST_TOKEN_S)
            elif mode == "voxa":
                out = voxa_path.answer(small_model, row["text"])
            else:
                out = answer_routed(big, small_model, row["text"])
            ok = grade(row, out.text)
            correct += ok
            if out.first_ms is not None:
                first_ms.append(out.first_ms)
            if out.first_reasoning_ms is not None:
                reasoning_ms.append(out.first_reasoning_ms)
            print(
                f"answer {mode} {row['id']} brain={out.brain} correct={ok} "
                f"first_ms={out.first_ms} reasoning_first_ms={out.first_reasoning_ms} "
                f"total_ms={out.total_ms} "
                f"err={out.error[:120] if out.error else ''} "
                f"answer={out.text.replace(chr(10), ' ')[:150]}",
                flush=True,
            )
        if not first_ms:
            print(f"{mode} correct: 0/{len(rows)} median_first_ms: 0 p90_first_ms: 0", flush=True)
        else:
            med = int(statistics.median(first_ms))
            p90 = pct(first_ms, 0.9)
            print(
                f"{mode} correct: {correct}/{len(rows)} median_first_ms: {med} p90_first_ms: {p90}",
                flush=True,
            )
        seen = f"{len(reasoning_ms)}/{len(rows)}"
        if reasoning_ms:
            rmed = int(statistics.median(reasoning_ms))
            rp90 = pct(reasoning_ms, 0.9)
            print(
                f"{mode} reasoning_first: seen {seen} median_first_ms: {rmed} p90_first_ms: {rp90}",
                flush=True,
            )
        else:
            print(f"{mode} reasoning_first: seen {seen} median_first_ms: 0 p90_first_ms: 0", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
