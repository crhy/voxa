#!/usr/bin/env python3
"""Measure her first words: question -> first TEXT of a reply, on real brains (task vx11, crhy/voxa#116).

The 20 spoken-style questions of ``tests/data/vx11_questions.txt`` (chit-chat,
short facts, "tell me about X", multi-step) answer in three modes:

    small   the little brain alone (Ollama), as fast as it ever is;
    big     the big brain alone, pluggable per ``--big``:
            local   the OpenAI-compatible server on big_brain_url (Strata here);
            claude  the Anthropic API (needs the keyring key; not run here);
            openai  the OpenAI API   (needs the keyring key; not run here);
            fake    a stand-in for a typical cloud Claude/ChatGPT: its FIRST
                    TOKEN arrives after 0.8 s and it "thinks" for a beat more
                    (--fake-first-token / --fake-think) before content;
    routed  the real Voxa turn path in-process: route -> safe tool, web lookup,
            choose_brain, QueryController streaming the answer to speech.

One line per (question, mode) on stdout as TSV:

    id  kind  question  mode  big  route  first_content_ms  first_spoken_ms
        big_first_content_ms  total_ms  answer_chars  error

first_content_ms  when the first TEXT of an answer reached the ear (never a
                  bridge line: the task measures the wait for the reply, not
                  for a stall line);
first_spoken_ms   when anything was spoken (a bridge line counts) - the old
                  answer's "thinking out loud" budget shows up only here;
route             who answered the routed turn: small, big, tool:<name> or none;
big_first_content_ms  when the BIG brain's first content chunk arrived in the
                  routed turn (empty when it was not asked).

The tool never starts or stops a server. With --big local the numbers are only
trustworthy when nothing else runs on that server (it is the machine's big
brain and everything else's too), so keep those runs short.

    /usr/bin/python3 tools/first_words_bench.py [--questions tests/data/vx11_questions.txt]
        [--modes small,big,routed] [--big local|claude|openai|fake] [--limit N]
        [--ollama URL] [--small-model NAME] [--out FILE]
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
from voxa.agent.bigbrain import BigBrain, BigBrainUnavailable  # noqa: E402
from voxa.agent.tools import default_registry  # noqa: E402
from voxa.config import Settings  # noqa: E402
from voxa.conversation import ConversationHistory  # noqa: E402
from voxa.ollama import OllamaClient, open_url  # noqa: E402
from voxa.query_controller import QueryController  # noqa: E402

QUESTIONS = Path(__file__).resolve().parents[1] / "tests" / "data" / "vx11_questions.txt"
# Tools the routed mode runs for real: exact answers the desktop never touches.
SAFE_TOOLS = {"calculate", "local_weather", "tell_time"}
# The conversation prompt of voxa/window.py, copied so this tool needs no GTK.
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

FIELDS = [
    "id",
    "kind",
    "question",
    "mode",
    "big",
    "route",
    "first_content_ms",
    "first_spoken_ms",
    "big_first_content_ms",
    "total_ms",
    "answer_chars",
    "error",
]


class FakeCloudBigBrain:
    """A typical cloud Claude/ChatGPT: first token ~0.8 s in, a beat of thinking, then text."""

    def __init__(self, first_token_s: float, think_s: float) -> None:
        self.first_token_s = float(first_token_s)
        self.think_s = float(think_s)
        self.calls = 0

    def stream(self, messages):
        self.calls += 1
        time.sleep(self.first_token_s)  # the first token of a cloud answer
        time.sleep(self.think_s)  # reasoning deltas: the request stays alive, nothing speaks
        question = ""
        for message in messages:
            if message.get("role") == "user":
                question = str(message.get("content", ""))
        topic = f" about {question[:48]}" if question else ""
        yield f"That is a good question{topic}. "
        yield (
            "The cloud brain says what it would say out loud here: one short spoken "
            "continuation, streamed after the thinking, never a scratchpad."
        )


def make_big_brain(kind: str, settings: Settings, first_token_s: float, think_s: float):
    """The pluggable big brain of --big: the real client, or the cloud stand-in."""
    if kind == "fake":
        return FakeCloudBigBrain(first_token_s, think_s)
    if kind == "local":
        return BigBrain(settings)
    if kind in {"claude", "openai"}:
        # The provider setting selects the connector; the key comes from the
        # keyring. This tool never reads or prints a key: no key, unavailable rows.
        cloud = Settings()
        cloud.big_brain_provider = kind
        return BigBrain(cloud)
    raise SystemExit(f"--big must be local, claude, openai or fake, not {kind!r}")


def read_questions(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            kind, _, text = line.partition("\t")
            if not text:
                kind, text = "question", kind
            rows.append({"id": len(rows) + 1, "kind": kind, "question": text})
    return rows


def ollama_model(base: str) -> str:
    request = urllib.request.Request(f"{base}/api/tags", method="GET")
    with open_url(request, timeout=5.0) as response:
        names = [m.get("name", "") for m in json.load(response).get("models", [])]
    for tag in ("spaced:0.8b-rel", "spaced:0.8b-lora"):
        if tag in names:
            return tag
    raise SystemExit(f"neither spaced:0.8b-rel nor spaced:0.8b-lora is in Ollama at {base}: {names}")


def answer_small(client: OllamaClient, model: str, question: str) -> dict:
    """One streamed Ollama chat reply through the production client (same request
    shape, keep_alive, and the vx04 GPU/CPU decision); first_content_ms counts
    the first text chunk."""
    started = time.perf_counter()
    out = {"first_content_ms": "", "big_first_content_ms": "", "first_spoken_ms": "", "total_ms": "", "answer_chars": "", "error": ""}
    cancel = threading.Event()

    def on_chunk(chunk: str) -> None:
        if chunk and out["first_content_ms"] == "":
            out["first_content_ms"] = int((time.perf_counter() - started) * 1000)

    text = ""
    try:
        text = client.generate_stream(
            model=model,
            prompt=question,
            cancel_event=cancel,
            on_chunk=on_chunk,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
        )
    except Exception as exc:  # noqa: BLE001 - a failed answer is an error row, not a crash
        out["error"] = str(exc)[:180]
    out["total_ms"] = int((time.perf_counter() - started) * 1000)
    out["answer_chars"] = len(text)
    return out


def answer_big(big, question: str) -> dict:
    """One streamed big-brain answer; first_content_ms counts the first CONTENT chunk."""
    started = time.perf_counter()
    out = {"first_content_ms": "", "big_first_content_ms": "", "first_spoken_ms": "", "total_ms": "", "answer_chars": "", "error": ""}
    try:
        chunks = big.stream([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}])
    except BigBrainUnavailable as exc:
        out["error"] = str(exc)[:180]
        out["total_ms"] = int((time.perf_counter() - started) * 1000)
        return out
    text = ""
    try:
        for chunk in chunks:
            if chunk:
                if out["first_content_ms"] == "":
                    out["first_content_ms"] = int((time.perf_counter() - started) * 1000)
                text += chunk
    except BigBrainUnavailable as exc:
        out["error"] = str(exc)[:180]
    out["total_ms"] = int((time.perf_counter() - started) * 1000)
    out["answer_chars"] = len(text)
    return out


class BenchHooks:
    """QueryHooks for the bench: every spoken thing carries a timestamp, no GTK, no speech."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.spoken_at: list[float] = []
        self.answer = ""
        self.error = ""
        self.done = threading.Event()
        self.generation = 1

    def ms(self, when: float) -> int:
        return int((when - self.started) * 1000)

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
        self.spoken_at.append(time.perf_counter())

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
        self.spoken_at.append(time.perf_counter())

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
        pass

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
    """Delegates to the real OllamaClient; marks when the first text chunk arrived."""

    def __init__(self, inner, when: list) -> None:
        self.inner = inner
        self.when = when

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate_stream(self, *, model, prompt, cancel_event, on_chunk, messages=None):
        def timed(chunk):
            if chunk and self.when[0] is None:
                self.when[0] = time.perf_counter()
            return on_chunk(chunk)

        return self.inner.generate_stream(
            model=model, prompt=prompt, cancel_event=cancel_event, on_chunk=timed, messages=messages
        )


class TimedBig:
    """Delegates to the pluggable big brain; marks when its first content chunk arrived."""

    def __init__(self, inner, when: list) -> None:
        self.inner = inner
        self.when = when

    def stream(self, messages):
        for chunk in self.inner.stream(messages):
            if chunk and self.when[0] is None:
                self.when[0] = time.perf_counter()
            yield chunk


def answer_routed(small_model: str, question: str, client: OllamaClient, big, registry) -> dict:
    """One question through the real Voxa turn path, timed from the inside."""
    started = time.perf_counter()
    out = {
        "first_content_ms": "",
        "big_first_content_ms": "",
        "first_spoken_ms": "",
        "total_ms": "",
        "answer_chars": "",
        "error": "",
        "route": "",
    }

    call, _said = intents.route_spoken(question)
    if call is not None and call.tool in SAFE_TOOLS:
        try:
            result = registry.get(call.tool).handler(dict(call.args))
        except Exception:  # noqa: BLE001 - a failed tool falls through to the model, as in production
            result = None
        if result is not None and result.ok and result.speech:
            out["first_content_ms"] = int((time.perf_counter() - started) * 1000)
            out["first_spoken_ms"] = out["first_content_ms"]
            out["total_ms"] = out["first_content_ms"]
            out["answer_chars"] = len(result.speech)
            out["route"] = f"tool:{call.tool}"
            return out

    hooks = BenchHooks(started)
    small_when: list = [None]
    big_when: list = [None]
    history = ConversationHistory(SYSTEM_PROMPT, 8)
    controller = QueryController(
        backend=lambda: TimedSmall(client, small_when),
        ui=hooks,
        history=history,
        big_brain=TimedBig(big, big_when),
    )
    history.add_user(question)
    controller.pending_user_generation = 1
    controller.ask(
        model=small_model,
        prompt=question,
        messages=history.messages(),
        heard=question,
        generation=1,
        cancel_event=threading.Event(),
    )
    if not hooks.done.wait(timeout=180.0):
        out["error"] = "turn timed out after 180 s"
    if hooks.error:
        out["error"] = hooks.error[:180]
    first_text = min((w for w in (small_when[0], big_when[0]) if w is not None), default=None)
    first_spoken = min(hooks.spoken_at, default=None)
    out["first_content_ms"] = "" if first_text is None else hooks.ms(first_text)
    out["first_spoken_ms"] = "" if first_spoken is None else hooks.ms(first_spoken)
    out["big_first_content_ms"] = "" if big_when[0] is None else hooks.ms(big_when[0])
    out["total_ms"] = int((time.perf_counter() - started) * 1000)
    out["answer_chars"] = len(hooks.answer)
    out["route"] = {
        "big": "big",
        "little": "small",
        None: "none",
        "": "none",
    }.get(controller.last_brain, controller.last_brain)
    return out


def pct(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def med(values: list[int]) -> int:
    return int(statistics.median(values)) if values else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="measure her first words per question and route (vx11)")
    parser.add_argument("--questions", default=str(QUESTIONS))
    parser.add_argument("--modes", default="small,big,routed")
    parser.add_argument("--big", default="fake", choices=("local", "claude", "openai", "fake"))
    parser.add_argument("--fake-first-token", type=float, default=0.8, help="--big fake: first token, seconds")
    parser.add_argument("--fake-think", type=float, default=2.5, help="--big fake: thinking after the first token")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only (smoke run)")
    parser.add_argument("--ollama", default="", help="Ollama base URL (default: Settings.ollama_url)")
    parser.add_argument("--small-model", default="", help="small-brain tag (default: the spaced:0.8b on the server)")
    parser.add_argument("--out", default="", help="write the TSV to this file as well as stdout")
    args = parser.parse_args()

    settings = Settings()
    if args.ollama:
        settings.ollama_url = args.ollama.rstrip("/")
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    rows = read_questions(Path(args.questions))
    if args.limit:
        rows = rows[: args.limit]

    base = settings.ollama_url
    small_model = args.small_model or ollama_model(base)
    client = OllamaClient(base)
    on_gpu = client.small_brain_on_gpu(small_model)
    print(
        f"small brain: {small_model} at {base} on {'the GPU' if on_gpu else 'the CPU (no free VRAM: vx04 decision)'}",
        file=sys.stderr,
        flush=True,
    )
    big = make_big_brain(args.big, settings, args.fake_first_token, args.fake_think)
    if args.big == "local":
        print(
            f"big brain: the OpenAI-compatible server at {settings.big_brain_url} — its numbers are "
            "only clean when nothing else runs on it; keep --big local runs to a smoke",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"{len(rows)} questions x {len(modes)} modes (--big {args.big}: first token {args.fake_first_token}s, "
        f"thinking {args.fake_think}s)",
        file=sys.stderr,
        flush=True,
    )

    registry = default_registry() if "routed" in modes else None
    lines: list[str] = []
    header = "\t".join(FIELDS)
    lines.append(header)
    per_mode: dict[str, dict[str, list]] = {mode: {"content": [], "spoken": []} for mode in modes}
    for mode in modes:
        for row in rows:
            if mode == "small":
                measured = answer_small(client, small_model, row["question"])
                measured["route"] = "small"
            elif mode == "big":
                measured = answer_big(big, row["question"])
                measured["route"] = "big"
            else:
                measured = answer_routed(small_model, row["question"], client, big, registry)
            record = {key: measured.get(key, "") for key in FIELDS}
            record.update({"id": row["id"], "kind": row["kind"], "question": row["question"], "mode": mode, "big": args.big})
            lines.append("\t".join(str(record.get(key, "")) for key in FIELDS))
            for name, value in (("content", measured["first_content_ms"]), ("spoken", measured.get("first_spoken_ms", ""))):
                if value != "":
                    per_mode[mode][name].append(int(value))
            print(
                f"{mode} {row['kind']} #{row['id']}: route={record['route']} "
                f"first_content={measured['first_content_ms']}ms first_spoken={measured.get('first_spoken_ms', '')}ms "
                f"big_first={measured['big_first_content_ms']}ms err={measured['error'][:80]}",
                file=sys.stderr,
                flush=True,
            )
            if args.out:
                Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print("mode\tfirst_content_median_ms\tfirst_content_p90_ms\tfirst_content_max_ms\tfirst_spoken_median_ms", file=sys.stderr)
    for mode in modes:
        content = per_mode[mode]["content"]
        spoken = per_mode[mode]["spoken"]
        print(
            f"{mode}\t{med(content)}\t{pct(content, 0.9) if content else 0}\t{max(content) if content else 0}\t{med(spoken)}",
            file=sys.stderr,
            flush=True,
        )
    print("DONE", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
