"""vfix6: five failures from rhY's real-use action log, reproduced then fixed.

1. "Tell me about rhymusic.com" -> "That doesn't look like a web address." A bare
   domain IS a web address; the spoken "rhymusic dot com" form too; a file name
   ("notes.txt") never is one.
2. "Read the document back to me" -> "missing required argument ... name". With no
   name, doc_extract reads the document in the focused window or the last file Voxa
   opened; only when there is none does it say so plainly.
3. "go back to my original voice" -> "I don't know that character." The
   original/default/normal/usual voice is the default character (Grace).
4. "Set, mate 5, interesting facts, the ocean" -> a 7-step plan. A muddled
   utterance is a question, not a plan; a plan over the step limit runs its first
   steps and says what was left instead of failing outright.
5. Ollama HTTP 500 "llama-server process has terminated". Voxa owns her engine: on
   a dead/500 answer with nothing streamed yet, restart the engine she owns once,
   retry once, and if it still fails say plainly that her brain restarted/failed.
"""

from __future__ import annotations

import http.server
import json
import subprocess
import threading

from test_query_controller import FakeHooks, _wait_for, ask, make_controller

from voxa.agent.intents import ToolCall, route
from voxa.agent.planner import looks_like_command, parse_plan, run_plan
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, ToolRegistry
from voxa.agent.result import ToolResult
from voxa.agent.tools import default_registry, filemanage
from voxa.agent.tools import extract as extract_tool
from voxa.agent.tools import windows as window_tools
from voxa.agent.tools.browser import normalize_url
from voxa.conversation import ConversationHistory
from voxa.ollama import OllamaClient
from voxa.ui import avatars

# ---------------------------------------------------------------- bug 1: web addresses


def test_a_bare_domain_is_a_web_address() -> None:
    assert normalize_url("rhymusic.com") == "https://rhymusic.com"
    assert route("tell me about rhymusic.com") == ToolCall("summarize_site", {"url": "rhymusic.com"})


def test_a_spoken_dot_address_is_a_web_address() -> None:
    assert normalize_url("rhymusic dot com") == "https://rhymusic.com"
    assert route("tell me about rhymusic dot com") == ToolCall("summarize_site", {"url": "rhymusic.com"})


def test_file_names_are_never_treated_as_sites() -> None:
    assert normalize_url("notes.txt") is None
    assert normalize_url("invoice.pdf") is None
    assert normalize_url("photo.jpg") is None


# ---------------------------------------------------------------- bug 2: read the document


def test_doc_extract_without_a_name_reads_the_focused_document(monkeypatch) -> None:
    monkeypatch.setattr(extract_tool, "_locate", lambda name: "/home/u/Documents/invoice.odt")
    monkeypatch.setattr(extract_tool, "_read_text", lambda path: "Invoice 2026-01-05 total $5.")
    monkeypatch.setattr(extract_tool, "ask_model", None)
    monkeypatch.setattr(
        "voxa.agent.ui.active_window_title", lambda runner=None: "invoice.odt - LibreOffice Writer"
    )
    result = default_registry().call("doc_extract", {})
    assert result.ok, result.speech


def test_doc_extract_without_a_name_uses_the_last_file_voxa_opened(tmp_path, monkeypatch) -> None:
    document = tmp_path / "lease.txt"
    document.write_text("Lease renewed 2026-02-01 for $900.", encoding="utf-8")
    monkeypatch.setattr(extract_tool, "_read_text", lambda path: "Lease renewed 2026-02-01 for $900.")
    monkeypatch.setattr(extract_tool, "ask_model", None)
    monkeypatch.setattr("voxa.agent.ui.active_window_title", lambda runner=None: "Voxa")
    monkeypatch.setattr(filemanage, "OPENED_FILES", [str(document)])
    result = default_registry().call("doc_extract", {})
    assert result.ok, result.speech


def test_doc_extract_without_a_document_says_so_plainly(monkeypatch) -> None:
    monkeypatch.setattr("voxa.agent.ui.active_window_title", lambda runner=None: "")
    monkeypatch.setattr(filemanage, "OPENED_FILES", [])
    result = default_registry().call("doc_extract", {})
    assert not result.ok
    assert "document" in result.speech


def test_open_file_remembers_what_was_opened(monkeypatch) -> None:
    opened: list[list[str]] = []

    def fake_run(command, stdin=None, check=True):
        opened.append(list(command))
        return subprocess.CompletedProcess(command, 0, "lease.odt\n", "")

    monkeypatch.setattr(filemanage, "_folder", lambda spoken: "/home/u/Documents")
    monkeypatch.setattr(filemanage, "_names", lambda folder: ["lease.odt", "lease.pdf"])
    monkeypatch.setattr(filemanage, "_run", fake_run)
    monkeypatch.setattr(filemanage, "OPENED_FILES", [])
    result = filemanage.open_file({"name": "lease", "folder": "documents"})
    assert result.ok, result.speech
    assert filemanage.OPENED_FILES == ["/home/u/Documents/lease.odt"]
    assert ["gio", "open", "/home/u/Documents/lease.odt"] in opened


# ---------------------------------------------------------------- bug 3: the original voice


def test_original_voice_means_the_default_character() -> None:
    grace = avatars.default_avatar().id
    for phrase in ("original voice", "the default voice", "my usual voice", "back to my normal voice"):
        assert avatars.find_character(phrase) == grace
    assert avatars.is_default_voice_name("jack") is False
    assert avatars.is_default_voice_name("") is False


def test_going_back_to_the_original_voice_routes_to_change_character() -> None:
    for phrase in ("go back to my original voice", "change to the default voice"):
        assert route(phrase) == ToolCall("change_character", {"name": "original voice"})


def test_the_character_switch_actually_switches(monkeypatch) -> None:
    chosen: list[str] = []
    monkeypatch.setattr(window_tools, "ON_CHARACTER", chosen.append)
    result = default_registry().call("change_character", {"name": "original voice"})
    assert result.ok, result.speech
    assert chosen == [avatars.default_avatar().id]
    assert "usual voice" in result.speech


# ---------------------------------------------------------------- bug 4: muddled plans


def test_a_muddled_utterance_is_a_question_not_a_plan() -> None:
    assert looks_like_command("Set, mate 5, interesting facts, the ocean") is False
    assert looks_like_command("set a timer for five minutes") is True
    assert looks_like_command("open gmail, then send it") is True
    assert looks_like_command("copy the text, paste it, then save it") is True
    assert looks_like_command("read the document back to me") is True


def test_a_plan_over_the_limit_runs_its_first_steps_and_says_what_was_left() -> None:
    calls: list[dict] = []

    def noop(args: dict) -> ToolResult:
        calls.append(dict(args))
        return ToolResult.success("")

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="noop",
            description="Harmless no-op step used to check plan truncation.",
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=noop,
        )
    )
    steps = ", ".join('{"tool": "noop", "args": {}}' for _ in range(7))
    plan = parse_plan(f'{{"steps": [{steps}], "say": "Done."}}', registry)
    assert len(plan.steps) == 6
    assert plan.cut_steps == 1
    sentence = run_plan(plan, registry, pause_seconds=0.0, sleep=lambda seconds: None)
    assert len(calls) == 6
    assert sentence.startswith("Done.")
    assert "left out" in sentence


# ---------------------------------------------------------------- bug 5: the dead engine


class _FakeOllamaHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args) -> None:
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/ps":
            self._send_json(200, {"models": [{"name": self.server.model_name}]})
        elif self.path == "/api/tags":
            self._send_json(200, {"models": []})
        else:
            self._send_json(200, {})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        server = self.server
        server.chat_calls += 1
        dead = server.fail_forever or (server.die_once and server.chat_calls == 1)
        if dead:
            self._send_json(500, {"error": "llama-server process has terminated"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        self.wfile.write(json.dumps({"message": {"content": "brain "}, "done": False}).encode("utf-8") + b"\n")
        self.wfile.write(json.dumps({"message": {"content": "is back."}, "done": True}).encode("utf-8") + b"\n")


class _FakeOllama(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, die_once: bool = False, fail_forever: bool = False) -> None:
        super().__init__(("127.0.0.1", 0), _FakeOllamaHandler)
        self.die_once = die_once
        self.fail_forever = fail_forever
        self.chat_calls = 0
        self.model_name = "m"

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


def _drive(server: _FakeOllama, hooks: FakeHooks):
    client = OllamaClient(base_url=server.base_url, timeout=2.0, small_brain_on_gpu=True)
    controller = make_controller(hooks, client, history=ConversationHistory("system", 8))
    ask(controller, hooks)


def test_a_dead_engine_is_restarted_once_and_the_request_asked_again() -> None:
    server = _FakeOllama(die_once=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        hooks = FakeHooks(generation=1)
        hooks.managed = True
        hooks.conversation = True
        _drive(server, hooks)
        assert _wait_for(lambda: ("task_end", "done") in hooks.calls)
        assert ("answer", "brain is back.") in hooks.calls
        assert hooks.restarted == 1
        assert server.chat_calls == 2
        assert any("restarting" in call[1] for call in hooks.calls if call[0] == "speak")
    finally:
        server.stop()


def test_an_engine_that_stays_dead_says_it_was_restarted_and_failed() -> None:
    server = _FakeOllama(fail_forever=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        hooks = FakeHooks(generation=1)
        hooks.managed = True
        hooks.conversation = True
        _drive(server, hooks)
        assert _wait_for(lambda: any(c[0] == "task_end" and c[1] == "failed" for c in hooks.calls))
        assert hooks.restarted == 1
        assert server.chat_calls == 2
        assert any(
            "restarted my brain and it still could not answer" in call[1]
            for call in hooks.calls
            if call[0] == "speak"
        )
    finally:
        server.stop()


def test_a_backend_voxa_does_not_own_is_not_restarted() -> None:
    server = _FakeOllama(die_once=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        hooks = FakeHooks(generation=1)
        hooks.managed = False
        hooks.conversation = True
        _drive(server, hooks)
        assert _wait_for(lambda: any(c[0] == "task_end" and c[1] == "failed" for c in hooks.calls))
        assert hooks.restarted == 0
        assert server.chat_calls == 1
        assert any("try saying that again" in call[1] for call in hooks.calls if call[0] == "speak")
    finally:
        server.stop()