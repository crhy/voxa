"""Task vrep1: the "Report a problem" feature - anonymised, previewed, encrypted.

These cover both halves of docs/REPORTS.md: the app side (voxa/report.py builds,
voxa/reportsend.py encrypts and delivers over Nostr/Blossom, the dialog previews
and never sends on its own) and the maintainer side (tools/voxa-reports.py
collects, verifies and decrypts). The relay and Blossom server are in-process
fakes, so no test touches the network; the delivery libraries are the real ones.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import secrets
import socket
import threading
import time
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from voxa import report, report_issue, reportsend

REPO_ROOT = Path(__file__).resolve().parents[1]
COLLECTOR_TOOL = REPO_ROOT / "tools" / "voxa-reports.py"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _load_collector():
    """tools/voxa-reports.py by path, the way every other tool test loads one."""
    spec = importlib.util.spec_from_file_location("voxa_reports_tool", COLLECTOR_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("report.txt", "vrep1 test report")
    return buffer.getvalue()


# --- the anonymiser ---------------------------------------------------------


def test_anonymizer_replaces_home_user_and_host():
    anonymizer = report.Anonymizer(home="/home/rhy", user="rhy", host="devbox")
    text = anonymizer.text("running in /home/rhy/strata-fleet as user rhy on devbox")
    assert text == "running in ~/strata-fleet as user <user> on <host>"


def test_anonymizer_replaces_addresses_keys_and_secret_store_values():
    anonymizer = report.Anonymizer(secret_values=("sk-live-abcdef123456",))
    text = anonymizer.text(
        "from 192.168.1.5 and 2001:db8::1 via aa:bb:cc:dd:ee:ff to someone@example.com "
        "with api_key: sk-live-abcdef123456 and token=hunter2hunter2"
    )
    assert "192.168.1.5" not in text and "2001:db8::1" not in text
    assert "aa:bb:cc:dd:ee:ff" not in text and "someone@example.com" not in text
    assert "sk-live-abcdef123456" not in text and "hunter2hunter2" not in text
    assert "<ip>" in text and "<mac>" in text and "<email>" in text and "<redacted>" in text


# --- the logs ---------------------------------------------------------------


def test_transcripts_are_redacted_by_default_and_kept_only_with_the_box(tmp_path):
    log = tmp_path / "actions.jsonl"
    now = datetime.now()
    record = {"time": now.isoformat(), "heard": "turn the lights on", "speech": "ok done", "ok": True}
    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
    redacted = report.tail_actions_log(log, 30, now=now)
    assert redacted is not None
    assert "<speech: 4 words>" in redacted and "<speech: 2 words>" in redacted
    assert "turn the lights on" not in redacted and "ok done" not in redacted
    kept = report.tail_actions_log(log, 30, now=now, include_transcripts=True)
    assert "turn the lights on" in kept and "ok done" in kept


def test_barge_log_window_keeps_recent_lines_including_past_midnight(tmp_path):
    log = tmp_path / "barge.log"
    log.write_text(
        "11:59:00.100 barge heard speech\n"
        "11:00:00.000 barge old line\n"
        "12:00:00.000 barge now\n",
        encoding="utf-8",
    )
    kept = report.tail_barge_log(log, 30, now=datetime(2026, 12, 19, 12, 0, 0))
    assert kept is not None
    assert "11:59:00.100" in kept and "12:00:00.000" in kept and "11:00:00.000" not in kept
    midnight = tmp_path / "midnight.log"
    midnight.write_text("23:50:00.000 barge late\n23:00:00.000 barge older\n", encoding="utf-8")
    kept = report.tail_barge_log(midnight, 30, now=datetime(2026, 12, 19, 0, 10, 0))
    assert kept is not None
    assert "23:50:00.000" in kept and "23:00:00.000" not in kept


# --- the report files -------------------------------------------------------


def test_system_json_carries_every_task_field():
    facts = report.build_system_facts(
        version="1.2.3",
        commit="abc123",
        flatpak_runtime=None,
        distro="TestOS 1.0",
        kernel="6.x.test",
        cpu_model="Test CPU",
        cpu_cores=8,
        ram_gb=16.0,
        gpus=[{"vendor": "nvidia", "name": "Test GPU", "driver": None, "vram_gb": 8.0}],
        brain={"backend": "test", "model": "m", "loaded": False, "state": "idle"},
        stt={"model": "whisper-test", "device": "cpu"},
        tts_voice="voice",
        echo_mode="voxa",
        audio_devices=[{"name": "sink.test", "sample_spec": "48000Hz", "is_default": True, "kind": "sink"}],
        session_type="x11",
        desktop="TestDE",
    )
    for field in (
        "voxa_version",
        "voxa_commit",
        "flatpak_runtime",
        "distro",
        "kernel",
        "cpu",
        "ram_gb",
        "gpus",
        "brain",
        "stt",
        "tts_voice",
        "echo_cancel_mode",
        "audio_devices",
        "session_type",
        "desktop",
    ):
        assert field in facts, field
    assert facts["cpu"]["cores"] == 8 and facts["voxa_version"] == "1.2.3"


def test_performance_json_shape_and_injectable_idle_sample():
    turns = [{"time": datetime.now().isoformat(), "timings": {"hear_to_reply_ms": 123}}]
    performance = report.build_performance(turns=turns, usage={"cpu_percent": 1.0}, engine_tokens_per_s=42.0)
    assert performance["turns"] == turns and performance["idle_usage"]["cpu_percent"] == 1.0
    assert performance["engine_tokens_per_s"] == 42.0
    samples = []
    usage = report.sample_idle_usage(seconds=999, sleeper=samples.append, reader=lambda: {"cpu_percent": 0.0})
    assert samples == [999] and usage["seconds"] == 999 and usage["start"] == {"cpu_percent": 0.0}


def test_zip_carries_exactly_the_previewed_files():
    files = report.build_report_files(
        code="VXR-TEST-CODE",
        description="what went wrong",
        system_facts={"voxa_version": "1.2.3"},
        performance={"turns": []},
        logs={"barge.log": "12:00:00.000 barge line\n"},
    )
    assert set(files) == {"report.txt", "system.json", "performance.json", "logs/barge.log"}
    zip_bytes = report.zip_report_files(files)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        assert set(archive.namelist()) == set(files)
        for name, content in files.items():
            assert archive.read(name) == content, name


def test_size_cap_trims_the_oldest_logs_first_and_never_the_facts():
    # Incompressible lines: a zip of repetitive lines would already fit under any cap.
    lines = "".join(f"12:00:{i % 60:02d}.000 barge line {i} {secrets.token_hex(16)}\n" for i in range(2000))
    facts = {"voxa_version": "1.2.3"}
    files = report.build_report_files(
        code="VXR-TEST-CODE",
        description="big logs",
        system_facts=facts,
        performance={"turns": []},
        logs={"barge.log": lines},
    )
    capped, trimmed = report.fit_report_to_cap(files, cap=40_000)
    assert trimmed and len(report.zip_report_files(capped)) <= 40_000
    assert capped["system.json"] == files["system.json"]  # the facts are never touched
    assert capped["logs/barge.log"].decode().splitlines()[-1] == lines.splitlines()[-1]  # newest survives


# --- encryption and delivery ------------------------------------------------


def test_encrypt_decrypt_round_trip_with_a_test_key():
    zip_bytes = _tiny_zip()
    ciphertext, blob_key = reportsend.encrypt_report_zip(zip_bytes)
    assert ciphertext != zip_bytes and len(blob_key) == 64
    assert reportsend.decrypt_report_zip(ciphertext, blob_key) == zip_bytes
    with pytest.raises(ValueError):
        reportsend.decrypt_report_zip(ciphertext, bytes(32))  # a wrong key fails the GCM verify


def _fake_publish(captured: list):
    def publish(relays, recipients, content, keys):
        captured.append((list(relays), list(recipients), content, keys))
        return 2

    return publish


def test_every_report_uses_a_fresh_key():
    captured: list = []
    common = dict(
        code="VXR-TEST-CODE",
        description="test",
        recipients=["npub1test"],
        relays=["wss://relay.example"],
        blossom_servers=["http://127.0.0.1:1"],
        upload=lambda server, ciphertext, sha256hex, keys: {"url": f"http://x/{sha256hex}", "sha256": sha256hex},
        publish=_fake_publish(captured),
    )
    reportsend.send_report(_tiny_zip(), **common)
    reportsend.send_report(_tiny_zip(), **common)
    assert len(captured) == 2
    blob_keys = [json.loads(content)["blob_key"] for _, _, content, _ in captured]
    nostr_keys = [keys.public_key() for _, _, _, keys in captured]
    assert blob_keys[0] != blob_keys[1]  # a fresh throwaway symmetric key per report
    assert nostr_keys[0] != nostr_keys[1]  # and a fresh throwaway Nostr keypair too


def test_send_success_needs_two_relays_and_one_blob():
    captured: list = []
    result = reportsend.send_report(
        _tiny_zip(),
        code="VXR-TEST-CODE",
        description="test",
        recipients=["npub1test"],
        relays=["wss://relay.example"],
        blossom_servers=["http://127.0.0.1:1"],
        upload=lambda server, ciphertext, sha256hex, keys: {"url": f"http://x/{sha256hex}", "sha256": sha256hex},
        publish=_fake_publish(captured),
    )
    assert result["success"] and result["relays_accepted"] == 2 and result["blobs_accepted"] == 1
    assert "VXR-TEST-CODE" in result["message"] and "thank you" in result["message"].lower()


def test_send_failure_message_is_plain_and_offers_the_save_fallback():
    result = reportsend.send_report(
        _tiny_zip(),
        code="VXR-TEST-CODE",
        description="test",
        recipients=["npub1test"],
        relays=["wss://relay.example"],
        blossom_servers=["http://127.0.0.1:1"],
        upload=lambda server, ciphertext, sha256hex, keys: {"url": f"http://x/{sha256hex}", "sha256": sha256hex},
        publish=lambda relays, recipients, content, keys: 1,  # only one relay accepted
    )
    assert not result["success"]
    assert "Save report" in result["message"] and "could not be sent" in result["message"]


def test_shipped_state_has_no_recipient_so_send_stays_disabled():
    assert reportsend.load_recipients() == []  # a test key never ships (task prerequisite)
    available, reason = reportsend.send_availability()
    assert not available and reason == reportsend.NO_RECIPIENTS_MESSAGE
    result = reportsend.send_report(_tiny_zip(), code="VXR-TEST-CODE", description="test", recipients=[])
    assert not result["success"] and result["message"] == reportsend.NO_RECIPIENTS_MESSAGE


# --- the full round trip: app -> relays/Blossom -> collector tool -----------


def test_app_to_collector_round_trip_decrypts_back_to_the_same_zip(tmp_path):
    ns = pytest.importorskip("nostr_sdk")
    collector = _load_collector()
    maintainer = ns.Keys.generate()
    keyfile = tmp_path / "key"
    keyfile.write_text(maintainer.secret_key().to_bech32())
    keyfile.chmod(0o600)

    relay_port = _free_port()
    relay_loop = asyncio.new_event_loop()
    relay = ns.LocalRelayBuilder().port(relay_port).addr("127.0.0.1").build()
    threading.Thread(target=relay_loop.run_forever, daemon=True).start()
    asyncio.run_coroutine_threadsafe(relay.run(), relay_loop)
    time.sleep(0.4)
    relay_url = str(asyncio.run_coroutine_threadsafe(relay.url(), relay_loop).result())

    uploads: list[bytes] = []
    blossom_port = _free_port()

    class BlossomHandler(BaseHTTPRequestHandler):
        def do_PUT(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            uploads.append(body)
            sha = hashlib.sha256(body).hexdigest()
            descriptor = json.dumps({"url": f"http://127.0.0.1:{blossom_port}/blob/{sha}", "sha256": sha}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(descriptor)))
            self.end_headers()
            self.wfile.write(descriptor)

        def do_GET(self):
            sha = self.path.rsplit("/", 1)[-1]
            body = uploads and next((b for b in uploads if hashlib.sha256(b).hexdigest() == sha), None)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", blossom_port), BlossomHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        zip_bytes = _tiny_zip()
        code = report.generate_report_code()
        sent = reportsend.send_report(
            zip_bytes,
            code=code,
            description="round trip through the real transports",
            recipients=[maintainer.public_key().to_bech32()],
            relays=[relay_url],
            blossom_servers=[f"http://127.0.0.1:{blossom_port}"],
        )
        assert sent["relays_accepted"] >= 1 and sent["blobs_accepted"] == 1
        time.sleep(0.4)
        out = tmp_path / "collected"
        rc = collector.main(["--key", str(keyfile), "--out", str(out), "--relays", relay_url])
        assert rc == 0
        assert len(uploads) == 1  # exactly one blob was uploaded
        collected = out / code / "report.zip"
        assert collected.exists(), f"collector did not save the report: {sorted(p.name for p in out.iterdir())}"
        assert collected.read_bytes() == zip_bytes  # decrypted back to the very zip that was sent
        assert code in (out / code / "report.txt").read_text()
        # Exactly one DM waited for the maintainer on the relay.
        events = collector.fetch_dms(maintainer, [relay_url])
        assert len(events) == 1
    finally:
        server.shutdown()
        relay.shutdown()


# --- the voice command and the dialog ---------------------------------------


def test_voice_command_routes_to_report_problem_and_the_tool_never_sends():
    from voxa.agent.intents import ROUTED_TOOLS, ToolCall, route
    from voxa.agent.tools import default_registry
    from voxa.agent.tools.help import report_problem

    for phrase in (
        "send a problem report",
        "file a bug report",
        "open an issue report",
        "send a problem report please",
        "create a problem report",
    ):
        assert route(phrase) == ToolCall(tool="report_problem", args={}), phrase
    assert "report_problem" in ROUTED_TOOLS
    assert "report_problem" in set(default_registry().names())
    result = report_problem({})
    assert result.ok and "Nothing has been sent yet" in result.speech


def test_dialog_opens_with_a_full_preview_and_sends_nothing(monkeypatch):
    gi = pytest.importorskip("gi")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from conftest import make_test_application
    from gi.repository import Gtk

    from voxa.ui.report_dialog import PRIVACY_PROMISE, ReportDialog

    def no_send(*args, **kwargs):
        raise AssertionError("the dialog must not send anything on its own")

    monkeypatch.setattr(report_issue, "create_issue", no_send)
    app = make_test_application("io.github.crhy.voxa.vrep1.dialog")
    dialog = ReportDialog(app)
    try:
        assert dialog._send.get_sensitive()
        assert not dialog._transcripts.get_active()
        # The promise is shown verbatim.
        labels = []
        child = dialog.get_child().get_first_child()
        while child is not None:
            if isinstance(child, Gtk.Label):
                labels.append(child.get_label())
            child = child.get_next_sibling()
        assert PRIVACY_PROMISE in labels
        # The preview carries the report code and every file that will be sent.
        buffer = dialog._preview.get_buffer()
        start, end = buffer.get_bounds()
        preview = buffer.get_text(start, end, True)
        assert f"Report code: {dialog._code}" in preview
        for name in ("report.txt", "system.json", "performance.json"):
            assert f"--- {name} ---" in preview, name
        assert preview == dialog._body
        assert "public GitHub issue" in PRIVACY_PROMISE
        alerts = []

        class Alert:
            def __init__(self, **kwargs):
                alerts.append(self)

            def connect(self, _signal, callback, body):
                self.callback = callback
                self.body = body

            def __getattr__(self, _name):
                return lambda *args: None

        import voxa.ui.report_dialog as ui
        monkeypatch.setattr(ui.Adw, "AlertDialog", Alert)
        dialog._on_send()
        dialog._on_send()
        assert len(alerts) == 1
        assert not dialog._send.get_sensitive()
        alerts[0].callback(alerts[0], "cancel", alerts[0].body)
        assert dialog._send.get_sensitive()
        sent = []

        def submit(code, body):
            sent.append((code, body))
            return {"success": True, "message": "published", "url": "https://github.com/crhy/voxa/issues/42"}

        monkeypatch.setattr(report_issue, "create_issue", submit)
        monkeypatch.setattr(ui, "idle", lambda func, *args: func(*args))
        monkeypatch.setattr(ui.threading, "Thread", lambda **kw: type("Immediate", (), {"start": staticmethod(kw["target"])})())
        dialog._on_send()
        alerts[1].callback(alerts[1], "publish", alerts[1].body)
        dialog._on_send()
        assert sent == [(dialog._code, preview)]
        assert not dialog._send.get_sensitive()
    finally:
        dialog.close()
