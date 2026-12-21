"""Task vrel30 (crhy/voxa#197, Astra's rc1 review): the four reporting fixes.

Finding 5: fit_report_to_cap must keep the newest suffix that fits, always make
progress, and be honest when the cap is unreachable. Finding 6: the dialog's
preview, saved files, zip and delivered description must be one snapshot.
Finding 7: the report configuration files must ship in the built wheel.
Finding 8: a failed delivery must restore Send without duplicate in-flight
requests, and Save stays usable throughout.
"""

from __future__ import annotations

import io
import json
import secrets
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from voxa import report, reportsend

REPO_ROOT = Path(__file__).resolve().parents[1]


def _incompressible_lines(count: int) -> list[str]:
    # Random tails: a zip of repetitive lines would already fit under any cap.
    return [f"12:00:{i % 60:02d}.000 line {i} {secrets.token_hex(16)}\n" for i in range(count)]


def _report_files(logs: dict[str, str], description: str = "test report") -> dict[str, bytes]:
    return report.build_report_files(
        code="VXR-TEST-CODE",
        description=description,
        system_facts={"voxa_version": "1.2.3"},
        performance={"turns": []},
        logs=logs,
    )


# --- finding 5: log trimming ---------------------------------------------------


def test_slight_overage_keeps_the_newest_suffix_not_the_oldest_remainder():
    # The review's reproduction: 100 incompressible lines with a cap near 90% of
    # the zip's size kept only 11 lines, because the retained count was used as
    # the slice start. The fix keeps the newest ~90% and still fits under the cap.
    lines = _incompressible_lines(100)
    files = _report_files({"barge.log": "".join(lines)})
    cap = int(len(report.zip_report_files(files)) * 0.9)
    capped, trimmed = report.fit_report_to_cap(files, cap=cap)
    assert trimmed
    assert len(report.zip_report_files(capped)) <= cap
    kept = capped["logs/barge.log"].decode().splitlines()
    assert len(kept) >= 75, f"the newest suffix should survive, kept only {len(kept)} lines"
    assert kept[-1] == lines[-1].rstrip("\n")  # the newest line is always kept
    assert lines[0].rstrip("\n") not in capped["logs/barge.log"].decode()  # the oldest went first
    assert capped["system.json"] == files["system.json"]  # the facts are never touched


def test_one_oversized_line_does_not_stall_the_trimming():
    # The review's second symptom: a single line stayed at 233 bytes against a
    # 209-byte cap while returning trimmed=True - no progress, no fit. Line-granular
    # trimming drops the whole log; the required files stay and the zip must then
    # fit (the cap here is exactly the required files' zip).
    big = "x" * 4000 + "\n"
    base = _report_files({})
    cap = len(report.zip_report_files(base))
    files = _report_files({"barge.log": big})
    assert len(report.zip_report_files(files)) > cap
    capped, trimmed = report.fit_report_to_cap(files, cap=cap)
    assert trimmed
    assert "logs/barge.log" not in capped  # one line that alone is over the cap goes whole
    assert capped == base  # everything else is intact, byte for byte
    assert len(report.zip_report_files(capped)) <= cap


def test_multiple_logs_are_each_trimmed_newest_first():
    lines_a = _incompressible_lines(60)
    lines_b = _incompressible_lines(40)
    files = _report_files({"a.log": "".join(lines_a), "b.log": "".join(lines_b)})
    cap = int(len(report.zip_report_files(files)) * 0.8)
    capped, trimmed = report.fit_report_to_cap(files, cap=cap)
    assert trimmed
    assert len(report.zip_report_files(capped)) <= cap
    for name, original in (("logs/a.log", lines_a), ("logs/b.log", lines_b)):
        kept = capped[name].decode().splitlines()
        assert 0 < len(kept) < len(original), name
        assert kept[-1] == original[-1].rstrip("\n"), name  # the newest line of each log survives
        assert kept[0] != original[0].rstrip("\n"), name  # and the oldest went first


def test_impossible_cap_keeps_the_required_files_and_reports_honestly():
    # When the required non-log files alone are over the cap, every log is dropped,
    # the required files stay untouched, and the result is honestly still over.
    files = _report_files({"barge.log": "".join(_incompressible_lines(50))})
    capped, trimmed = report.fit_report_to_cap(files, cap=1)
    assert trimmed
    assert set(capped) == {"report.txt", "system.json", "performance.json"}
    for name in ("report.txt", "system.json", "performance.json"):
        assert capped[name] == files[name], name
    assert len(report.zip_report_files(capped)) > 1  # the cap was unreachable: say so via the zip


def test_preview_explains_when_the_required_files_alone_exceed_the_cap(monkeypatch):
    pytest.importorskip("gi")
    from conftest import make_test_application

    from voxa.ui.report_dialog import ReportDialog

    monkeypatch.setattr(report, "sample_idle_usage", lambda: {"seconds": 0, "start": {}, "end": {}})
    app = make_test_application("io.github.crhy.voxa.vrel30.dialog-impossible")
    dialog = ReportDialog(app)
    try:
        monkeypatch.setattr(report, "REPORT_SIZE_CAP_BYTES", 100)
        dialog._files = {"report.txt": secrets.token_hex(5000).encode()}  # incompressible
        dialog._show_preview(trimmed=True)
        start, end = dialog._preview.get_buffer().get_bounds()
        preview = dialog._preview.get_buffer().get_text(start, end, True)
        assert "5 MB" in preview and "could not be" in preview.lower()
        assert "trimmed oldest-first to keep" not in preview  # not the ordinary message
    finally:
        dialog.close()


# --- findings 6 and 8: the dialog's snapshot and Send recovery -----------------


def _build_test_dialog(monkeypatch, app_id: str):
    """A ReportDialog whose idle sample lands instantly and whose GLib idle hops
    are captured, so the tests drive the refreshes and callbacks on the test thread."""
    pytest.importorskip("gi")
    from conftest import make_test_application

    import voxa.ui.report_dialog as dialog_module
    from voxa.ui.report_dialog import ReportDialog

    monkeypatch.setattr(report, "sample_idle_usage", lambda: {"seconds": 0, "start": {}, "end": {}})
    pending: list[tuple] = []
    monkeypatch.setattr(dialog_module, "idle", lambda callback, *args: pending.append((callback, args)))
    app = make_test_application(app_id)
    return ReportDialog(app), pending


def _drain_idle(pending: list[tuple], expect: int = 1) -> None:
    deadline = time.time() + 10.0
    while len(pending) < expect:
        if time.time() > deadline:
            raise AssertionError("the dialog's idle callback never landed")
        time.sleep(0.02)
    callback, args = pending.pop(0)
    callback(*args)


def _find_button(widget, label: str):
    from gi.repository import Gtk

    if isinstance(widget, Gtk.Button) and widget.get_label() == label:
        return widget
    child = widget.get_first_child()
    while child is not None:
        found = _find_button(child, label)
        if found is not None:
            return found
        child = child.get_next_sibling()
    return None


def test_description_edited_after_sampling_reaches_preview_saved_zip_and_delivery(monkeypatch):
    monkeypatch.setattr(reportsend, "send_availability", lambda recipients=None: (True, ""))
    sent: list[tuple[bytes, str]] = []

    def fake_send(zip_bytes, *, code, description, **kwargs):
        sent.append((zip_bytes, description))
        return {"success": True, "message": "sent"}

    monkeypatch.setattr(reportsend, "send_report", fake_send)
    dialog, pending = _build_test_dialog(monkeypatch, "io.github.crhy.voxa.vrel30.dialog-desc")
    try:
        _drain_idle(pending)  # the idle sample has landed; now edit ONLY the description
        dialog._entry.set_text("the window froze after the update")

        start, end = dialog._preview.get_buffer().get_bounds()
        preview = dialog._preview.get_buffer().get_text(start, end, True)
        assert "the window froze after the update" in preview  # the preview is current

        report_text = dialog._files["report.txt"].decode()
        assert "the window froze after the update" in report_text  # the cached files are current

        root = report.reports_root()
        before = set(root.iterdir()) if root.exists() else set()
        dialog._on_save()  # the saved folder carries the same snapshot
        added = set(root.iterdir()) - before
        assert len(added) == 1
        saved = added.pop()
        assert "the window froze after the update" in (saved / "report.txt").read_text()
        with zipfile.ZipFile(io.BytesIO((saved / "report.zip").read_bytes())) as archive:
            assert b"the window froze after the update" in archive.read("report.txt")

        dialog._on_send()  # delivery carries the same snapshot too
        _drain_idle(pending)
        assert len(sent) == 1
        zip_bytes, description = sent[0]
        assert description == "the window froze after the update"
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            assert b"the window froze after the update" in archive.read("report.txt")
    finally:
        dialog.close()


def test_failed_delivery_restores_send_without_duplicate_inflight_requests(monkeypatch):
    monkeypatch.setattr(reportsend, "send_availability", lambda recipients=None: (True, ""))
    calls: list[bytes] = []
    first_in_flight = threading.Event()

    def fake_send(zip_bytes, *, code, description, **kwargs):
        calls.append(zip_bytes)
        if len(calls) == 1:
            assert first_in_flight.wait(10), "the test never released the first delivery"
            return {"success": False, "message": "the report could not be sent"}
        return {"success": True, "message": "sent - thank you"}

    monkeypatch.setattr(reportsend, "send_report", fake_send)
    dialog, pending = _build_test_dialog(monkeypatch, "io.github.crhy.voxa.vrel30.dialog-send")
    try:
        _drain_idle(pending)  # let the idle sample land before the first send
        save_button = _find_button(dialog.get_child(), "Save report")
        assert save_button is not None and save_button.get_sensitive()

        dialog._on_send()
        assert not dialog._send.get_sensitive()  # disabled while the delivery is in flight
        dialog._on_send()  # a second press must not dispatch a duplicate request
        assert len(calls) == 1
        assert not pending

        first_in_flight.set()
        _drain_idle(pending)  # the failed delivery lands
        assert "could not be sent" in dialog._status.get_label()
        assert dialog._send.get_sensitive()  # retry is restored after a failure
        assert save_button.get_sensitive()  # Save was usable throughout

        dialog._on_send()  # and the retry now succeeds
        _drain_idle(pending)
        assert len(calls) == 2
        assert not dialog._send.get_sensitive()  # after success Send stays done
    finally:
        dialog.close()


# --- finding 7: the built wheel carries the report configuration ---------------


def test_report_config_files_ship_in_the_built_wheel():
    wheel_dir = REPO_ROOT / "build-dir" / "vrel30-wheel"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wheel_dir), "."],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-800:]
    wheels = sorted(wheel_dir.glob("voxa-*.whl"))
    assert wheels, "pip wheel produced no wheel"
    try:
        with zipfile.ZipFile(wheels[-1]) as archive:
            names = set(archive.namelist())
            assert "voxa/data/report_servers.json" in names
            assert "voxa/data/report_recipients.json" in names
            servers = json.loads(archive.read("voxa/data/report_servers.json"))
            recipients = json.loads(archive.read("voxa/data/report_recipients.json"))
        assert servers["relays"] and servers["blossom"]  # configured and parseable
        assert recipients["recipients"] == []  # the intentional disabled state ships as-is
    finally:
        for wheel in wheels:
            wheel.unlink()