"""The setup check's report dialog: preview every file, then Send or Save.

The check's own subprocess has already written the report folder; this dialog
only reads it back and shows it, so what the user reviews is byte for byte what
gets sent. Send and Save reuse vrep1's delivery and write path; Send stays
disabled with a plain reason when the delivery libraries or recipients are not
there (the Flatpak VoxaTest ships them, but the dialog never assumes).
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

from voxa import report as voxa_report  # noqa: E402
from voxa import reportsend  # noqa: E402
from voxa.ui.report_dialog import PRIVACY_PROMISE  # noqa: E402


def _read_files(folder: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "report.zip":
            files[str(path.relative_to(folder))] = path.read_bytes()
    return files


class CheckReportDialog(Adw.Dialog):
    """Preview, Send or Save one written setup-check report folder."""

    def __init__(self, folder: Path) -> None:
        super().__init__(title="Setup check report", content_width=680, content_height=640)
        self._folder = Path(folder)
        self._files = _read_files(self._folder)
        report_text = self._files.get("report.txt", b"").decode("utf-8", "replace")
        self._code = report_text.splitlines()[0].split()[-1] if report_text else ""
        self._description = report_text

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        for setter in (box.set_margin_top, box.set_margin_bottom, box.set_margin_start, box.set_margin_end):
            setter(16)
        self.set_child(box)

        promise = Gtk.Label(label=PRIVACY_PROMISE, wrap=True, xalign=0)
        promise.add_css_class("dim-label")
        box.append(promise)

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        self._preview = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        self._preview.set_wrap_mode(Gtk.WrapMode.CHAR)
        scroller.set_child(self._preview)
        box.append(scroller)

        self._status = Gtk.Label(label="", wrap=True, xalign=0)
        self._status.add_css_class("dim-label")
        box.append(self._status)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.set_halign(Gtk.Align.END)
        close_button = Gtk.Button(label="Close")
        close_button.connect("clicked", lambda *_args: self.close())
        buttons.append(close_button)
        save_button = Gtk.Button(label="Save report")
        save_button.connect("clicked", self._on_save)
        buttons.append(save_button)
        self._send = Gtk.Button(label="Send report")
        self._send.add_css_class("suggested-action")
        self._send.connect("clicked", self._on_send)
        buttons.append(self._send)
        box.append(buttons)

        available, reason = reportsend.send_availability()
        self._send.set_sensitive(available)
        if not available:
            self._set_status(reason)
        self._show_preview()

    def _set_status(self, text: str) -> None:
        self._status.set_label(text)

    def _show_preview(self) -> None:
        parts = [f"Report code: {self._code}"] if self._code else []
        for name in sorted(self._files):
            parts.append(f"--- {name} ---")
            parts.append(self._files[name].decode("utf-8", "replace"))
        self._preview.get_buffer().set_text("\n".join(parts))

    def _zip_bytes(self) -> bytes:
        zip_path = self._folder / "report.zip"
        if zip_path.exists():
            return zip_path.read_bytes()
        return voxa_report.zip_report_files(self._files)

    def _on_send(self, *_args) -> None:
        available, reason = reportsend.send_availability()
        if not available:
            self._set_status(reason)
            return
        zip_bytes = self._zip_bytes()
        self._send.set_sensitive(False)
        self._set_status("Sending…")

        def worker() -> None:
            result = reportsend.send_report(zip_bytes, code=self._code, description=self._description)
            from voxa.ui.glib_idle import idle

            idle(self._on_send_done, result)

        threading.Thread(target=worker, name="check-report-send", daemon=True).start()

    def _on_send_done(self, result: dict) -> None:
        self._set_status(result.get("message", ""))
        if result.get("success"):
            self._send.set_sensitive(False)

    def _on_save(self, *_args) -> None:
        folder = voxa_report.reports_root() / datetime.now().strftime("%Y%m%d-%H%M%S")
        voxa_report.write_report(folder, self._files, self._zip_bytes())
        self._set_status(f"Report saved to {folder / 'report.zip'}")