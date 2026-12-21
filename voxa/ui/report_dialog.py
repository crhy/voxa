"""The "Report a problem" dialog (task vrep1): preview every file, then send or save.

The dialog never sends on its own: the user writes what went wrong, picks the log
window and whether to include what was said, sees a preview of every file exactly
as it will be sent, and only then can press Send (encrypted over Nostr and
Blossom) or Save (the local zip). Send stays disabled, with a plain reason, while
no maintainer recipient is provisioned - the preview and Save paths never need
the delivery libraries.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

from .. import report, reportsend  # noqa: E402
from .glib_idle import idle  # noqa: E402
from .list_factory import string_item_factory  # noqa: E402

#: What the dialog promises, word for word (the task fixes this sentence).
PRIVACY_PROMISE = (
    "Your report is encrypted so only the Voxa developers can read it. "
    "It does not include your name, and nothing is sent unless you press Send."
)


class ReportDialog(Adw.Dialog):
    def __init__(self, app: Any) -> None:
        super().__init__(title="Report a problem", content_width=680, content_height=640)
        self._app = app
        self._code = report.generate_report_code()
        self._anonymizer = report.default_anonymizer()
        self._system_facts = report.default_system_facts(app=app, anonymizer=self._anonymizer)
        self._files: dict[str, bytes] = {}
        self._usage: dict | None = None
        self._sending = False

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        for setter in (box.set_margin_top, box.set_margin_bottom, box.set_margin_start, box.set_margin_end):
            setter(16)
        self.set_child(box)

        promise = Gtk.Label(label=PRIVACY_PROMISE, wrap=True, xalign=0)
        promise.add_css_class("dim-label")
        box.append(promise)

        self._entry = Gtk.Entry(placeholder_text="What went wrong?")
        # The description is part of the snapshot: every edit rebuilds the files,
        # so the preview, the saved zip and the delivery can never disagree.
        self._entry.connect("changed", lambda *_args: self._refresh())
        box.append(self._entry)

        self._window = Adw.ComboRow(title="Logs from the last")
        self._window.set_model(
            Gtk.StringList.new([f"{minutes} minutes" for minutes in report.REPORT_TIME_WINDOWS_MINUTES])
        )
        self._window.set_factory(string_item_factory(wrap=False, width_chars=14))
        self._window.set_selected(1)  # 30 minutes, the task's default
        self._window.connect("notify::selected", lambda *_args: self._refresh())
        box.append(self._window)

        self._transcripts = Gtk.CheckButton(label="Include what was said (helps with hearing problems)")
        self._transcripts.connect("toggled", lambda *_args: self._refresh())
        box.append(self._transcripts)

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
        self._refresh()
        # The 10 s idle sample runs off the main thread; when it lands the preview
        # is rebuilt with it, so the dialog never sits on the GTK thread.
        threading.Thread(target=self._sample_worker, name="report-usage", daemon=True).start()

    def _description(self) -> str:
        return self._entry.get_text().strip() or "(no description given)"

    def _set_status(self, text: str) -> None:
        self._status.set_label(text)

    def _refresh(self) -> None:
        minutes = report.REPORT_TIME_WINDOWS_MINUTES[self._window.get_selected()]
        logs = report.collect_logs(
            minutes=minutes,
            include_transcripts=self._transcripts.get_active(),
            anonymizer=self._anonymizer,
        )
        performance = report.default_performance(usage=self._usage, anonymizer=self._anonymizer)
        files = report.build_report_files(
            code=self._code,
            description=self._description(),
            system_facts=self._system_facts,
            performance=performance,
            logs=logs,
        )
        files, trimmed = report.fit_report_to_cap(files)
        self._files = files
        self._show_preview(trimmed)

    def _show_preview(self, trimmed: bool) -> None:
        parts = [f"Report code: {self._code}"]
        if trimmed:
            if len(report.zip_report_files(self._files)) > report.REPORT_SIZE_CAP_BYTES:
                parts.append(
                    "The report's required files alone are larger than 5 MB, so it could "
                    "not be trimmed under the cap; every log has been dropped."
                )
            else:
                parts.append("The logs were trimmed oldest-first to keep the zip under 5 MB.")
        for name in sorted(self._files):
            parts.append(f"--- {name} ---")
            parts.append(self._files[name].decode("utf-8", "replace"))
        self._preview.get_buffer().set_text("\n".join(parts))

    def _sample_worker(self) -> None:
        try:
            self._usage = report.sample_idle_usage()
        except Exception:  # noqa: BLE001 - no usage sample is still a report
            return
        idle(self._refresh)

    def _on_send(self, *_args) -> None:
        if self._sending:
            return  # one delivery at a time: a second press must not duplicate it
        available, reason = reportsend.send_availability()
        if not available:
            self._set_status(reason)
            return
        zip_bytes = report.zip_report_files(self._files)
        description = self._description()
        self._sending = True
        self._send.set_sensitive(False)
        self._set_status("Sending…")

        def worker() -> None:
            try:
                result = reportsend.send_report(zip_bytes, code=self._code, description=description)
            except Exception as exc:  # noqa: BLE001 - a crashed send is a failure message, not a stuck button
                result = {"success": False, "message": f"The report could not be sent ({exc})."}
            idle(self._on_send_done, result)

        threading.Thread(target=worker, name="report-send", daemon=True).start()

    def _on_send_done(self, result: dict) -> None:
        self._sending = False
        self._set_status(result.get("message", ""))
        if result.get("success"):
            self._send.set_sensitive(False)
        else:
            # A failed delivery keeps Send usable: the user can retry right away.
            available, _reason = reportsend.send_availability()
            self._send.set_sensitive(available)

    def _on_save(self, *_args) -> None:
        folder = report.reports_root() / datetime.now().strftime("%Y%m%d-%H%M%S")
        report.write_report(folder, self._files, report.zip_report_files(self._files))
        self._set_status(f"Report saved to {folder / 'report.zip'}")