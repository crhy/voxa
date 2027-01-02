"""The "Getting Voxa ready" screen: what she is installing right now, and how far it is."""
from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk  # noqa: E402


class SetupDialog(Adw.Dialog):
    def __init__(self) -> None:
        super().__init__(title="Getting Voxa ready", content_width=460)
        self._on_retry = None

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for margin in (box.set_margin_top, box.set_margin_bottom, box.set_margin_start, box.set_margin_end):
            margin(24)
        self.set_child(box)

        title = Gtk.Label(label="Getting Voxa ready", xalign=0)
        title.add_css_class("title-3")
        box.append(title)
        self.headline = Gtk.Label(wrap=True, xalign=0)
        self.headline.add_css_class("heading")
        box.append(self.headline)
        self.progress = Gtk.ProgressBar()
        box.append(self.progress)
        self.detail = Gtk.Label(wrap=True, xalign=0)
        self.detail.add_css_class("dim-label")
        box.append(self.detail)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.END)
        box.append(buttons)
        self.hide_button = Gtk.Button(label="Continue in the background")
        self.hide_button.connect("clicked", lambda *_: self.close())
        buttons.append(self.hide_button)
        self.retry_button = Gtk.Button(label="Try again", visible=False)
        self.retry_button.add_css_class("suggested-action")
        self.retry_button.connect("clicked", lambda *_: self._on_retry and self._on_retry())
        buttons.append(self.retry_button)

        self._pulse = GLib.timeout_add(120, self._tick)
        self._fraction: float | None = None
        self.connect("closed", self._on_closed)

    def show_step(self, headline: str, detail: str = "", fraction: float | None = None) -> None:
        """Say what is happening. Without a fraction the bar moves to and fro."""
        self._on_retry = None
        self.headline.set_text(headline)
        self.detail.set_text(detail)
        self._fraction = fraction
        self.progress.set_visible(True)
        if fraction is not None:
            self.progress.set_fraction(min(1.0, max(0.0, fraction)))
        self.retry_button.set_visible(False)
        self.hide_button.set_label("Continue in the background")

    def show_failure(self, headline: str, detail: str, on_retry) -> None:
        self.show_step(headline, detail, 0.0)
        self._on_retry = on_retry
        self.progress.set_visible(False)
        self.retry_button.set_visible(True)
        self.hide_button.set_label("Close")

    def _tick(self) -> bool:
        if self._fraction is None:
            self.progress.pulse()
        return True

    def _on_closed(self, *_args) -> None:
        if self._pulse:
            GLib.source_remove(self._pulse)
            self._pulse = 0
