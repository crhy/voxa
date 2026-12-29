"""The first-boot welcome dialog: greet once, offer the one missing piece."""
from __future__ import annotations

import gi

gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gtk  # noqa: E402

from .. import miclevel, welcome  # noqa: E402


class WelcomeDialog(Adw.Dialog):
    def __init__(self, name: str, step: str, on_primary, on_tutorial=None):
        super().__init__(title="Welcome to Voxa", content_width=460)
        self.on_primary = on_primary
        self.on_tutorial = on_tutorial
        self.mic_level = miclevel.METER_FLOOR_DBFS

        headline, explanation, primary_label = welcome.step_text(step)
        if step == "mic":
            headline, explanation, primary_label = welcome.mic_texts()

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        for margin in (box.set_margin_top, box.set_margin_bottom, box.set_margin_start, box.set_margin_end):
            margin(24)
        self.set_child(box)

        greet_label = Gtk.Label(label=welcome.greeting(name), wrap=True, xalign=0)
        greet_label.add_css_class("title-3")
        box.append(greet_label)

        self.headline = Gtk.Label(label=headline)
        self.headline.add_css_class("heading")
        box.append(self.headline)

        self.explanation = Gtk.Label(label=explanation, wrap=True, xalign=0)
        box.append(self.explanation)

        self.mic_area = None
        self.mic_status = None
        if step == "mic":
            self.mic_area = Gtk.DrawingArea()
            self.mic_area.set_draw_func(self._draw_mic_meter)
            self.mic_area.set_size_request(-1, 16)
            box.append(self.mic_area)
            self.mic_status = Gtk.Label(label=welcome.MIC_LISTENING, wrap=True, xalign=0)
            self.mic_status.add_css_class("dim-label")
            box.append(self.mic_status)

        tips = Gtk.Label(label=welcome.how_to(), wrap=True, xalign=0)
        tips.add_css_class("dim-label")
        if step in ("ready", "mic"):
            tips.set_visible(False)
        box.append(tips)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, halign=Gtk.Align.END)
        box.append(buttons)

        self.tutorial_button = None
        if welcome.TUTORIAL_URL and on_tutorial is not None:
            self.tutorial_button = Gtk.Button(label="Watch the tutorial")
            self.tutorial_button.connect("clicked", lambda *_: on_tutorial())
            buttons.append(self.tutorial_button)

        if step != "mic":
            self.later_button = Gtk.Button(label="Later")
            self.later_button.connect("clicked", lambda *_: self.close())
            buttons.append(self.later_button)

        self.primary_button = Gtk.Button(label=primary_label)
        self.primary_button.add_css_class("suggested-action")
        self.primary_button.connect(
            "clicked",
            lambda *_: (self.close(), on_primary(step)),
        )
        buttons.append(self.primary_button)

    def mic_show_level(self, dbfs: float) -> None:
        """Feed the welcome meter one measured level (dBFS) and redraw it."""
        self.mic_level = dbfs
        if self.mic_area is not None:
            self.mic_area.queue_draw()

    def mic_set_status(self, text: str) -> None:
        if self.mic_status is not None:
            self.mic_status.set_text(text)

    def _draw_mic_meter(self, area, cr, width: int, height: int) -> None:
        """The segmented meter from miclevel's own numbers (crhy/spaced#498), drawn
        with the theme's zone colours so it stays readable in light and dark."""
        if width <= 0 or height <= 0:
            return
        floor = miclevel.METER_FLOOR_DBFS
        span = miclevel.FULL_SCALE_DBFS - floor

        def x_of(dbfs: float) -> float:
            clamped = min(max(dbfs, floor), miclevel.FULL_SCALE_DBFS)
            return (clamped - floor) / span * width

        greens, yellows, reds = (0.16, 0.78, 0.42), (0.83, 0.66, 0.13), (0.78, 0.26, 0.26)
        zones = (
            (greens, floor, miclevel.GREEN_ZONE_DBFS),
            (yellows, miclevel.GREEN_ZONE_DBFS, miclevel.RED_ZONE_DBFS),
            (reds, miclevel.RED_ZONE_DBFS, miclevel.FULL_SCALE_DBFS),
        )
        for color, low, high in zones:
            cr.set_source_rgba(color[0], color[1], color[2], 0.30)
            cr.rectangle(x_of(low), 0.0, x_of(high) - x_of(low), float(height))
            cr.fill()
        color = miclevel.zone_for_dbfs(self.mic_level)
        fill = {"green": greens, "yellow": yellows, "red": reds}[color]
        cr.set_source_rgba(fill[0], fill[1], fill[2], 1.0)
        cr.rectangle(0.0, 0.0, x_of(self.mic_level), float(height))
        cr.fill()