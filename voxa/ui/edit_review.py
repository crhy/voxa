"""An edit Voxa did not apply: read it, copy it or throw it away (issue #189)."""

from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

from . import clipboard  # noqa: E402


class EditReview(Adw.Dialog):
    """Shown inside Voxa's own window, so it takes the focus from nothing else."""

    def __init__(self, text: str) -> None:
        super().__init__(title="Edited text", content_width=560, content_height=420)
        self.text = text
        view = Gtk.TextView(
            editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR,
            top_margin=8, bottom_margin=8, left_margin=8, right_margin=8,
        )
        view.get_buffer().set_text(text)
        scroller = Gtk.ScrolledWindow(child=view, vexpand=True)
        scroller.add_css_class("card")
        self.copy_button = Gtk.Button(label="Copy")
        self.copy_button.add_css_class("suggested-action")
        self.copy_button.connect("clicked", self._on_copy)
        self.discard_button = Gtk.Button(label="Discard")
        self.discard_button.connect("clicked", lambda _button: self.close())
        buttons = Gtk.Box(spacing=8, halign=Gtk.Align.END)
        buttons.append(self.discard_button)
        buttons.append(self.copy_button)
        note = Gtk.Label(label="This was not put into your document.", wrap=True, xalign=0)
        note.add_css_class("dim-label")
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL, spacing=10,
            margin_top=16, margin_bottom=16, margin_start=16, margin_end=16,
        )
        for child in (note, scroller, buttons):
            box.append(child)
        self.set_child(box)

    def _on_copy(self, _button: Gtk.Button) -> None:
        clipboard.write_text(self.text)
        self.close()


def show_edit_review(parent: Gtk.Widget, text: str) -> bool:
    EditReview(text).present(parent)
    return False
