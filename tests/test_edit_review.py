"""The review dialog for an edit that was not applied (issue #189)."""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available", allow_module_level=True)
Adw.init()

from voxa.ui import edit_review  # noqa: E402


def test_copy_puts_the_edit_on_the_clipboard_and_discard_does_not(monkeypatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr(edit_review.clipboard, "write_text", copied.append)
    edit_review.EditReview("hello world").discard_button.emit("clicked")
    assert copied == []
    edit_review.EditReview("hello world").copy_button.emit("clicked")
    assert copied == ["hello world"]
