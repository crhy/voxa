from __future__ import annotations

import types

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

Adw.init()

from voxa.config import Settings  # noqa: E402
from voxa.welcome import download_detail  # noqa: E402
from voxa.window import MainWindow  # noqa: E402


def test_download_detail_table() -> None:
    assert download_detail(0, 0) == ("Starting the download…", None)
    assert download_detail(810_000_000, 1_620_000_000) == ("50% — 810 of 1,620 MB", 0.5)
    assert download_detail(3, 2)[1] == 1.0


def test_on_welcome_download_done() -> None:
    calls: list[str] = []
    ns = types.SimpleNamespace(
        settings=Settings(),
        _set_status=lambda text, busy=False: calls.append("status"),
        _toast=lambda message: calls.append("toast"),
        _setup_done=lambda: calls.append("setup done"),
        _refresh_ollama_models=lambda: calls.append("refresh"),
        _show_model_manager=lambda: calls.append("manager"),
    )
    assert MainWindow._on_welcome_download_done(ns, True, "x") is False
    assert "refresh" in calls
    assert "manager" not in calls and "setup done" in calls

    calls.clear()
    assert MainWindow._on_welcome_download_done(ns, False, "boom") is False
    assert "manager" in calls
    assert "refresh" not in calls
