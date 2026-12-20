"""#139: the task rail never covers the FACIAL QUALITY / Local AI controls.

crhy/voxa#139: rhY's screenshot showed the task pop-up on the left sitting on top
of the AI selection menu.  The rail is the top of the left column now - directly
under the "Press Active to start" hint - in ONE vertical box with the controls,
so GTK itself keeps them apart and a long list scrolls inside the rail instead of
being drawn over them, at the default window size (850x620) or larger.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")
Adw.init()

from voxa.ui.shell import AssistantShell  # noqa: E402
from voxa.ui.state import AssistantModel  # noqa: E402

pytestmark = pytest.mark.slow

#: The long task text rhY saw: many rows, each of them wrapping.
LONG_TASK = "Update the Spaced Linux website and republish every downloadable ISO image"
LONG_DETAIL = "Checking every internal link and rewriting the download table for twelve releases"


def _pump(seconds: float = 2.0) -> None:
    """Spin the main context until GTK's next layout pass has placed the rail."""
    deadline = time.monotonic() + seconds
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        time.sleep(0.02)


def _long_task_model() -> AssistantModel:
    """A model whose rail is far taller than the room the left column has."""
    model = AssistantModel()
    for _ in range(6):
        task = model.add_task(LONG_TASK, LONG_DETAIL)
        model.start_task(task.id, LONG_DETAIL)
    return model


def _present(shell: AssistantShell, width: int, height: int) -> Gtk.Window:
    window = Gtk.Window()
    window.set_default_size(width, height)
    window.set_child(shell)
    window.present()
    _pump()
    return window


def _tip_texts(tips_panel: Gtk.Widget) -> list[str]:
    texts = []
    child = tips_panel.get_first_child()
    while child is not None:
        texts.append(child.get_text())
        child = child.get_next_sibling()
    return texts


@pytest.mark.parametrize(("width", "height"), ((850, 620), (1280, 900)))
def test_rail_is_the_top_of_the_left_column(width: int, height: int) -> None:
    model = _long_task_model()
    shell = AssistantShell(model)
    window = _present(shell, width, height)
    _pump()

    ok_panel, panel = shell.task_panel.compute_bounds(shell)
    ok_tips, tips = shell.tips_panel.compute_bounds(shell)
    assert ok_panel and ok_tips
    assert shell.task_panel.get_visible()
    assert shell.task_panel.get_valign() is Gtk.Align.START

    # Directly under the "Press Active to start" hint, not over it.
    assert "Press Active to start" in _tip_texts(shell.tips_panel)
    assert panel.get_y() >= tips.get_y() + tips.get_height()

    window.close()


@pytest.mark.parametrize(("width", "height"), ((850, 620), (1280, 900)))
def test_rail_never_covers_the_ai_controls(width: int, height: int) -> None:
    model = _long_task_model()
    shell = AssistantShell(model)
    window = _present(shell, width, height)
    _pump()

    ok_panel, panel = shell.task_panel.compute_bounds(shell)
    ok_face, face = shell.face_quality.compute_bounds(shell)
    ok_models, picker = shell.model_selector.compute_bounds(shell)
    assert ok_panel and ok_face and ok_models
    assert shell.task_panel.get_visible()

    rail_bottom = panel.get_y() + panel.get_height()
    # The FACIAL QUALITY label starts the quality box; the picker is below it.
    assert rail_bottom < face.get_y()
    assert rail_bottom < picker.get_y()

    window.close()


@pytest.mark.parametrize(("width", "height"), ((850, 620), (1280, 900)))
def test_a_long_list_scrolls_inside_the_rail_instead_of_spilling(width: int, height: int) -> None:
    # The bounds checks above only see the rail's own box; rows drawn OUTSIDE it (a
    # list that is not inside the scroller) would pass them. So: the rows live in the
    # rail's ScrolledWindow, and with six long tasks that window is shorter than them.
    model = _long_task_model()
    shell = AssistantShell(model)
    window = _present(shell, width, height)
    _pump()

    scroller = shell.task_panel._content.get_ancestor(Gtk.ScrolledWindow)
    assert scroller is not None and scroller.is_ancestor(shell.task_panel)
    _min, natural, _b, _c = shell.task_panel._content.measure(Gtk.Orientation.VERTICAL, scroller.get_width())
    assert scroller.get_height() < natural, "six long tasks must scroll, not spill"

    window.close()
