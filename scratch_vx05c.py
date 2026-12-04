import time
import gi
gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, GLib, Gtk

Adw.init()

from voxa.ui.shell import AssistantShell
from voxa.ui.state import AssistantModel

LONG_TASK = "Update the Spaced Linux website and republish every downloadable ISO image"
LONG_DETAIL = "Checking every internal link and rewriting the download table for twelve releases"


def pump(seconds=2.0):
    deadline = time.monotonic() + seconds
    ctx = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while ctx.iteration(False):
            pass
        time.sleep(0.02)


def model_tasks(n):
    model = AssistantModel()
    for _ in range(n):
        t = model.add_task(LONG_TASK, LONG_DETAIL)
        model.start_task(t.id, LONG_DETAIL)
    return model


def walk(w, out):
    out.append(w)
    if isinstance(w, Gtk.Container if hasattr(Gtk, "Container") else object):
        pass
    child = w.get_first_child() if hasattr(w, "get_first_child") else None
    while child is not None:
        walk(child, out)
        child = child.get_next_sibling()


def bounds(w, root):
    ok, r = w.compute_bounds(root)
    if not ok:
        return None
    return (r.get_x(), r.get_y(), r.get_x() + r.get_width(), r.get_y() + r.get_height())


def run(n, width, height):
    shell = AssistantShell(model_tasks(n))
    win = Gtk.Window()
    win.set_default_size(width, height)
    win.set_child(shell)
    win.present()
    pump()
    print(f"=== {n} tasks @ {width}x{height} ===")
    root = win
    for name, w in [("tips", shell.tips_panel), ("panel", shell.task_panel),
                    ("face", shell.face_quality), ("picker", shell.model_selector),
                    ("bottom_controls", shell._bottom_controls)]:
        print(f"{name:16} {bounds(w, root)}")
    # scroller and viewport
    scr = shell.task_panel._scroller
    print("scroller         ", bounds(scr, root))
    vp = scr.get_child()
    print("scroller child   ", type(vp).__name__, bounds(vp, root))
    # walk every visible descendant of the rail
    widgets = []
    walk(shell.task_panel, widgets)
    print("--- descendants ---")
    for w in widgets:
        if not w.get_visible():
            continue
        text = ""
        if isinstance(w, Gtk.Label):
            text = w.get_text()[:24]
        elif isinstance(w, Gtk.Button):
            text = "[btn]"
        b = bounds(w, root)
        print(f"  {type(w).__name__:16} {b} {text!r}")
    win.close()
    pump(0.2)


for n in (1, 6):
    for (wd, ht) in ((850, 620), (1280, 900)):
        run(n, wd, ht)
