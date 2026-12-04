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


import subprocess
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/cur.png"
shell = AssistantShell(model_tasks(6))
win = Gtk.Window()
win.set_default_size(850, 620)
win.set_child(shell)
win.present()
pump(3.0)
subprocess.run(["import", "-window", "root", out])
print("saved", out)
win.close()
pump(0.2)
