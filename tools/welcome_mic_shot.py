"""Measure and screenshot the welcome's microphone-check dialog (issue #76).

Run under xvfb: PYTHONPATH=/Voxa/.venv/lib/python3.14/site-packages \
  xvfb-run -a /usr/bin/python3 tools/welcome_mic_shot.py --screenshot docs/dev/welcome-mic-check.png
"""

import argparse
import os
import tempfile
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", metavar="PATH", default="")
    args = parser.parse_args()

    home = tempfile.mkdtemp(prefix="voxa-vc76-")
    os.environ["HOME"] = home
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        os.environ[var] = str(Path(home) / sub)

    import gi

    gi.require_version("Adw", "1")
    gi.require_version("Gtk", "4.0")
    from gi.repository import Adw, Gio, GLib, Gtk

    from voxa.ui.welcome_dialog import WelcomeDialog

    if not Gtk.init_check():
        print("no GTK display available")
        return 1
    Adw.init()

    app = Adw.Application(application_id="io.github.crhy.voxa.vc76mic",
                          flags=Gio.ApplicationFlags.NON_UNIQUE)
    app.register(None)

    reported = {"done": False}

    def on_activate(_app):
        win = Gtk.ApplicationWindow(application=app)
        win.set_default_size(500, 500)
        win.present()
        dialog = WelcomeDialog("Voxa", "mic", lambda step: print(f"primary: {step}"))
        dialog.mic_show_level(-12.0)
        dialog.mic_set_status("I am listening — say something normally.")
        dialog.present(win)
        for _ in range(20):
            while GLib.MainContext.default().iteration(False):
                pass
            time.sleep(0.05)
        print(f"dialog: {dialog.get_width()} x {dialog.get_height()} px")
        print(f"headline: {dialog.headline.get_text()!r}")
        print(f"explanation: {dialog.explanation.get_text()!r}")
        print(f"meter: {dialog.mic_area.get_width()} x {dialog.mic_area.get_height()} px, mapped={dialog.mic_area.get_mapped()}")
        print(f"status: {dialog.mic_status.get_text()!r}")
        print(f"button: {dialog.primary_button.get_label()!r}")
        if args.screenshot:
            width, height = dialog.get_width(), dialog.get_height()
            paintable = Gtk.WidgetPaintable.new(dialog)
            snapshot = Gtk.Snapshot()
            paintable.snapshot(snapshot, width, height)
            node = snapshot.to_node()
            renderer = win.get_native().get_renderer()
            texture = renderer.render_texture(node, None)
            if not texture.save_to_png(args.screenshot):
                raise SystemExit(f"could not write {args.screenshot}")
            print(f"screenshot: {args.screenshot}")
        reported["done"] = True
        app.quit()

    app.connect("activate", on_activate)
    app.run([])
    return 0 if reported["done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())