# Testing a checkout locally

With the Voxa Flatpak installed, run this command from a checkout on the host:

```sh
sh tools/run-local-flatpak.sh
```

The launcher runs this checkout's Python code using the installed Flatpak's
GTK, CUDA and audio dependencies and bundled models. The checkout is mounted
read-only for that invocation. It uses your existing Voxa settings, downloaded
models and application identity, so **quit any running Voxa instance first**.
Otherwise GTK can activate that existing instance instead of this checkout.
The installed Flatpak and its normal launcher are unchanged.

Use `git rev-parse HEAD` in the checkout to identify the version under test;
development changes do not necessarily bump the version shown in About.
When changes require new dependencies or packaging assets, rebuild the Flatpak
instead: this launcher only replaces application source.

On the review machine, **Voxa (Local Test)** in the application menu and
`~/.local/bin/voxa-local-test` run `/media/rhy/data/voxa-completed-review`.
Startup output is saved in `~/.local/state/voxa-local-test/launch.log`; it may
contain private session data, so inspect it before sharing. Close the local
test window before using the normal Voxa launcher again.

## Review machine validation, 2026-12-14

The reviewed application changes through `ea0b92e0` loaded successfully in the
installed Voxa Flatpak (version 0.1.12, GNOME 50 runtime). The local launcher
started the application, its process working directory resolved to the review
checkout, and the window manager reported a visible Voxa window. Shell syntax
and desktop-entry validation passed. Startup emitted an accessibility-bus
connection warning, with no Python traceback. This smoke check establishes
desktop startup; microphone accuracy and physical response latency still need
live testing.
