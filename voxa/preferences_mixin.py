from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import gi

gi.require_version("Adw", "1")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, GLib, Gtk  # noqa: E402

from . import (  # noqa: E402
    braininstall,
    miclevel,
    ollama_update,
    smallbrain,
    speechfit,
    speechtrace,
    voxatest_install,
    wakelabel,
)
from .agent.bigbrain import KEYED_PROVIDERS, check_big_brain  # noqa: E402
from .agent.secrets import default_store  # noqa: E402
from .config import BIG_BRAIN_CLAUDE_EFFORTS, normalize_gpu_device  # noqa: E402
from .hardware import (  # noqa: E402
    CPU_MODEL_CEILING_SHARE,
    DEFAULT_SUGGESTED_MODEL,
    MODEL_CATALOG,
    card_label,
    default_brain_first,
    detect_available_model_memory_gb,
    detect_gpu_devices,
    gpu_plan_status,
    no_gpu_suggestions,
    parse_device_id,
    recommended_ollama_entries,
    reserved_gpu_gb,
    suggest_models,
)
from .installer import (  # noqa: E402
    InstallerError,
    host_arch,
    host_has_ollama,
    install_ollama_release,
    installed_ollama_binary,
    is_flatpak,
)
from .modelwait import wait_for_models  # noqa: E402
from .ollama import OllamaClient, OllamaError  # noqa: E402
from .onset import level_dbfs  # noqa: E402
from .openai_compat import OpenAICompatibleClient  # noqa: E402
from .speech import (  # noqa: E402
    bundled_kokoro_voice,
    ensure_local_voice_server,
    play_sample_file,
    voice_sample_path,
)
from .ui import clipboard  # noqa: E402
from .ui.avatars import character_choices, get_avatar  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402
from .ui.list_factory import string_item_factory  # noqa: E402
from .ui.preferences_constants import (  # noqa: E402
    APPEARANCE_LABELS,
    APPEARANCE_VALUES,
    BIG_BRAIN_KEY_PAGES,
    BIG_BRAIN_PROVIDER_LABELS,
    BIG_BRAIN_PROVIDER_VALUES,
    GPU_CHOICE_FIXED_LABELS,
    GPU_CHOICE_SUBTITLE,
    MODEL_WAIT_ATTEMPTS,
    MODEL_WAIT_DELAY,
    TTS_VOICES,
    WEB_SEARCH_LABELS,
    WEB_SEARCH_VALUES,
    WHISPER_MODELS,
)

# vx03: the one item a Local big-brain picker shows when its server is down;
# the factory paints it insensitive, so rhY reads WHY the list is empty.
_BIG_SERVER_DOWN = "Server not answering"
# The picker's first item: an empty Model entry, the server's own default.
_BIG_SERVER_DEFAULT = "Server default"


def _download_progress_words(bytes_read: int, total: int | None) -> tuple[str, float | None]:
    """Progress-bar words for a download: megabytes when the release size is
    known, keeping the percent, rather than raw byte counts."""
    megabytes = bytes_read // 1_000_000
    if total is not None and total > 0:
        total_megabytes = total // 1_000_000
        percent = min(100, bytes_read * 100 // total)
        return f"Downloading, {megabytes} of {total_megabytes} MB ({percent}%)", bytes_read / total
    return f"Downloading, {megabytes} MB", None


class PreferencesMixin:
    def _pick_suggestions(self, available_gb: float, source: str, catalog, reserved_gb: float) -> list:
        """The suggestion list for the backend in use.

        llama.cpp thinks with GGUF files on disk, so it gets brains from the
        pinned ladder; only Ollama gets Ollama tags, since a name containing
        ":" is a model llama.cpp cannot run. Issue #144: the default brain
        (spaced:0.8b) leads every Ollama list, and a machine without a card is
        sized against its RAM, so the offered set scales with the machine.

        Issue #152: the default is only put in front of a list that was built
        from the ladder this machine was sized against AND has room for it, so
        a filtered catalog and a machine too small for the brain are both left
        alone. The CPU list is sized and ordered by no_gpu_suggestions itself,
        which already leaves the default out when the machine is too small.

        Task vrel21 (issue #144) brings the llama.cpp path to the same shape:
        smallbrain.brain_recommendations leads with the default GGUF brain
        (Spaced 0.8b) when the machine can carry it, and a machine without a
        card is sized against its RAM share - the same ceiling no_gpu_suggestions
        applies to the Ollama catalog - so neither backend offers a model this
        machine could never carry.
        """
        if self.settings.ai_backend == "llamacpp":
            ceiling_gb = None if source == "GPU VRAM" else available_gb * CPU_MODEL_CEILING_SHARE
            return smallbrain.brain_recommendations(
                available_gb, reserved_gb=reserved_gb, ceiling_gb=ceiling_gb
            )
        if source == "GPU VRAM":
            return default_brain_first(
                suggest_models(available_gb, catalog=catalog, reserved_gb=reserved_gb),
                catalog=catalog, available_gb=available_gb - reserved_gb)
        return no_gpu_suggestions(catalog, ram_gb=available_gb)
    def _ollama_progress_dialog(self, info_text: str):
        """The progress dialog every Ollama update path runs in (task vdict11,
        #185 step 4): live words and a progress bar for the install or restart,
        a live log, and a Cancel that stops it where it stands."""
        cancel_event = threading.Event()
        self._install_cancel = cancel_event
        dialog = Adw.Dialog(title="Ollama update", content_width=560, content_height=420)
        toolbar = Adw.ToolbarView()
        dialog.set_child(toolbar)
        toolbar.add_top_bar(Adw.HeaderBar(show_end_title_buttons=False))

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(12)
        box.set_margin_bottom(12)
        box.set_margin_start(12)
        box.set_margin_end(12)
        toolbar.set_content(box)

        info = Gtk.Label(label=info_text, wrap=True, xalign=0)
        box.append(info)

        progress_bar = Gtk.ProgressBar(show_text=True)
        progress_bar.set_text("Starting Ollama update…")
        progress_bar.pulse()
        box.append(progress_bar)

        pulsing = True

        def pulse_tick() -> bool:
            if pulsing:
                progress_bar.pulse()
            return True

        pulse_source = GLib.timeout_add(150, pulse_tick)

        log_view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        scroller.set_child(log_view)
        box.append(scroller)

        cancel_button = Gtk.Button(label="Cancel", halign=Gtk.Align.END)
        box.append(cancel_button)

        def append_log(line: str) -> bool:
            buffer = log_view.get_buffer()
            buffer.insert(buffer.get_end_iter(), line + "\n")
            self._scroll_to_end(log_view)
            return False

        def update_progress(text: str, fraction: float | None) -> bool:
            nonlocal pulsing
            progress_bar.set_text(text)
            if fraction is not None:
                progress_bar.set_fraction(min(1.0, max(0.0, fraction)))
                pulsing = False
            else:
                progress_bar.set_fraction(0.0)
                pulsing = True
                progress_bar.pulse()
            return False

        def show_progress(text: str, fraction: float | None = None) -> None:
            idle(update_progress, text, fraction)

        def on_cancel(*_args) -> None:
            cancel_event.set()
            cancel_button.set_sensitive(False)
            cancel_button.set_label("Stopping…")

        def on_closed(*_args) -> None:
            cancel_event.set()
            GLib.source_remove(pulse_source)

        cancel_button.connect("clicked", on_cancel)
        dialog.connect("closed", on_closed)
        dialog.present(self)
        return dialog, append_log, cancel_event, show_progress

    def _start_ollama_install(self) -> None:
        if self._installing:
            self._toast("Ollama installation is already running.")
            return
        self._installing = True
        generation = self._install_generation.bump()

        dialog, append_log, cancel_event, show_progress = self._ollama_progress_dialog(
            "Checking which Ollama is actually serving, then updating the one Voxa needs."
        )

        def worker() -> None:
            # Step 1 (task vdict11, #185): ask the server that is actually
            # serving which version it is — the file on disk is never the
            # answer; the field failure was an update that installed 0.40.24
            # while the host's 0.24.0 kept serving.
            served = ollama_update.served_version(self.settings.ollama_url)
            idle(append_log, f"The Ollama in use reports version: {served or '(no answer)'}")
            state = ollama_update.update_state(
                served,
                host_on_path=host_has_ollama(),
                pinned_binary=bool(self.settings.managed_ollama_binary),
            )
            if state == ollama_update.STATE_UP_TO_DATE:
                idle(self._on_install_finished, dialog, True,
                     f"Ollama {served} is already serving — nothing to update.", generation)
                return
            if state == ollama_update.STATE_CHOOSE:
                idle(self._on_choose_ollama_update, dialog, served, generation)
                return
            # STATE_NO_SERVER / STATE_UPDATE_OWN: the verified release install,
            # then the restart and the re-check (#185 step 3).
            self._run_update_flow(dialog, append_log, cancel_event, generation, "", show_progress)

        threading.Thread(target=worker, name="ollama-install", daemon=True).start()

    def _on_choose_ollama_update(self, dialog: Adw.Dialog, served: str, generation: int) -> bool:
        """Step 2 (task vdict11, #185 / vc132): the Ollama serving is the host's
        and it is too old — offer only Voxa's own Ollama beside it, and plain
        manual instructions for changing the system Ollama without a root shell."""
        if generation is not None and not self._install_generation.is_current(generation):
            return False
        dialog.close()
        choice_dialog = Adw.Dialog(title="Ollama update", content_width=560, content_height=420)
        toolbar = Adw.ToolbarView()
        choice_dialog.set_child(toolbar)
        toolbar.add_top_bar(Adw.HeaderBar(show_end_title_buttons=False))

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_margin_top(14)
        box.set_margin_bottom(14)
        box.set_margin_start(14)
        box.set_margin_end(14)
        toolbar.set_content(box)

        info = Gtk.Label(
            label=(
                f"Your system Ollama {served} is running and is too old for Voxa's brain. "
                "Voxa can run its own Ollama beside it on its own port. Nothing in the "
                "system Ollama changes."
            ),
            wrap=True,
            xalign=0,
        )
        box.append(info)

        manual = Gtk.Label(
            label=(
                "If you later want to update the system Ollama yourself, open "
                "https://ollama.com/download in a browser and follow its steps. "
                "If you have a terminal on a Linux computer, copy this line and run it as written:"
            ),
            wrap=True,
            xalign=0,
        )
        box.append(manual)

        manual_line = Gtk.TextView(editable=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        manual_line.set_size_request(-1, 48)
        line = (
            f"curl -fsSL https://ollama.com/download/ollama-linux-{host_arch()}.tar.zst "
            "| sudo tar --zstd -x -f - -C /usr"
        )
        buffer = manual_line.get_buffer()
        buffer.set_text(line)
        box.append(manual_line)

        copy_button = Gtk.Button(label="Copy", halign=Gtk.Align.START)
        copy_button.connect("clicked", lambda *_: clipboard.write_text(line))
        box.append(copy_button)

        picked = False

        def pick(choice: str) -> None:
            nonlocal picked
            picked = True
            choice_dialog.close()
            self._start_ollama_update_flow(choice, generation)

        own_button = Gtk.Button(label="Use Voxa's own Ollama", halign=Gtk.Align.START)
        own_button.connect("clicked", lambda *_: pick("b"))
        cancel_button = Gtk.Button(label="Cancel", halign=Gtk.Align.END)
        box.append(own_button)
        box.append(cancel_button)

        def on_closed(*_args) -> None:
            # Cancelling the choice retires this run; picking one hands
            # _installing to the flow's own completion.
            if not picked and self._install_generation.is_current(generation):
                self._installing = False

        choice_dialog.connect("closed", on_closed)
        choice_dialog.present(self)
        return False

    def _start_ollama_update_flow(self, choice: str, generation: int) -> None:
        """The progress dialog and worker for Voxa's own Ollama (#185)."""
        info_text = "Voxa installs its own Ollama if it is not there yet, switches to it on its own port, and re-checks the version it is serving."
        dialog, append_log, cancel_event, show_progress = self._ollama_progress_dialog(info_text)
        threading.Thread(
            target=self._run_update_flow,
            args=(dialog, append_log, cancel_event, generation, choice, show_progress),
            name=f"ollama-update-{choice or 'release'}",
            daemon=True,
        ).start()

    def _run_update_flow(
        self,
        dialog: Adw.Dialog,
        append_log,
        cancel_event: threading.Event,
        generation: int,
        choice: str,
        show_progress,
    ) -> None:
        """Run one update path to its re-check in the calling (worker) thread
        (task vdict11, #185 step 3): the version the server in use answers
        with is the verdict — an installer's exit code is never success."""

        def on_output_line(line: str) -> None:
            idle(append_log, line)
            stripped = line.strip()
            if stripped.startswith("Extracting"):
                show_progress("Unpacking")
            elif stripped.startswith("Restarting Ollama"):
                show_progress("Restarting Ollama")

        def download_progress(bytes_read: int, total: int | None) -> None:
            text, fraction = _download_progress_words(bytes_read, total)
            show_progress(text, fraction)

        def install_release_with_progress(*, on_output, cancel_event: threading.Event) -> int:
            return install_ollama_release(
                on_output=on_output,
                cancel_event=cancel_event,
                on_progress=download_progress,
            )

        def probe() -> str:
            return ollama_update.served_version(self.settings.ollama_url)

        try:
            if choice == "b":
                ok, served = ollama_update.run_choice_b(
                    settings=self.settings,
                    private_binary=installed_ollama_binary(),
                    install_release=install_release_with_progress,
                    save_settings=lambda: self.config_store.save(self.settings),
                    restart_server=self.ai_server.restart,
                    probe=probe,
                    cancel_event=cancel_event,
                    on_output=on_output_line,
                    pull_default_brain=lambda: self._pull_default_brain(cancel_event, append_log),
                )
            else:
                ok, served = ollama_update.run_release_update(
                    install_release=install_release_with_progress,
                    restart_server=self.ai_server.restart,
                    probe=probe,
                    cancel_event=cancel_event,
                    on_output=on_output_line,
                )
        except (InstallerError, OllamaError) as exc:
            idle(self._on_install_finished, dialog, False, str(exc), generation)
            return
        if cancel_event.is_set():
            idle(self._on_install_finished, dialog, False, "Installation cancelled.", generation)
            return
        idle(self._on_install_finished, dialog, ok, self._update_message(ok, served, choice), generation)

    def _pull_default_brain(self, cancel_event: threading.Event, append_log) -> None:
        """Re-create the default brain on the server Voxa now talks to (#185
        choice (b)): Voxa's own Ollama starts empty, so the configured model
        is pulled into it with live progress."""
        model = self.settings.ollama_model
        client = OllamaClient(ollama_update.MANAGED_OLLAMA_URL)

        def progress(_status: str, completed: int, total: int) -> None:
            if total > 0:
                idle(append_log, f"Pulling {model}: {completed * 100 // total}% ({completed >> 20} / {total >> 20} MiB)")
            else:
                idle(append_log, f"Pulling {model}…")

        client.pull_model(model, cancel_event=cancel_event, on_progress=progress)

    def _update_message(self, ok: bool, served: str, choice: str) -> str:
        """What the update flow says when it is done (#185): the served
        version, never the file on disk, and the one command that fits the
        path the user picked."""
        if ok:
            return f"Ollama {served} is installed and serving — the update took effect."
        if not served:
            return "The update ran, but no Ollama is answering on the address Voxa uses yet."
        hint = "Voxa restarts its own Ollama; if you started one by hand, close it and run the update again."
        return f"Ollama is still serving {served} — the update did not take effect. {hint}"

    def _on_install_finished(self, dialog: Adw.Dialog, success: bool, message: str, generation: int | None = None) -> bool:
        if generation is not None and not self._install_generation.is_current(generation):
            # A newer install (or OFFLINE) retired this run: its dialog and
            # progress belong to the newer worker, which also owns _installing.
            return False
        self._installing = False
        dialog.close()
        self._toast(message)
        if success:
            # The restart itself now happens inside the update flow, before its
            # re-check (task vdict11, #185 step 3): by the time this runs, the
            # server in use is already the one that answered with the new
            # version, so there is nothing left to start but the model list —
            # and, when the welcome flow sent the user here, the first brain.
            self._refresh_ollama_models()
            if self._welcome_followup:
                self._download_welcome_model()
        return False
    def show_voxatest(self) -> None:
        """The Help menu item and the Preferences > Help button (vrep0r): launch
        the installed VoxaTest, or install it from the signed spaced-github remote."""
        if voxatest_install.voxatest_installed():
            if voxatest_install.launch_voxatest():
                return
            self._toast("VoxaTest is installed but did not start.")
            return
        self._start_voxatest_install()
    def _start_voxatest_install(self) -> None:
        if self._installing:
            self._toast("An installation is already running.")
            return
        self._installing = True
        cancel_event = threading.Event()
        self._install_cancel = cancel_event
        generation = self._install_generation.bump()

        dialog = Adw.Dialog(title="Installing VoxaTest", content_width=560, content_height=420)
        toolbar = Adw.ToolbarView()
        dialog.set_child(toolbar)
        toolbar.add_top_bar(Adw.HeaderBar(show_end_title_buttons=False))

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(12)
        box.set_margin_bottom(12)
        box.set_margin_start(12)
        box.set_margin_end(12)
        toolbar.set_content(box)

        info = Gtk.Label(
            label="This installs the VoxaTest Flatpak from the signed spaced-github remote.",
            wrap=True,
            xalign=0,
        )
        box.append(info)

        log_view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        scroller.set_child(log_view)
        box.append(scroller)

        cancel_button = Gtk.Button(label="Cancel", halign=Gtk.Align.END)
        box.append(cancel_button)

        def append_log(line: str) -> bool:
            buffer = log_view.get_buffer()
            buffer.insert(buffer.get_end_iter(), line + "\n")
            self._scroll_to_end(log_view)
            return False

        def on_cancel(*_args) -> None:
            cancel_event.set()
            cancel_button.set_sensitive(False)
            cancel_button.set_label("Stopping…")

        cancel_button.connect("clicked", on_cancel)
        dialog.connect("closed", lambda *_: cancel_event.set())
        dialog.present(self)

        def worker() -> None:
            try:
                exit_code = voxatest_install.install_voxatest(
                    on_output=lambda line: idle(append_log, line),
                    cancel_event=cancel_event,
                )
            except InstallerError as exc:
                idle(self._on_voxatest_install_finished, dialog, False, str(exc), generation)
                return
            if cancel_event.is_set():
                idle(self._on_voxatest_install_finished, dialog, False, "Installation cancelled.", generation)
            elif exit_code == 0:
                idle(self._on_voxatest_install_finished, dialog, True, "VoxaTest installed successfully.", generation)
            else:
                idle(self._on_voxatest_install_finished, dialog, False, f"Installer exited with status {exit_code}.", generation)

        threading.Thread(target=worker, name="voxatest-install", daemon=True).start()
    def _on_voxatest_install_finished(self, dialog: Adw.Dialog, success: bool, message: str, generation: int | None = None) -> bool:
        if generation is not None and not self._install_generation.is_current(generation):
            # A newer install retired this run: its dialog and progress belong to
            # the newer worker, which also owns _installing.
            return False
        self._installing = False
        dialog.close()
        self._toast(message)
        if success and not voxatest_install.launch_voxatest():
            self._toast("VoxaTest is installed but did not start.")
        return False
    def show_report(self) -> None:
        """Open a preview. Publishing requires explicit confirmation in the dialog."""
        from .ui.report_dialog import ReportDialog

        ReportDialog(self).present(self)
    def _show_model_manager(self) -> None:
        # Behavior truly differs: Ollama models are pulled/removed by API,
        # llama.cpp brains are GGUF files on disk (the brain manager).
        if self.settings.ai_backend == "llamacpp":
            self._show_brain_manager()
            return
        self._model_manager_generation.bump()
        dialog = Adw.Dialog(title="Manage Ollama Models", content_width=560, content_height=520)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        dialog.set_child(root)
        root.append(Adw.HeaderBar())

        page = Adw.PreferencesPage()
        scroller = Gtk.ScrolledWindow(vexpand=True)
        scroller.set_child(page)
        root.append(scroller)

        installed_group = Adw.PreferencesGroup(title="Installed")
        page.add(installed_group)
        installed_rows: dict[str, Adw.ActionRow] = {}
        placeholder_rows: list[Adw.ActionRow] = []

        def add_installed_row(name: str) -> None:
            row = Adw.ActionRow(title=name, subtitle="Calculating size…")
            delete_button = Gtk.Button(icon_name="user-trash-symbolic", valign=Gtk.Align.CENTER)
            delete_button.add_css_class("flat")
            delete_button.set_tooltip_text(f"Remove {name}")
            delete_button.connect(
                "clicked", lambda _btn, model=name: self._remove_model(dialog, model)
            )
            row.add_suffix(delete_button)
            installed_rows[name] = row
            installed_group.add(row)

        def show_placeholder(title: str) -> None:
            row = Adw.ActionRow(title=title)
            placeholder_rows.append(row)
            installed_group.add(row)

        def build_installed(models: list[str]) -> None:
            for row in list(installed_rows.values()) + placeholder_rows:
                installed_group.remove(row)
            installed_rows.clear()
            placeholder_rows.clear()
            if not models:
                show_placeholder("No models installed yet")
                return
            for name in models:
                add_installed_row(name)

        def apply_sizes(sizes: dict[str, int]) -> None:
            # The row left the factory on "Calculating size…"; this is what
            # replaces it — a size or "Size unknown", never the placeholder.
            for name, row in installed_rows.items():
                size_bytes = sizes.get(name, 0)
                if size_bytes > 0:
                    row.set_subtitle(f"{size_bytes / 1024**3:.1f} GB")
                else:
                    row.set_subtitle("Size unknown")

        # The dialog fetches its own list so it can say "Starting Ollama…" while the
        # server Voxa has only just started is still coming up, then rebuild in place.
        dialog_alive = [True]
        dialog.connect("closed", lambda *_: dialog_alive.__setitem__(0, False))
        # Task vdict0 (#186): closing the dialog mid-install cancels it, the
        # same way the brain manager's download is cancelled by the close.
        install_cancel: list[threading.Event | None] = [None]
        dialog.connect("closed", lambda *_: install_cancel[0].set() if install_cancel[0] else None)

        def list_installed() -> list[str]:
            client = OllamaClient(self.settings.ollama_url)
            try:
                return client.list_models()
            except OllamaError:
                raise
            except Exception as exc:  # connection refused and friends are not wrapped by every client
                raise OllamaError(str(exc)) from exc

        def fetch_sizes() -> dict[str, int]:
            # Same worker thread as the names; a size probe that fails only
            # means every row ends up "Size unknown", never "Calculating size…".
            try:
                infos = OllamaClient(self.settings.ollama_url).list_models_detailed()
            except Exception:  # connection refused and friends are not wrapped everywhere
                return {}
            return {info.name: info.size_bytes for info in infos}

        def load_installed() -> None:
            models = wait_for_models(
                list_installed,
                attempts=MODEL_WAIT_ATTEMPTS,
                delay=MODEL_WAIT_DELAY,
                should_stop=lambda: not dialog_alive[0],
                on_waiting=lambda attempt: idle(show_placeholder, "Starting Ollama…") if attempt == 1 else None,
            )
            if not dialog_alive[0]:
                return
            if models is not None:
                idle(build_installed, models)
                sizes = fetch_sizes()
                if dialog_alive[0]:
                    idle(apply_sizes, sizes)

        threading.Thread(target=load_installed, name="ollama-installed", daemon=True).start()

        pull_group = Adw.PreferencesGroup(
            title="Pull a model",
            description="Enter any Ollama model tag, or pick a recommendation below.",
        )
        page.add(pull_group)

        pull_row = Adw.EntryRow(title="Model name")
        pull_button = Gtk.Button(label="Pull", valign=Gtk.Align.CENTER)
        pull_button.add_css_class("suggested-action")
        pull_row.add_suffix(pull_button)
        pull_group.add(pull_row)

        progress_bar = Gtk.ProgressBar(visible=False, show_text=True)
        pull_group.add(progress_bar)

        # Task vdict0 (#186): the default brain is the first recommended row —
        # with size and an Install button that runs braininstall (the pinned
        # Q4_K_M release file plus the vendored Modelfile, created on this
        # machine) — and the "not on ollama.com" dead-end note is gone. The
        # other suggestions stay pull chips.
        suggested_models = [name for name in self._suggested_models if name not in self.ollama_models]
        if suggested_models:
            recommended_group = Adw.PreferencesGroup(
                title="Recommended Models",
                description="Picked for this machine.",
            )
            page.add(recommended_group)
            pullable: list[str] = []
            for name in recommended_ollama_entries(suggested_models):
                if name == DEFAULT_SUGGESTED_MODEL:
                    row = Adw.ActionRow(title=name)
                    resting = f"About {smallbrain.SPACED_BRAIN.bytes / 1e6:.0f} MB — Voxa's brain"
                    row.set_subtitle(resting)
                    row.set_tooltip_text(
                        "The pinned release file with the facts prompt, "
                        "created in Ollama on this machine."
                    )
                    install_button = Gtk.Button(label="Install", valign=Gtk.Align.CENTER)
                    row.add_suffix(install_button)
                    recommended_group.add(row)

                    def finish_install(
                        ok: bool,
                        message: str,
                        name=name,
                        row=row,
                        button=install_button,
                        resting=resting,
                    ) -> None:
                        if not dialog_alive[0]:  # the install outlived its dialog: settings stay untouched
                            return
                        button.set_sensitive(True)
                        button.set_label("Install")
                        if not ok:
                            row.set_subtitle(resting)
                            self._toast(message)
                            return
                        self._toast(message)
                        try:
                            models = OllamaClient(self.settings.ollama_url).list_models()
                        except OllamaError:
                            models = list(self.ollama_models)
                            if name not in models:
                                models.append(name)
                        build_installed(models)
                        apply_sizes(pulled_sizes[0])
                        if not self.settings.ollama_model:
                            # Nothing was selected: the new brain is what she thinks with.
                            self.settings.ollama_model = name
                            # vdict0: the user installed this brain by hand.
                            self.settings.ollama_model_user_picked = True
                            self.config_store.save(self.settings)
                        self._apply_ollama_models(models)
                        button.set_label("Installed")
                        button.set_sensitive(False)

                    def start_install(_btn, name=name, row=row, button=install_button) -> None:
                        cancel_event = threading.Event()
                        install_cancel[0] = cancel_event
                        button.set_sensitive(False)
                        button.set_label("Cancel")
                        client = OllamaClient(self.settings.ollama_url)

                        def on_progress(status: str, completed: int, total: int) -> None:
                            if cancel_event.is_set():
                                return
                            if total > 0:
                                idle(
                                    row.set_subtitle,
                                    f"{status} — {completed / 1e6:.0f} / {total / 1e6:.0f} MB",
                                )
                            else:
                                idle(row.set_subtitle, status)

                        def worker() -> None:
                            try:
                                braininstall.install_default_brain(
                                    client,
                                    cancel_event=cancel_event,
                                    on_progress=lambda status, completed, total: idle(
                                        on_progress, status, completed, total
                                    ),
                                )
                            except (
                                braininstall.OllamaTooOldError,
                                smallbrain.DownloadError,
                                OllamaError,
                            ) as exc:
                                idle(finish_install, False, str(exc))
                            except smallbrain.DownloadCancelled:
                                idle(finish_install, False, "Installation cancelled.")
                            else:
                                try:
                                    pulled_sizes[0] = {
                                        info.name: info.size_bytes
                                        for info in client.list_models_detailed()
                                    }
                                except Exception:
                                    pulled_sizes[0] = {}
                                idle(finish_install, True, f"Installed {name}.")

                        threading.Thread(target=worker, name="brain-install", daemon=True).start()

                    def on_install_click(_btn, button=install_button) -> None:
                        if button.get_label() == "Cancel":
                            if install_cancel[0] is not None:
                                install_cancel[0].set()
                            button.set_label("Stopping…")
                            button.set_sensitive(False)
                            return
                        start_install(_btn)

                    install_button.connect("clicked", on_install_click)
                else:
                    pullable.append(name)

        smallest = MODEL_CATALOG[0].name
        if smallest not in suggested_models and smallest not in self.ollama_models:
            smallest_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            smallest_box.set_margin_top(4)
            smallest_box.set_margin_bottom(8)
            smallest_box.set_margin_start(12)
            smallest_box.set_margin_end(12)
            smallest_box.append(Gtk.Label(label="Smallest — runs anywhere"))
            chip = Gtk.Button(label=smallest)
            chip.connect("clicked", lambda _btn, model=smallest: pull_row.set_text(model))
            smallest_box.append(chip)
            pull_group.add(smallest_box)

        def set_pulling(active: bool) -> None:
            pull_button.set_sensitive(not active)
            pull_row.set_sensitive(not active)
            progress_bar.set_visible(active)
            if not active:
                progress_bar.set_fraction(0)
                progress_bar.set_text("")

        pulling = [False]
        got_total = [False]
        selected_before = [False]
        pulled_sizes: list[dict[str, int]] = [{}]

        def on_progress(status: str, completed: int, total: int) -> bool:
            if not dialog_alive[0]:
                return False
            if total > 0:
                got_total[0] = True
                progress_bar.set_fraction(min(1.0, completed / total))
                progress_bar.set_text(f"{status} — {completed / (1024**2):.0f} / {total / (1024**2):.0f} MB")
            else:
                progress_bar.set_fraction(0.0)
                progress_bar.set_text(status)
            return False

        def pulse_tick() -> bool:
            if not pulling[0] or got_total[0]:
                return False
            progress_bar.pulse()
            return True

        def on_pull_finished(success: bool, message: str, name: str) -> bool:
            if not dialog_alive[0]:  # the pull outlived its dialog: settings stay untouched
                return False
            set_pulling(False)
            self._toast(message)
            if success:
                try:
                    models = OllamaClient(self.settings.ollama_url).list_models()
                except OllamaError:
                    models = list(self.ollama_models)
                    if name not in models:
                        models.append(name)
                build_installed(models)
                apply_sizes(pulled_sizes[0])  # the rebuilt rows must not wait forever either
                if not selected_before[0]:
                    self.settings.ollama_model = name
                    # vdict0: the user pulled this model by name; remember the pick.
                    self.settings.ollama_model_user_picked = True
                    self.config_store.save(self.settings)
                self._apply_ollama_models(models)
            pull_row.set_text("")
            return False

        def start_pull(*_args) -> None:
            name = pull_row.get_text().strip()
            if not name:
                self._toast("Enter a model name first.")
                return
            selected_before[0] = bool(self.settings.ollama_model)
            set_pulling(True)
            pulling[0] = True
            got_total[0] = False
            GLib.timeout_add(150, pulse_tick)
            cancel_event = threading.Event()
            client = OllamaClient(self.settings.ollama_url)

            def worker() -> None:
                try:
                    models = wait_for_models(
                        client.list_models,
                        attempts=MODEL_WAIT_ATTEMPTS,
                        delay=MODEL_WAIT_DELAY,
                        should_stop=cancel_event.is_set,
                        on_waiting=lambda attempt: idle(
                            on_progress, "Starting Ollama…", 0, 0
                        ) if attempt == 1 else None,
                    )
                    if models is None:
                        idle(on_pull_finished, False, "The AI server never came up.", name)
                        return
                    client.pull_model(
                        name,
                        cancel_event=cancel_event,
                        on_progress=lambda status, completed, total: idle(
                            on_progress, status, completed, total
                        ),
                    )
                    try:
                        models = client.list_models()
                    except OllamaError:
                        models = self.ollama_models
                    try:
                        pulled_sizes[0] = {
                            info.name: info.size_bytes for info in client.list_models_detailed()
                        }
                    except Exception:
                        pulled_sizes[0] = {}
                    idle(on_pull_finished, True, f"Pulled {name}.", name)
                except OllamaError as exc:
                    idle(on_pull_finished, False, str(exc), name)

            threading.Thread(target=worker, name="ollama-pull", daemon=True).start()

        pull_button.connect("clicked", start_pull)
        dialog.present(self)
    def _show_brain_manager(self) -> None:
        dialog = Adw.Dialog(title="Voxa's brains", content_width=480, content_height=320)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        dialog.set_child(root)
        root.append(Adw.HeaderBar())

        page = Adw.PreferencesPage()
        scroller = Gtk.ScrolledWindow(vexpand=True)
        scroller.set_child(page)
        root.append(scroller)

        group = Adw.PreferencesGroup(
            title="Brains",
            description="Download a brain, pick which one Voxa thinks with, or remove one.",
        )
        page.add(group)

        cancel_event = threading.Event()
        dialog.connect("closed", lambda *_: cancel_event.set())
        in_use = self.settings.llamacpp_model
        # The hardware sweep measured this machine already; if the page opens
        # before that finished, measure here rather than guess.
        available_gb = self._available_model_gb
        if available_gb is None:
            available_gb = detect_available_model_memory_gb()[0]
        reserved_gb = reserved_gpu_gb(self.settings.face_mode, True) if self._has_gpu else 0.0

        def state_text(model: smallbrain.ModelFile, state: str) -> str:
            if state == "in use":
                return "In use"
            if state == "downloaded":
                return "Downloaded"
            return f"About {model.bytes / 1e6:.0f} MB"

        def select_brain(model: smallbrain.ModelFile) -> None:
            self.settings.llamacpp_model = str(smallbrain.path_for(model))
            # vdict0: an explicit pick is remembered, the default-brain migration never overrides it.
            self.settings.llamacpp_model_user_picked = True
            self.config_store.save(self.settings)
            self._restart_ai_server_async()
            self._toast(f"Now thinking with {model.label}.")

        for model in smallbrain.BRAINS:
            row = Adw.ActionRow(title=model.label)
            state = smallbrain.row_state(model, in_use)
            note = smallbrain.fit_note(model, available_gb, reserved_gb)
            resting = f"{state_text(model, state)} — {note}"
            row.set_subtitle(resting)
            row.set_tooltip_text(note)

            if state == "missing":
                def start_download(btn, model=model, row=row, resting=resting) -> None:
                    btn.set_sensitive(False)  # one download at a time into the same .part file
                    def on_progress(done: int, total: int) -> None:
                        if cancel_event.is_set():
                            return
                        if total > 0:
                            idle(row.set_subtitle, f"Downloading… {done / total * 100:.0f}%")

                    def finish(path: Path) -> None:
                        if cancel_event.is_set():  # the dialog closed mid-download: never change settings
                            return
                        select_brain(model)
                        row.set_subtitle("In use")

                    def worker() -> None:
                        try:
                            path = smallbrain.download(model, on_progress=on_progress, cancel=cancel_event)
                        except smallbrain.DownloadCancelled:
                            idle(row.set_subtitle, resting)
                            idle(btn.set_sensitive, True)
                            return
                        except smallbrain.DownloadError as exc:
                            idle(self._toast, str(exc))
                            idle(btn.set_sensitive, True)
                            return
                        idle(finish, path)

                    threading.Thread(target=worker, name="brain-download", daemon=True).start()

                download_button = Gtk.Button(label="Download", valign=Gtk.Align.CENTER)
                download_button.connect("clicked", start_download)
                row.add_suffix(download_button)
            elif state == "downloaded":
                def use_brain(_btn, model=model, dialog=dialog) -> None:
                    select_brain(model)
                    dialog.close()
                    self._show_brain_manager()

                def remove_brain(_btn, model=model, dialog=dialog) -> None:
                    smallbrain.path_for(model).unlink(missing_ok=True)
                    self._toast(f"Removed {model.label}.")
                    dialog.close()
                    self._show_brain_manager()

                use_button = Gtk.Button(label="Use", valign=Gtk.Align.CENTER)
                use_button.connect("clicked", use_brain)
                row.add_suffix(use_button)
                remove_button = Gtk.Button(label="Remove", valign=Gtk.Align.CENTER)
                remove_button.connect("clicked", remove_brain)
                row.add_suffix(remove_button)

            group.add(row)

        on_close = getattr(self, "_brain_combo_on_close", None)
        if on_close is not None:
            dialog.connect("closed", on_close)
        dialog.present(self)
        return dialog
    def _remove_model(self, parent_dialog: Adw.Dialog, model: str) -> None:
        """Remove a model at once: Voxa never asks first."""
        endpoint = self.settings.ollama_url
        # g138c: the delete is bound to the list fetch and manager dialog that
        # were current when it started; a late completion must not repaint a
        # picker that has moved on, or close a dialog it was never part of.
        models_generation = getattr(self, "_models_generation", 0)
        manager_generation = self._model_manager_generation.value

        def worker() -> None:
            try:
                OllamaClient(endpoint).delete_model(model)
                try:
                    models = OllamaClient(endpoint).list_models()
                except OllamaError:
                    models = [name for name in self.ollama_models if name != model]
                idle(self._apply_ollama_models, models, models_generation)
                idle(self._on_model_deleted, parent_dialog, True, f"Removed {model}.", manager_generation)
            except OllamaError as exc:
                idle(self._on_model_deleted, parent_dialog, False, str(exc), manager_generation)

        threading.Thread(target=worker, name="ollama-delete", daemon=True).start()
    def _on_model_deleted(
        self, parent_dialog: Adw.Dialog, success: bool, message: str, generation: int | None = None
    ) -> bool:
        if generation is not None and not self._model_manager_generation.is_current(generation):
            return False
        self._toast(message)
        if success:
            parent_dialog.close()
            self._show_model_manager()
        return False
    def _gpu_choice_entries(self) -> tuple[list[str], dict[int, int], dict[int, str]]:
        """The "Graphics card" row's entries, and where each card's index sits.

        The two fixed choices come first ("Automatic", "Processor only"), then
        one entry per detected card by its real name with the memory free on it
        ("RTX 3050 OEM — 7.9 of 8 GB free", task vx32). The dicts matter because
        a card's index is the number the backends address it by, which is not
        necessarily its position in the list, and the saved choice names the
        card by vendor and index.
        """
        entries = list(GPU_CHOICE_FIXED_LABELS)
        positions: dict[int, int] = {}
        vendors: dict[int, str] = {}
        for device in detect_gpu_devices():
            name = device.name or f"GPU {device.index}"
            if device.total_vram_gb is None:
                label = f"{name} — memory unknown"
            else:
                free = device.total_vram_gb - (device.used_vram_gb or 0.0)
                label = f"{name} — {free:.1f} of {device.total_vram_gb:.0f} GB free"
            positions[device.index] = len(entries)
            vendors[device.index] = device.vendor
            entries.append(label)
        return entries, positions, vendors

    def _apply_gpu_choice_row(self, row) -> None:
        """Fill the "Graphics card" row from the cards detected so far.

        The row reads and writes settings.gpu_device - the same key the voice
        command (gpu_choose/gpu_status) writes, so there is one setting, not
        two (task vx32). A saved choice naming a card this machine does not
        have stays in the settings but shows "Automatic" selected, and the
        subtitle says so.
        """
        entries, positions, _vendors = self._gpu_choice_entries()
        choice = normalize_gpu_device(self.settings.gpu_device)
        parsed = parse_device_id(choice)
        index = parsed[1] if parsed is not None else None
        position = positions.get(index) if index is not None else (1 if choice == "cpu" else 0)
        missing = index is not None and position is None
        self._gpu_row_updating = True
        try:
            row.set_model(Gtk.StringList.new(entries))
            row.set_selected(position if position is not None else 0)
            row.set_subtitle(
                GPU_CHOICE_SUBTITLE + (" — the saved card is not in this machine" if missing else "")
            )
        finally:
            self._gpu_row_updating = False
        self._refresh_gpu_status_line()

    def _remember_gpu_choice(self, row) -> None:
        """Store the card the user just picked — the key the voice command writes."""
        if self._gpu_row_updating:
            return
        _entries, positions, vendors = self._gpu_choice_entries()
        selected = row.get_selected()
        if selected == 1:
            choice = "cpu"
        elif selected >= 2:
            index = next((card_index for card_index, position in positions.items() if position == selected), None)
            choice = f"{vendors[index]}:{index}" if index is not None else "auto"
        else:
            choice = "auto"
        if choice == normalize_gpu_device(self.settings.gpu_device):
            return
        self.settings.gpu_device = choice
        self._refresh_gpu_status_line()
        self._restart_brain_on_new_card()

    def _restart_brain_on_new_card(self) -> None:
        """Put the brain Voxa owns on the card just chosen, and say that she is doing it.

        Task vxr2 (crhy/voxa#9): the choice only reaches an engine Voxa starts, so
        an engine already running has to be restarted for it to take effect. When
        nothing of hers is running there is nothing to move and nothing to say:
        the next start picks the card up by itself.
        """
        if self.settings.ai_backend not in ("ollama", "llamacpp"):
            return
        if not self.ai_server.health().owned:
            return
        note = f"Moving my brain to {self._brain_card_label()}…"
        self._toast(note)
        self._set_status(note, busy=True)
        self._restart_ai_server_async()

    def _brain_card_label(self) -> str:
        """The chosen card in the words the status line and the spoken note use."""
        choice = normalize_gpu_device(self.settings.gpu_device)
        if choice == "cpu":
            return "the processor"
        parsed = parse_device_id(choice)
        if parsed is None:
            return "the card with the most room free"
        wanted = f"{parsed[0]}:{parsed[1]}"
        device = next((item for item in detect_gpu_devices() if item.device_id == wanted), None)
        return f"the {card_label(device)}" if device is not None else f"GPU {parsed[1]}"

    def _refresh_gpu_status_line(self) -> None:
        """The plain line under the "Graphics card" row: what runs where now,
        and why anything fell back to the processor (task vx32)."""
        label = self._gpu_status_label
        if label is None:
            return
        try:
            text = gpu_plan_status(
                self._gpu_plan(),
                face_running=self.settings.face_mode == "live",
                voice_running=self.settings.tts_voice.startswith("local:"),
            )
        except Exception:  # noqa: BLE001 - a broken probe must not break the dialog
            text = ""
        label.set_text(text)
        label.set_visible(bool(text))

    def show_preferences(self) -> None:
        dialog = Adw.PreferencesDialog()
        dialog.set_title("Preferences")
        dialog.add_css_class("voxa-preferences")
        # Tall and moderately wide: every page fits without scrolling, and the
        # rows are not stretched into long, hard-to-scan lines.
        dialog.set_content_width(680)
        dialog.set_content_height(640)

        # Three pages with short names (long names are cut off in the page
        # switcher), each split into titled groups.
        general_page = Adw.PreferencesPage(title="General", icon_name="preferences-system-symbolic")

        appearance_group = Adw.PreferencesGroup(title="Appearance")
        general_page.add(appearance_group)
        appearance_row = Adw.ComboRow(
            title="Color scheme",
            subtitle="Follow the desktop, or always use light or dark",
        )
        appearance_row.set_model(Gtk.StringList.new(APPEARANCE_LABELS))
        appearance_row.set_selected(APPEARANCE_VALUES.index(self.settings.appearance))
        appearance_group.add(appearance_row)

        choices = character_choices()
        character_ids = [character_id for character_id, _label in choices]
        self._character_ids = character_ids
        character_row = Adw.ComboRow(
            title="Assistant character",
            subtitle="An avatar with its matching voice, or the Classic badge",
        )
        character_row.set_model(Gtk.StringList.new([label for _character_id, label in choices]))
        character_row.set_selected(
            character_ids.index(self.settings.character_id) if self.settings.character_id in character_ids else 0
        )
        appearance_group.add(character_row)

        conversation_group = Adw.PreferencesGroup(
            title="Conversation",
            description="Say the wake word, then your request. Voxa acts on it or answers aloud.",
        )
        general_page.add(conversation_group)
        wake_word_row = Adw.EntryRow(title="Wake word")
        wake_word_row.set_text(self.settings.wake_word)
        conversation_group.add(wake_word_row)
        auto_speak_row = Adw.SwitchRow(
            title="Speak answers aloud",
            subtitle="Read each reply out as soon as it is ready",
        )
        auto_speak_row.set_active(self.settings.auto_speak)
        conversation_group.add(auto_speak_row)
        # vx21: his own fact-base notes, read aloud as his before she answers.
        notes_row = Adw.SwitchRow(
            title="Read my notes aloud when they match",
            subtitle="When your fact base has notes that answer a question, she reads them first, as your notes",
        )
        notes_row.set_active(bool(self.settings.read_notes_aloud))
        conversation_group.add(notes_row)
        # Where the local weather, the local news and "near me" look (issue #101).
        location_group = Adw.PreferencesGroup(
            title="Location",
            description="A city or a latitude and longitude; empty works the place out from the network once a day",
        )
        general_page.add(location_group)
        location_row = Adw.EntryRow(title="Location")
        location_row.set_text(self.settings.home_location)
        location_group.add(location_row)
        dialog.add(general_page)

        speech_page = Adw.PreferencesPage(title="Speech", icon_name="audio-input-microphone-symbolic")

        listening_group = Adw.PreferencesGroup(title="Listening")
        speech_page.add(listening_group)
        mic_names = [device.name for device in self.devices] or ["Default microphone"]
        selected_mic = next(
            (index for index, device in enumerate(self.devices) if device.identifier == self.settings.microphone_id),
            0,
        )
        # The selected name is already shown in the row; the subtitle says what the
        # setting is for, and the tooltip carries the full name when it is cut off.
        mic_row = Adw.ComboRow(title="Microphone", subtitle="Used for dictation and conversation")
        mic_row.set_model(Gtk.StringList.new(mic_names))
        mic_row.set_factory(string_item_factory(wrap=False, width_chars=30))
        mic_row.set_list_factory(string_item_factory(wrap=True, width_chars=56))
        mic_row.set_selected(selected_mic)
        mic_row.set_tooltip_text(mic_names[selected_mic])

        def update_mic_tooltip(row, _property) -> None:
            row.set_tooltip_text(mic_names[min(row.get_selected(), len(mic_names) - 1)])

        mic_row.connect("notify::selected", update_mic_tooltip)
        listening_group.add(mic_row)

        # Task vdict5 (crhy/voxa#188, mirroring crhy/spaced#498): the microphone
        # input-shaping UI right under the Microphone row - a segmented live meter
        # with a peak hold and a "clipped" latch, a plain-words verdict, the
        # source's gain slider, and "Set level for me" with undo. The meter is fed
        # by the capture path's existing level tap, never a second capture stream.
        self._add_mic_level_rows(listening_group, mic_row)

        echo_modes = self._echo_mode_choices()
        echo_labels = {
            "dtln": "DTLN neural echo cancellation",
            "voxa": "Voxa's canceller",
            "aec3": "WebRTC AEC3 (recommended)",
            "webrtc": "WebRTC (GStreamer pipeline)",
            "off": "Off",
        }
        echo_choice = getattr(self.settings, "echo_mode", "aec3")
        if echo_choice not in echo_modes:
            echo_choice = next((m for m in ("aec3", "dtln", "voxa") if m in echo_modes), echo_modes[0])
        echo_row = Adw.ComboRow(
            title="Adaptive noise cancellation",
            subtitle=(
                "Removes the computer's own sound — Voxa's voice, music — from what she hears. "
                "Your voice is never altered. WebRTC AEC3 (recommended) keeps your words when you "
                "talk over her; without it the neural stage or Voxa's own canceller is used."
            ),
        )
        echo_row.set_model(Gtk.StringList.new([echo_labels[m] for m in echo_modes]))
        echo_row.set_selected(echo_modes.index(echo_choice))
        echo_row.connect("notify::selected", self._on_echo_row_changed)
        listening_group.add(echo_row)
        # #72 item 6: turn other apps down while she listens and answers.
        duck_row = Adw.SwitchRow(
            title="Turn music down when I say her name",
            subtitle="Other apps play quieter until she has answered, so she hears you over them",
        )
        duck_row.set_active(bool(getattr(self.settings, "duck_music_on_wake", True)))
        # Kept in the settings at once; the dialog's save on close writes them.
        duck_row.connect("notify::active", lambda row, _p: setattr(self.settings, "duck_music_on_wake", row.get_active()))
        listening_group.add(duck_row)
        # #72 item 11: measure this speaker and microphone, keep the canceller that works best here.
        calibrate_row = Adw.ActionRow(
            title="Calibrate hearing",
            subtitle="Plays a three-second test sound and picks the echo canceller that works best with this speaker and microphone",
        )
        calibrate_button = Gtk.Button(label="Calibrate", valign=Gtk.Align.CENTER)
        calibrate_button.connect("clicked", self._on_calibrate_hearing, calibrate_row, echo_row)
        calibrate_row.add_suffix(calibrate_button)
        listening_group.add(calibrate_row)

        whisper_subtitle = "Whisper size: smaller starts faster, larger hears more accurately"
        try:
            gpu, threads, ram = speechfit.detect()
            if "tiny" in self.settings.whisper_rtf:
                recommended = speechfit.choose(self.settings.whisper_rtf["tiny"], self.settings.whisper_rtf, gpu)
            else:
                recommended = speechfit.recommend_whisper(gpu, threads, ram)
            recommended_name = recommended[:1].upper() + recommended[1:]
            whisper_subtitle = f"Recommended for this computer: {recommended_name}. " + speechfit.explain(
                recommended, gpu, threads
            )
        except Exception as exc:
            logging.warning("speechfit preference fit failed: %s", exc)
        whisper_row = Adw.ComboRow(
            title="Recognition model",
            subtitle=whisper_subtitle,
        )
        whisper_model = Gtk.StringList.new(WHISPER_MODELS)
        whisper_row.set_model(whisper_model)
        try:
            whisper_row.set_selected(WHISPER_MODELS.index(self.settings.whisper_model))
        except ValueError:
            whisper_row.set_selected(1)
        listening_group.add(whisper_row)

        # vdict9 (crhy/voxa#188): the Voice section lists the designed LOCAL voices -
        # they speak from the bundled Kokoro weights with no network - with a Play-sample
        # button for the selected one and a one-time Download row for the voice whose
        # design is not speakable from the weights installed here. The Microsoft online
        # voices moved to their own opt-in group below: never the default (#188).
        voice_group = Adw.PreferencesGroup(
            title="Voice",
            description=(
                "Voxa's designed voices speak on this machine. The local voices need no "
                "network; a voice marked for download installs once, then works offline like the rest."
            ),
        )
        speech_page.add(voice_group)
        local_voices = [(label, voice_id) for label, voice_id in TTS_VOICES if voice_id.startswith("local:")]
        online_voices = [(label, voice_id) for label, voice_id in TTS_VOICES if not voice_id.startswith("local:")]
        voice_ids = [voice_id for _label, voice_id in local_voices]
        online_ids = [voice_id for _label, voice_id in online_voices]
        all_voice_ids = [voice_id for _label, voice_id in TTS_VOICES]
        # The one selection both pickers write: whichever voice was picked last is what
        # _save_preferences saves. A dict because the dialog closure outlives neither
        # picker's "selected" signal nor the dialog itself.
        voice_pick: dict[str, str] = {
            "id": self.settings.tts_voice if self.settings.tts_voice in all_voice_ids else voice_ids[0]
        }

        voice_row = Adw.ComboRow(title="Voice", subtitle="Designed locally — speaks with no network")
        voice_row.set_model(Gtk.StringList.new([label for label, _voice in local_voices]))
        voice_row.set_selected(
            voice_ids.index(voice_pick["id"]) if voice_pick["id"] in voice_ids else 0
        )

        def _on_local_voice_selected(row, _property) -> None:
            voice_pick["id"] = local_voices[min(row.get_selected(), len(local_voices) - 1)][1]
            _refresh_voice_download()

        voice_row.connect("notify::selected", _on_local_voice_selected)
        voice_group.add(voice_row)

        # Play-sample: the pre-rendered clip each designed voice shipped with
        # (voice-server/voices/<id>.wav), from whichever copy of the bundle is here.
        sample_row = Adw.ActionRow(title="Play sample", subtitle="Hear the voice selected above")
        sample_button = Gtk.Button(label="Play", valign=Gtk.Align.CENTER)

        def _play_selected_sample(_btn) -> None:
            voice_id = voice_pick["id"]
            if voice_id.startswith("local:"):
                sample = voice_sample_path(voice_id)
                if sample is not None and play_sample_file(sample, int(rate_row.get_value())):
                    return
                self._toast(f"No sample clip for {voice_id.split(':', 1)[-1]} is installed here.")
            else:
                self._toast("Online voices have no bundled sample; Voxa speaks with one on the next reply.")

        sample_button.connect("clicked", _play_selected_sample)
        sample_row.add_suffix(sample_button)
        voice_group.add(sample_row)

        # Download row: for the selected local voice that is NOT speakable from the
        # weights installed here (a fresh machine, or a design that needs the heavy
        # host engine). voiceinstall.install verifies the sha256, is cancellable and
        # installs atomically (INSTALL_SCRIPT unpacks into .new then moves it).
        download_row = Adw.ActionRow(title="Download", visible=False)
        download_button = Gtk.Button(label="Download", valign=Gtk.Align.CENTER)
        download_row.add_suffix(download_button)
        voice_group.add(download_row)
        voice_download_cancel = threading.Event()

        def _fetch_download_size_note() -> None:
            def worker() -> None:
                from . import voiceinstall

                try:
                    manifest = voiceinstall.fetch_manifest()
                    note = f"One-time download — about {manifest.download_bytes / 1e6:.0f} MB."
                except Exception:  # noqa: BLE001 - unreachable means "size unknown", not an error
                    note = "The voice server bundle is unreachable right now."
                idle(download_row.set_subtitle, note)

            threading.Thread(target=worker, name="voice-size", daemon=True).start()

        def _refresh_voice_download() -> None:
            voice_id = voice_pick["id"]
            if voice_id.startswith("local:") and not bundled_kokoro_voice(voice_id):
                download_row.set_visible(True)
                download_row.set_subtitle("Checking the bundle size…")
                _fetch_download_size_note()
            else:
                download_row.set_visible(False)

        def _start_voice_download(btn) -> None:
            from . import voiceinstall

            btn.set_sensitive(False)
            voice_download_cancel.clear()

            def on_progress(_fraction: float, text: str) -> None:
                if not voice_download_cancel.is_set():
                    idle(download_row.set_subtitle, text)

            def worker() -> None:
                try:
                    manifest = voiceinstall.fetch_manifest()
                except Exception:  # noqa: BLE001 - a dead network toasts, never crashes
                    idle(self._toast, "Could not reach the voice server bundle.")
                    idle(btn.set_sensitive, True)
                    return
                ok, error = voiceinstall.install(manifest, on_progress, voice_download_cancel)
                if ok:
                    idle(download_row.set_visible, False)
                    idle(self._toast, "The voice server is installed.")
                    idle(ensure_local_voice_server, voice_pick["id"])
                else:
                    if error and error != "Cancelled.":
                        idle(self._toast, error)
                    idle(btn.set_sensitive, True)

            threading.Thread(target=worker, name="voice-download", daemon=True).start()

        download_button.connect("clicked", _start_voice_download)
        dialog.connect("closed", lambda *_: voice_download_cancel.set())
        _refresh_voice_download()

        online_group = Adw.PreferencesGroup(
            title="Online voices (Microsoft)",
            description=(
                "Microsoft's online voices — an opt-in choice, never the default. "
                "They need a network connection; the local voices above do not."
            ),
        )
        speech_page.add(online_group)
        online_voice_row = Adw.ComboRow(title="Voice", subtitle="Choosing one here switches Voxa to it")
        online_voice_row.set_model(Gtk.StringList.new([label for label, _voice in online_voices]))
        online_voice_row.set_selected(
            online_ids.index(voice_pick["id"]) if voice_pick["id"] in online_ids else 0
        )

        def _on_online_voice_selected(row, _property) -> None:
            voice_pick["id"] = online_voices[min(row.get_selected(), len(online_voices) - 1)][1]

        online_voice_row.connect("notify::selected", _on_online_voice_selected)
        online_group.add(online_voice_row)

        def _sync_voice_from_character(row, _property) -> None:
            selected_index = row.get_selected()
            character_id = character_ids[min(selected_index, len(character_ids) - 1)]
            avatar = get_avatar(character_id)
            if avatar is None:
                return
            # vx17 + vdict9: a character speaks with its DESIGNED voice ("local:<id>");
            # Aoife's designed voice is Maggie's. The designed voice now ships with the
            # app, so it is the selection whenever the character has one designed.
            designed = f"local:{'maggie' if avatar.id == 'aoife' else avatar.id}"
            chosen = designed if designed in voice_ids else avatar.voice
            if chosen in voice_ids:
                voice_pick["id"] = chosen
                voice_row.set_selected(voice_ids.index(chosen))
                _refresh_voice_download()

        character_row.connect("notify::selected", _sync_voice_from_character)
        rate_row = Adw.SpinRow.new_with_range(80, 350, 5)
        rate_row.set_title("Speaking rate")
        rate_row.set_subtitle("Target words per minute for all voices")
        rate_row.set_value(self.settings.tts_rate)
        voice_group.add(rate_row)
        dialog.add(speech_page)

        ai_page = Adw.PreferencesPage(title="Local AI", icon_name="system-run-symbolic")

        ai_group = Adw.PreferencesGroup(
            title="Small brain",
            description="Answers quick questions on this machine.",
        )
        ai_page.add(ai_group)
        backend_row = Adw.ComboRow(
            title="Backend",
            subtitle="Voxa's bundled llama.cpp server, Ollama, or Strata",
        )
        backend_row.set_model(Gtk.StringList.new(["llama.cpp", "Ollama", "Strata"]))
        backend_row.set_selected({"llamacpp": 0, "ollama": 1, "strata": 2}.get(self.settings.ai_backend, 0))
        ai_group.add(backend_row)

        # "Graphics card" (crhy/voxa#9, task vx32): the cards this machine has,
        # plus the two choices that name none. Picking one writes settings.gpu_device -
        # the same key the voice command (gpu_choose/gpu_status) writes - and every
        # piece of Voxa's GPU work (High face, Whisper, the voice server, the small
        # brain) follows that card from its next start.
        gpu_row = Adw.ComboRow(title="Graphics card", subtitle=GPU_CHOICE_SUBTITLE)
        gpu_row.set_factory(string_item_factory(wrap=True, width_chars=30))
        gpu_row.set_list_factory(string_item_factory(wrap=True, width_chars=56))
        gpu_row.set_visible(self.settings.ai_backend != "strata")
        ai_group.add(gpu_row)
        self._gpu_row = gpu_row
        self._apply_gpu_choice_row(gpu_row)
        gpu_row.connect("notify::selected", lambda *_: self._remember_gpu_choice(gpu_row))

        # Task vx32: one plain line under the row says what runs where now and
        # why anything fell back to the processor.
        gpu_status_row = Adw.PreferencesRow()
        self._gpu_status_label = Gtk.Label(label="", xalign=0.0, wrap=True)
        self._gpu_status_label.add_css_class("dim-label")
        self._gpu_status_label.set_margin_top(4)
        self._gpu_status_label.set_margin_bottom(10)
        self._gpu_status_label.set_margin_start(12)
        self._gpu_status_label.set_margin_end(12)
        gpu_status_row.set_child(self._gpu_status_label)
        ai_group.add(gpu_status_row)
        # The row was applied before the label existed; fill the line now so
        # opening Preferences says what runs where right away.
        self._refresh_gpu_status_line()

        # The GGUF brain llama.cpp answers quick questions with: every downloaded
        # brain, the one matching settings.llamacpp_model selected. Rebuilt after
        # the "Manage brains…" dialog closes so a fresh download shows up at once.
        brain_combo = Adw.ComboRow(
            title="Brain",
            subtitle="The GGUF brain llama.cpp answers quick questions with",
        )
        brain_combo.set_visible(self.settings.ai_backend == "llamacpp")

        def downloaded_brains() -> list:
            return [model for model in smallbrain.BRAINS if smallbrain.path_for(model).is_file()]

        def refresh_brain_combo() -> None:
            # brain_combo.paths[i] is the GGUF item i stands for. A configured path
            # that is not a downloaded catalog brain (a GGUF of the user's own) stays
            # listed and selected, so saving never swaps it for another brain.
            present = downloaded_brains()
            labels = [model.label for model in present]
            paths = [str(smallbrain.path_for(model)) for model in present]
            current = self.settings.llamacpp_model
            if current and current not in paths:
                labels.append(f"Own brain: {current.rsplit('/', 1)[-1]}")
                paths.append(current)
            brain_combo.paths = paths
            brain_combo.set_model(Gtk.StringList.new(labels or ["No brain downloaded - use Manage brains"]))
            brain_combo.set_selected(paths.index(current) if current in paths else 0)

        refresh_brain_combo()
        ai_group.add(brain_combo)

        model_names = self.ollama_models or ["No models found"]
        ai_row = Adw.ComboRow(title="Ollama model", subtitle=self._hardware_summary)
        ai_row.set_model(Gtk.StringList.new(model_names))
        ai_row.set_factory(string_item_factory(wrap=False, width_chars=30))
        ai_row.set_list_factory(string_item_factory(wrap=True, width_chars=56))
        if self.settings.ollama_model in model_names:
            ai_row.set_selected(model_names.index(self.settings.ollama_model))
        ai_group.add(ai_row)

        llamacpp_row = Adw.EntryRow(title="Server address")
        llamacpp_row.set_text(self.settings.llamacpp_url)
        ai_group.add(llamacpp_row)

        endpoint_row = Adw.EntryRow(title="Ollama address")
        endpoint_row.set_text(self.settings.ollama_url)
        ai_group.add(endpoint_row)

        strata_row = Adw.EntryRow(title="Strata address")
        strata_row.set_text(self.settings.strata_url)
        ai_group.add(strata_row)

        brain_row = Adw.ActionRow(
            title="Download or remove brains",
            subtitle="Small local GGUF brains run through Voxa's bundled llama.cpp server",
        )
        brain_row.set_visible(self.settings.ai_backend == "llamacpp")

        # The brain manager re-opens itself after Use/Remove, so every manager
        # instance (not just the first) rebuilds this combo when it closes.
        self._brain_combo_on_close = refresh_brain_combo
        brain_button = Gtk.Button(label="Manage brains…", valign=Gtk.Align.CENTER)
        brain_button.connect("clicked", lambda *_: self._show_brain_manager())
        brain_row.add_suffix(brain_button)
        ai_group.add(brain_row)

        # The Ollama choices come straight after the model server group, at the top
        # of the Local AI menu (crhy/voxa#27). The groups always exist so switching
        # the backend updates this dialog.
        ollama_group = Adw.PreferencesGroup(title="Ollama")
        ollama_group.set_visible(self.settings.ai_backend == "ollama")
        ai_page.add(ollama_group)
        install_row = Adw.ActionRow(
            title="Install or update Ollama",
            subtitle=(
                # vx23b: the subtitle says where the install actually lands.
                "Checks the official Ollama release against the SHA-256 it publishes and installs into Voxa's own data folder: no administrator password"
                if is_flatpak()
                else "Checks the official Ollama release against the SHA-256 it publishes and installs into ~/.local: no administrator password"
            ),
        )
        install_button = Gtk.Button(label="Install", valign=Gtk.Align.CENTER)
        install_button.connect("clicked", lambda *_: self._start_ollama_install())
        install_row.add_suffix(install_button)
        ollama_group.add(install_row)

        manage_row = Adw.ActionRow(title="Pull or remove models")
        manage_button = Gtk.Button(label="Manage models…", valign=Gtk.Align.CENTER)
        manage_button.connect("clicked", lambda *_: self._show_model_manager())
        manage_row.add_suffix(manage_button)
        ollama_group.add(manage_row)

        answers_group = Adw.PreferencesGroup(title="Answers")
        ai_page.add(answers_group)
        web_search_row = Adw.ComboRow(
            title="Web search",
            subtitle="Sends the question text to DuckDuckGo when the answer needs facts from outside the model",
        )
        web_search_row.set_model(Gtk.StringList.new(WEB_SEARCH_LABELS))
        web_search_row.set_selected(WEB_SEARCH_VALUES.index(self.settings.web_search))
        answers_group.add(web_search_row)

        # crhy/voxa#137 (vx01): connecting a corporate big brain is made "super easy".
        # The provider choice says where detailed turns are answered; the one key
        # field keeps whatever is pasted into the system keyring (voxa/agent/
        # secrets.py) and NEVER shows it again: after a save the row reads "key saved"
        # and the entry is cleared. The key is never logged or spoken.
        big_group = Adw.PreferencesGroup(
            title="Big brain",
            description="Where detailed or multi-step questions are answered, by a stronger model.",
        )
        ai_page.add(big_group)

        big_enabled_row = Adw.SwitchRow(
            title="Use a big brain",
            subtitle="Answer detailed or multi-step questions with a stronger model",
        )
        big_enabled_row.set_active(bool(self.settings.big_brain_enabled))
        big_group.add(big_enabled_row)

        provider_row = Adw.ComboRow(
            title="Answers from",
            subtitle="Your local server, Anthropic's Claude, OpenAI's ChatGPT, Google's Gemini, or your company's own AI",
        )
        provider_row.set_model(Gtk.StringList.new(BIG_BRAIN_PROVIDER_LABELS))
        provider_row.set_selected(
            BIG_BRAIN_PROVIDER_VALUES.index(self.settings.big_brain_provider)
            if self.settings.big_brain_provider in BIG_BRAIN_PROVIDER_VALUES
            else 0
        )
        big_group.add(provider_row)

        big_url_row = Adw.EntryRow(title="Server address")
        big_url_row.set_text(self.settings.big_brain_url)
        big_group.add(big_url_row)

        big_local_model_row = Adw.EntryRow(title="Model")
        big_local_model_row.set_text(self.settings.big_brain_model)
        # vx03: rhY saw an empty field and did not know what to type; say what
        # empty means, and offer the server's own answer in a picker suffix.
        big_local_model_row.set_tooltip_text("Empty: the server's default model")

        big_model_picker = Gtk.DropDown()
        big_models_applying = [False]

        picker_factory = Gtk.SignalListItemFactory()

        def pick_row_setup(_factory, list_item) -> None:
            list_item.set_child(Gtk.Label())

        def pick_row_bind(_factory, list_item) -> None:
            text = str(list_item.get_item())
            label = list_item.get_child()
            label.set_text(text)
            label.set_sensitive(text != _BIG_SERVER_DOWN)

        picker_factory.connect("setup", pick_row_setup)
        picker_factory.connect("bind", pick_row_bind)
        big_model_picker.set_factory(picker_factory)

        def pick_big_model(_picker, _pspec) -> None:
            # A chosen id belongs in the entry; the server-down item is painted
            # insensitive and guarded anyway. Setting a new list auto-selects
            # its first id, which is not the user choosing anything.
            if big_models_applying[0]:
                return
            model = big_model_picker.get_model()
            index = big_model_picker.get_selected()
            if model is None or not 0 <= index < model.get_n_items():
                return
            text = model.get_string(index)
            if text == _BIG_SERVER_DEFAULT:
                big_local_model_row.set_text("")
            elif text and text != _BIG_SERVER_DOWN:
                big_local_model_row.set_text(text)

        big_model_picker.connect("notify::selected-item", pick_big_model)
        big_local_model_row.add_suffix(big_model_picker)
        big_group.add(big_local_model_row)

        big_claude_model_row = Adw.EntryRow(title="Model")
        big_claude_model_row.set_text(self.settings.big_brain_claude_model)
        big_group.add(big_claude_model_row)

        big_effort_row = Adw.ComboRow(title="Effort", subtitle="How much Claude thinks before answering")
        big_effort_row.set_model(Gtk.StringList.new(list(BIG_BRAIN_CLAUDE_EFFORTS)))
        try:
            big_effort_row.set_selected(list(BIG_BRAIN_CLAUDE_EFFORTS).index(self.settings.big_brain_claude_effort))
        except ValueError:
            big_effort_row.set_selected(0)
        big_group.add(big_effort_row)

        big_openai_model_row = Adw.EntryRow(title="Model")
        big_openai_model_row.set_text(self.settings.big_brain_openai_model)
        big_group.add(big_openai_model_row)

        # vc137 (crhy/voxa#137): Google's Gemini speaks OpenAI's language at Google's
        # own address, so it needs only a model; "My company's AI" is that address and
        # a model, both typed by the user.
        big_gemini_model_row = Adw.EntryRow(title="Model")
        big_gemini_model_row.set_text(self.settings.big_brain_gemini_model)
        big_group.add(big_gemini_model_row)

        big_custom_url_row = Adw.EntryRow(title="Company AI address")
        big_custom_url_row.set_text(self.settings.big_brain_custom_url)
        big_custom_url_row.set_tooltip_text("The OpenAI-compatible address of your company's AI, ending in /v1")
        big_group.add(big_custom_url_row)

        big_custom_model_row = Adw.EntryRow(title="Model")
        big_custom_model_row.set_text(self.settings.big_brain_custom_model)
        big_group.add(big_custom_model_row)

        secret_store = default_store()
        key_row = Adw.EntryRow(title="API key")
        # This libadwaita EntryRow has no subtitle: the status rides as a suffix label.
        key_note = Gtk.Label()
        key_row.add_suffix(key_note)

        def _big_secret_name() -> str:
            provider = BIG_BRAIN_PROVIDER_VALUES[min(provider_row.get_selected(), 4)]
            if provider == "claude":
                return "anthropic api key"
            return KEYED_PROVIDERS[provider][3]

        key_page_row = Adw.ActionRow(title="Get a key")
        key_page_button = Gtk.LinkButton(label="Get a key", valign=Gtk.Align.CENTER)
        key_page_row.add_suffix(key_page_button)
        key_page_row.set_activatable_widget(key_page_button)
        big_group.add(key_page_row)

        def update_key_page(*_args) -> None:
            # One button, and it opens the page where the chosen provider makes its key.
            provider = BIG_BRAIN_PROVIDER_VALUES[min(provider_row.get_selected(), 4)]
            key_page_button.set_uri(BIG_BRAIN_KEY_PAGES.get(provider, ""))

        update_key_page()
        provider_row.connect("notify::selected", update_key_page)

        def _check_big_brain_key(*_args) -> None:
            """Keep the pasted key, then say in one plain sentence whether it works."""
            pasted = key_row.get_text().strip()
            provider = BIG_BRAIN_PROVIDER_VALUES[min(provider_row.get_selected(), 4)]
            if pasted:
                kept = secret_store.store(_big_secret_name(), pasted)
                # The value is never echoed, logged or spoken: the entry is cleared the
                # moment it is kept, and only the keyring holds it.
                key_row.set_text("")
                if not kept.ok:
                    key_note.set_text("could not be kept in your keyring")
                    return
            if provider == "local":
                key_note.set_text("a local server needs no key")
                return
            key_note.set_text("checking…")
            # The check asks with what is on screen now, not with what was saved last:
            # the same values the dialog writes when it closes.
            settings = self.settings
            settings.big_brain_provider = provider
            settings.big_brain_gemini_model = big_gemini_model_row.get_text().strip()
            settings.big_brain_custom_url = big_custom_url_row.get_text().strip()
            settings.big_brain_custom_model = big_custom_model_row.get_text().strip()

            def worker() -> None:
                ok, sentence = check_big_brain(settings)
                idle(lambda: key_note.set_text(sentence))

            threading.Thread(target=worker, name="big-brain-key-check", daemon=True).start()

        # Pasting a key and pressing Enter is the whole flow (#137): the key goes to the
        # keyring and Voxa answers at once whether the brain takes it.
        key_row.connect("entry-activated", _check_big_brain_key)

        key_note.set_text(
            "key saved"
            if self.settings.big_brain_provider in KEYED_PROVIDERS and secret_store.lookup(_big_secret_name())
            else "paste a key; it goes to your keyring, never to a file"
        )
        big_group.add(key_row)

        review_row = Adw.SwitchRow(
            title="Cloud big brain reviews small answers",
            subtitle=(
                "Off: the small brain's answers stay on this machine. On: the background "
                "check sends every small-brain answer to the paid API above, and pays for it."
            ),
        )
        review_row.set_active(bool(self.settings.big_brain_review_cloud))
        big_group.add(review_row)

        def update_big_rows(*_args) -> None:
            # Turning the big brain off hides every row but the switch; the address,
            # model and effort rows follow whichever provider answers.
            enabled = big_enabled_row.get_active()
            provider = BIG_BRAIN_PROVIDER_VALUES[min(provider_row.get_selected(), 4)]
            local, claude, openai, gemini, custom = (
                provider == "local",
                provider == "claude",
                provider == "openai",
                provider == "gemini",
                provider == "custom",
            )
            cloud = provider != "local"
            provider_row.set_visible(enabled)
            big_url_row.set_visible(enabled and local)
            big_local_model_row.set_visible(enabled and local)
            big_claude_model_row.set_visible(enabled and claude)
            big_effort_row.set_visible(enabled and claude)
            big_openai_model_row.set_visible(enabled and openai)
            big_gemini_model_row.set_visible(enabled and gemini)
            big_custom_url_row.set_visible(enabled and custom)
            big_custom_model_row.set_visible(enabled and custom)
            key_page_row.set_visible(enabled and cloud and provider in BIG_BRAIN_KEY_PAGES)
            key_row.set_visible(enabled and cloud)
            review_row.set_visible(enabled and cloud)

        provider_row.connect("notify::selected", update_big_rows)
        big_enabled_row.connect("notify::active", update_big_rows)
        update_big_rows()

        # vx03: ask the Local big-brain server which models IT has. The answer
        # comes from a worker thread (timeout 3), so opening Preferences never
        # waits on a dead server; a new address re-queries on Enter or when the
        # address row loses focus.
        big_models_alive = [True]
        dialog.connect("closed", lambda *_args: big_models_alive.__setitem__(0, False))
        big_models_generation = [0]

        def show_big_models(generation: int, ids: list | None) -> None:
            if generation != big_models_generation[0] or not big_models_alive[0]:
                return
            big_models_applying[0] = True
            # A DropDown always has a selection and re-picking it changes nothing,
            # so the list leads with "Server default" and starts on the item that
            # matches the entry: every model id, even a server's only one, is a
            # real choice.
            items = [_BIG_SERVER_DEFAULT] + [str(model_id) for model_id in ids] if ids else [_BIG_SERVER_DOWN]
            big_model_picker.set_model(Gtk.StringList.new(items))
            current = big_local_model_row.get_text().strip()
            big_model_picker.set_selected(items.index(current) if current in items[1:] else 0)
            big_models_applying[0] = False

        def query_big_models(*_args) -> None:
            big_models_generation[0] += 1
            generation = big_models_generation[0]
            url = big_url_row.get_text().strip()

            def worker() -> None:
                try:
                    ids = OpenAICompatibleClient(url, "", "").list_models(timeout=3)
                except Exception:  # an answerless picker says so itself, once
                    ids = None
                idle(show_big_models, generation, ids)

            threading.Thread(target=worker, name="big-brain-models", daemon=True).start()

        # this libadwaita EntryRow has no "activated"; its internal entry's Enter
        # arrives as "entry-activated".
        big_url_row.connect("entry-activated", query_big_models)
        address_focus = Gtk.EventControllerFocus()
        address_focus.connect("leave", query_big_models)
        big_url_row.add_controller(address_focus)
        query_big_models()

        def update_backend_rows(*_):
            # Same rules as above, in the order the page now shows them.
            selected = backend_row.get_selected()
            llamacpp_row.set_visible(selected == 0)
            endpoint_row.set_visible(selected == 1)
            strata_row.set_visible(selected == 2)
            ai_row.set_visible(selected == 1)
            ollama_group.set_visible(selected == 1)
            # Strata answers from elsewhere, so the card choice only applies to
            # the servers Voxa starts itself; the row hides itself for it.
            gpu_row.set_visible(selected != 2)
            brain_combo.set_visible(selected == 0)
            brain_row.set_visible(selected == 0)

        backend_row.connect("notify::selected", update_backend_rows)
        # Initial visibility comes from the SAME mapping the user's backend
        # switch uses, not from six per-backend name checks (#138).
        update_backend_rows()
        dialog.add(ai_page)

        # vrep0r: VoxaTest ships beside Voxa; this is its one-click install or launch.
        help_page = Adw.PreferencesPage(title="Help", icon_name="help-symbolic")
        help_group = Adw.PreferencesGroup(
            title="VoxaTest",
            description=(
                "The test bench for Voxa's hearing, speech and conversation, "
                "installed from the signed spaced-github remote."
            ),
        )
        help_page.add(help_group)
        test_installed = voxatest_install.voxatest_installed()
        voxatest_row = Adw.ActionRow(
            title="VoxaTest",
            subtitle="Install the VoxaTest Flatpak, or open it when it is already installed",
        )
        voxatest_button = Gtk.Button(
            label=voxatest_install.button_label(test_installed),
            valign=Gtk.Align.CENTER,
        )
        voxatest_button.connect("clicked", lambda *_: self.show_voxatest())
        voxatest_row.add_suffix(voxatest_button)
        help_group.add(voxatest_row)
        if not test_installed:
            download = Adw.ActionRow(
                title="Download VoxaTest from GitHub",
                subtitle="Manual installation for x86_64 if the catalog package is unavailable",
            )
            link = Gtk.LinkButton(
                uri=voxatest_install.VOXATEST_RELEASE_URL, label="GitHub", valign=Gtk.Align.CENTER,
            )
            download.add_suffix(link)
            download.set_activatable_widget(link)
            help_group.add(download)
        trouble_group = Adw.PreferencesGroup(title="Troubleshooting")
        help_page.add(trouble_group)
        trace_row = Adw.SwitchRow(
            title="Keep what she hears for one hour",
            subtitle="Saves the words, and short recordings of speech not meant for her, on this computer. "
                     "Turns itself off.",
        )
        trace_row.set_active(speechtrace.on(self.settings))
        trace_row.connect("notify::active", self._on_trace_speech_switched)
        trouble_group.add(trace_row)
        dialog.add(help_page)

        dialog.connect(
            "closed",
            self._save_preferences,
            appearance_row,
            whisper_row,
            mic_row,
            echo_row,
            backend_row,
            ai_row,
            llamacpp_row,
            endpoint_row,
            strata_row,
            auto_speak_row,
            notes_row,
            web_search_row,
            wake_word_row,
            character_row,
            location_row,
            voice_pick,
            rate_row,
            provider_row,
            key_row,
            key_note,
            review_row,
            brain_combo,
            big_enabled_row,
            big_url_row,
            big_local_model_row,
            big_claude_model_row,
            big_effort_row,
            big_openai_model_row,
            big_gemini_model_row,
            big_custom_url_row,
            big_custom_model_row,
        )
        # The mic-level meter's poller and widgets belong to this dialog only.
        dialog.connect("closed", self._stop_mic_level_ui)
        dialog.present(self)
    def _on_calibrate_hearing(self, button, row, echo_row) -> None:
        """Play the probe, measure every canceller, select the best one (#72 item 11)."""
        import threading

        from . import echo, hearingcal

        button.set_sensitive(False)
        row.set_subtitle("Listening to the test sound…")
        mic_id = getattr(self.settings, "microphone_id", "")

        def work() -> None:
            try:
                source = echo.source_for(mic_id) if mic_id else None
                code, sink = echo._pactl("get-default-sink")  # noqa: SLF001 - read-only
                played = hearingcal.probe()
                recorded = hearingcal.play_and_record(played, source)
                result = hearingcal.evaluate(
                    recorded, played, pair=hearingcal.pair_key(sink if code == 0 else "", source or mic_id)
                )
            except Exception as exc:  # noqa: BLE001 - a failed calibration changes nothing
                result = hearingcal.Calibration("", 0.0, "", {}, note=f"Calibration failed: {exc}")
            GLib.idle_add(done, result)

        def done(result) -> bool:
            button.set_sensitive(True)
            row.set_subtitle(result.summary())
            if result.best_mode:
                self.settings.hearing_calibration[result.pair] = result.as_dict()
                modes = self._echo_mode_choices()
                if result.best_mode in modes:
                    echo_row.set_selected(modes.index(result.best_mode))
                    self.settings.echo_mode = result.best_mode
                    self.settings.echo_mode_user_picked = True
            return False

        threading.Thread(target=work, name="voxa-calibrate", daemon=True).start()

    def _save_preferences(
        self,
        _dialog,
        appearance_row,
        whisper_row,
        mic_row,
        echo_row,
        backend_row,
        ai_row,
        llamacpp_row,
        endpoint_row,
        strata_row,
        auto_speak_row,
        notes_row,
        web_search_row,
        wake_word_row,
        character_row,
        location_row,
        voice_pick,
        rate_row,
        provider_row,
        key_row,
        key_note,
        review_row,
        brain_combo,
        big_enabled_row,
        big_url_row,
        big_local_model_row,
        big_claude_model_row,
        big_effort_row,
        big_openai_model_row,
        big_gemini_model_row,
        big_custom_url_row,
        big_custom_model_row,
    ) -> None:
        new_whisper = WHISPER_MODELS[whisper_row.get_selected()]
        if new_whisper != self.settings.whisper_model:
            # vdict1 (issue #188): the user picked this Whisper model by hand. The
            # GPU auto-upgrade only ever replaces an untouched default, never a
            # choice, so the marker is set here and the saved config carries it.
            self.settings.whisper_user_picked = True
        heavy_note = ""
        try:
            gpu, _threads, _ram = speechfit.detect()
            if speechfit.is_too_heavy(new_whisper, gpu):
                heavy_name = new_whisper[:1].upper() + new_whisper[1:]
                heavy_note = (
                    f"{heavy_name} is heavy for this computer; dictation may lag. "
                    "Base is the comfortable choice."
                )
        except Exception as exc:
            logging.warning("speechfit save fit failed: %s", exc)
        if self.devices:
            device = self.devices[min(mic_row.get_selected(), len(self.devices) - 1)]
            self.settings.microphone_id = device.identifier
            self.settings.microphone_name = device.name
        self.settings.ai_backend = {0: "llamacpp", 1: "ollama", 2: "strata"}.get(
            backend_row.get_selected(), "llamacpp"
        )
        # The ComboRow's index 1 IS the Ollama backend; ask the row, not the name
        # (the backend was just set from the very same index two lines up).
        if backend_row.get_selected() == 1 and self.ollama_models:
            picked = self.ollama_models[min(ai_row.get_selected(), len(self.ollama_models) - 1)]
            if picked != self.settings.ollama_model:
                # vdict0: the user changed the model by hand; the default-brain
                # migration only ever replaces an untouched old default.
                self.settings.ollama_model_user_picked = True
            self.settings.ollama_model = picked
        # The Brain combo, only when llama.cpp is the backend, writes the GGUF the
        # small brain thinks with. The placeholder item ("No brain downloaded")
        # matches no brain, so it leaves the configured path untouched.
        brain_selected = brain_combo.get_selected()
        brain_paths = getattr(brain_combo, "paths", [])
        if self.settings.ai_backend == "llamacpp" and 0 <= brain_selected < len(brain_paths):
            picked = brain_paths[brain_selected]
            if picked != self.settings.llamacpp_model:
                self.settings.llamacpp_model_user_picked = True
            self.settings.llamacpp_model = picked
        self.settings.llamacpp_url = llamacpp_row.get_text().strip()
        self.settings.ollama_url = endpoint_row.get_text().strip()
        self.settings.strata_url = strata_row.get_text().strip()
        # vx01: the big brain's provider, its keyring key, and the review opt-in.
        # vc137: the choice is the picker's own list, so a new brain needs no new map.
        self.settings.big_brain_provider = BIG_BRAIN_PROVIDER_VALUES[
            min(provider_row.get_selected(), len(BIG_BRAIN_PROVIDER_VALUES) - 1)
        ]
        self.settings.big_brain_review_cloud = review_row.get_active()
        # vx02: the big brain switch and its per-provider address/model/effort rows.
        self.settings.big_brain_enabled = big_enabled_row.get_active()
        self.settings.big_brain_url = big_url_row.get_text().strip()
        self.settings.big_brain_model = big_local_model_row.get_text().strip()
        self.settings.big_brain_claude_model = big_claude_model_row.get_text().strip()
        self.settings.big_brain_claude_effort = list(BIG_BRAIN_CLAUDE_EFFORTS)[
            min(big_effort_row.get_selected(), len(BIG_BRAIN_CLAUDE_EFFORTS) - 1)
        ]
        self.settings.big_brain_openai_model = big_openai_model_row.get_text().strip()
        self.settings.big_brain_gemini_model = big_gemini_model_row.get_text().strip()
        self.settings.big_brain_custom_url = big_custom_url_row.get_text().strip()
        self.settings.big_brain_custom_model = big_custom_model_row.get_text().strip()
        pasted_key = key_row.get_text().strip()
        provider = self.settings.big_brain_provider
        if pasted_key and provider in KEYED_PROVIDERS:
            secret_name = "anthropic api key" if provider == "claude" else KEYED_PROVIDERS[provider][3]
            kept = default_store().store(secret_name, pasted_key)
            # The value is never echoed, logged or spoken: the row only ever says
            # "key saved", and the entry is cleared the moment it is kept.
            key_row.set_text("")
            key_note.set_text("key saved" if kept.ok else "could not be kept in your keyring")
        self.settings.auto_speak = auto_speak_row.get_active()
        self.settings.read_notes_aloud = notes_row.get_active()
        echo_modes = self._echo_mode_choices()
        self.settings.echo_mode = echo_modes[min(echo_row.get_selected(), len(echo_modes) - 1)]
        self.settings.echo_mode_user_picked = True
        self.settings.web_search = WEB_SEARCH_VALUES[min(web_search_row.get_selected(), len(WEB_SEARCH_VALUES) - 1)]
        self.settings.wake_word = wake_word_row.get_text().strip()
        wakelabel.set_wake(self.settings.wake_word)
        self.settings.home_location = location_row.get_text().strip()
        self.shell._apply_state(self.assistant_model.state, self.assistant_model.detail)
        self.settings.appearance = APPEARANCE_VALUES[appearance_row.get_selected()]
        self.settings.character_id = self._character_ids[
            min(character_row.get_selected(), len(self._character_ids) - 1)
        ]
        previous_voice = self.settings.tts_voice
        self.settings.tts_voice = voice_pick["id"]
        if self.settings.tts_voice != previous_voice:
            # vdict9 (#188): the selection changed in this dialog, so it is the user's
            # explicit choice and the untouched-default voice migration never overrides
            # it again (the same marker discipline as vdict1's whisper_user_picked).
            self.settings.tts_voice_user_picked = True
        ensure_local_voice_server(self.settings.tts_voice)  # vx19: picking Maggie supervises her server
        self.settings.tts_rate = int(rate_row.get_value())
        self.config_store.save(self.settings)
        # A provider or key that just changed takes effect at once: forget the
        # cached availability probe (a saved key is not there until the probe re-reads it).
        big_brain = getattr(self, "_big_brain", None)
        if big_brain is not None:
            big_brain.invalidate()
        self._apply_appearance()
        assistant_view = getattr(self.shell, "assistant_view", None)
        if assistant_view is not None:
            assistant_view.set_character(self.settings.character_id)
        if new_whisper != self.settings.whisper_model:
            self._load_whisper(new_whisper)
        if heavy_note:
            self._toast(heavy_note)
        self._refresh_ollama_models()
        # Keep the main-shell backend dropdown in step with what was just saved.
        self.shell.set_backend(self.settings.ai_backend)
        # The row goes away with the dialog; hardware detection must not write to
        # a destroyed widget afterwards. Same for the brain combo rebuild hook.
        self._gpu_row = None
        self._gpu_status_label = None
        self._brain_combo_on_close = None
        # Task vx32: a card picked here reaches the models at their next start;
        # nothing already running is restarted, and Voxa itself never is.

    # ------------------------------------------------------------------
    # Task vdict5 (crhy/voxa#188): microphone input shaping in Preferences,
    # mirroring crhy/spaced#498 - the numbers live in voxa/miclevel.py so the
    # Spaced Sound Manager and Voxa never disagree. The meter is fed by the
    # capture path's existing level tap (MainWindow._queue_level), never a
    # second capture stream, and every write touches only the selected
    # source's volume - never while she is speaking, never over a level the
    # user set by hand.
    # ------------------------------------------------------------------

    def _add_mic_level_rows(self, group: Adw.PreferencesGroup, mic_row: Adw.ComboRow) -> None:
        """Build the mic-level rows under the Microphone row and start their poller."""
        meter = Gtk.DrawingArea()
        meter.set_content_height(26)
        meter.set_hexpand(True)
        meter.set_draw_func(self._draw_mic_meter)
        meter.set_tooltip_text(
            "Live input level in dBFS: green up to -18, yellow to -6, red to 0 (crhy/spaced#498)")

        gain = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL,
            miclevel.MIN_SOURCE_PERCENT, miclevel.MAX_SOURCE_PERCENT, 1,
        )
        gain.set_hexpand(True)
        gain.set_tooltip_text("This microphone's input gain - the sound source's own volume")
        gain.set_draw_value(True)
        gain.set_value_pos(Gtk.PositionType.RIGHT)
        gain.connect("value-changed", self._on_mic_gain_changed)

        meter_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        meter_box.set_margin_top(6)
        meter_box.set_margin_bottom(8)
        meter_box.set_margin_start(12)
        meter_box.set_margin_end(12)
        meter_box.append(meter)
        meter_box.append(gain)
        meter_row = Adw.PreferencesRow()
        meter_row.set_child(meter_box)
        group.add(meter_row)

        verdict = Gtk.Label(label="", xalign=0.0, wrap=True)
        verdict.add_css_class("dim-label")
        verdict.set_hexpand(True)
        warnings = Gtk.Label(label="", xalign=0.0, wrap=True)
        warnings.add_css_class("dim-label")
        warnings.set_visible(False)
        clip_reset = Gtk.Button(label="clipped — reset")
        clip_reset.set_tooltip_text(
            "The meter peaked at full scale. Click to clear the clipped light and the peak hold.")
        clip_reset.add_css_class("error")
        clip_reset.set_visible(False)
        clip_reset.connect("clicked", self._on_reset_mic_peak)
        verdict_line = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        verdict_line.append(verdict)
        verdict_line.append(clip_reset)
        verdict_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        verdict_box.set_margin_top(2)
        verdict_box.set_margin_bottom(6)
        verdict_box.set_margin_start(12)
        verdict_box.set_margin_end(12)
        verdict_box.append(verdict_line)
        verdict_box.append(warnings)
        verdict_row = Adw.PreferencesRow()
        verdict_row.set_child(verdict_box)
        group.add(verdict_row)

        set_button = Gtk.Button(label="Set level for me")
        set_button.set_tooltip_text(
            "Talk normally for 5 seconds; Voxa measures this microphone and sets its volume "
            "so your voice peaks in the top of yellow, and you can undo it")
        set_button.connect("clicked", self._on_set_level_for_me)
        stop_button = Gtk.Button(label="Stop")
        stop_button.set_tooltip_text("Stop measuring - nothing is changed")
        stop_button.set_visible(False)
        stop_button.connect("clicked", self._on_stop_mic_level_measure)
        undo_button = Gtk.Button(label="Undo")
        undo_button.set_tooltip_text("Put the microphone's volume back to what it was")
        undo_button.set_visible(False)
        undo_button.connect("clicked", self._on_undo_mic_level)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.append(set_button)
        buttons.append(stop_button)
        buttons.append(undo_button)
        result = Gtk.Label(
            label="Talk normally for 5 seconds; I will set this microphone's volume "
                  "so your voice peaks in the top of yellow.",
            xalign=0.0, wrap=True,
        )
        result.add_css_class("dim-label")
        action_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        action_box.set_margin_top(4)
        action_box.set_margin_bottom(8)
        action_box.set_margin_start(12)
        action_box.set_margin_end(12)
        action_box.append(buttons)
        action_box.append(result)
        action_row = Adw.PreferencesRow()
        action_row.set_child(action_box)
        group.add(action_row)

        self._mic_level_ui = {
            "mic_row": mic_row,
            "meter": meter,
            "gain": gain,
            "verdict": verdict,
            "warnings": warnings,
            "clip_reset": clip_reset,
            "set_button": set_button,
            "stop_button": stop_button,
            "undo_button": undo_button,
            "result": result,
            "clip_latch": miclevel.ClipLatch(),
            "level_dbfs": miclevel.METER_FLOOR_DBFS,
            "peak_dbfs": miclevel.METER_FLOOR_DBFS,
            "live": False,
            "measuring": False,
            "measurement": None,
            "measure_ends": 0.0,
            "undo_percent": None,
            "undo_channels": None,
            "source": None,
            "gain_updating": False,
            "gain_moved": False,
            "paused_by_me": False,
            "mic_id_at_start": None,
            "boost_answer": None,
            "pending_boost": None,
            "last_verdict": None,
            "last_warnings": None,
            "tick_source": GLib.timeout_add(50, self._mic_level_tick),
        }
        mic_row.connect("notify::selected", lambda *_: self._refresh_mic_level_gain())
        self._refresh_mic_level_gain()

    def _mic_level_mic_id(self) -> str:
        """The microphone selected in this dialog - the one the level UI reads and writes."""
        ui = getattr(self, "_mic_level_ui", None)
        row = ui.get("mic_row") if ui is not None else None
        if row is not None and self.devices:
            device = self.devices[min(row.get_selected(), len(self.devices) - 1)]
            if device.identifier:
                return device.identifier
        return self.settings.microphone_id or ""

    def _refresh_mic_level_gain(self) -> None:
        """Read the selected source's current volume and mute state into the gain slider."""
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None:
            return
        mic_id = self._mic_level_mic_id()
        ui["source"] = miclevel.source_for(mic_id) if mic_id else None
        percent = miclevel.read_source_volume(ui["source"]) if ui["source"] else None
        if percent is None:
            percent = (miclevel.stored_level(mic_id, self.settings.mic_levels)
                       .get("volume_percent") or 100)
        muted = miclevel.read_source_mute(ui["source"]) if ui["source"] else None
        ui["gain_updating"] = True
        ui["gain"].set_value(percent)
        ui["gain_updating"] = False
        self._update_mic_level_warnings(percent, muted)

    def _update_mic_level_warnings(self, percent: int | None, muted: bool | None) -> None:
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None:
            return
        text = "  ·  ".join(miclevel.level_warnings(percent, muted))
        if text == ui.get("last_warnings"):
            return
        ui["last_warnings"] = text
        ui["warnings"].set_text(text)
        ui["warnings"].set_visible(bool(text))

    def _on_trace_speech_switched(self, row, _property) -> None:
        self.settings.trace_speech_until = time.time() + speechtrace.SECONDS if row.get_active() else 0.0
        self.config_store.save(self.settings)

    def _on_mic_gain_changed(self, scale: Gtk.Scale) -> None:
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None or ui.get("gain_updating"):
            return
        percent = int(round(scale.get_value()))
        if ui.get("measuring"):
            # A manual gain change during the sample stops it without writing (#192);
            # the tick sees the flag and ends the measurement.
            ui["gain_moved"] = True
        mic_id = self._mic_level_mic_id()
        source = ui.get("source") or (miclevel.source_for(mic_id) if mic_id else None)
        ui["source"] = source
        if source and miclevel.write_source_volume(source, percent):
            # The user moved the gain by hand: this microphone's level is theirs now,
            # and no automatic change may touch it again (miclevel.user_owns_level).
            miclevel.note_user_change(mic_id, self.settings.mic_levels, percent)
            ui["undo_percent"] = None
            ui["undo_button"].set_visible(False)
        self._update_mic_level_warnings(
            percent, miclevel.read_source_mute(source) if source else None)

    def _mic_level_tick(self) -> bool:
        """The mic-level poller: feeds the meter from the capture path's level tap.

        The meter's numbers are the ones MainWindow._queue_level already keeps from
        the listening pipeline - the chunk's RMS level and its loudest sample. The
        "Set level for me" measurement (#192) is a separate raw capture on the
        selected source and is polled by :meth:`_tick_mic_measurement`.
        """
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None:
            return False
        if self.listening or self.conversation_active:
            level_db = level_dbfs(self._latest_level_raw)
            peak_db = level_dbfs(self._latest_peak_raw)
            ui["level_dbfs"] = level_db
            ui["live"] = True
            ui["peak_dbfs"] = max(ui["peak_dbfs"], peak_db)
            ui["clip_latch"].note(peak_db)
            verdict = miclevel.verdict_for_dbfs(level_db)
            if verdict != ui.get("last_verdict"):
                ui["last_verdict"] = verdict
                ui["verdict"].set_text(verdict)
        else:
            ui["live"] = False
            ui["level_dbfs"] = miclevel.METER_FLOOR_DBFS
            verdict = "Start Dictate or Conversation mode to see your level"
            if verdict != ui.get("last_verdict"):
                ui["last_verdict"] = verdict
                ui["verdict"].set_text(verdict)
        if ui.get("measuring"):
            self._tick_mic_measurement(ui)
        ui["clip_reset"].set_visible(ui["clip_latch"].clipped)
        ui["meter"].queue_draw()
        return True

    def _draw_mic_meter(self, area: Gtk.DrawingArea, cr, width: int, height: int) -> None:
        """The segmented meter (crhy/spaced#498): the zone colours come from the
        desktop theme, so they keep an accessible contrast in light and dark."""
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None or width <= 0 or height <= 0:
            return
        floor = miclevel.METER_FLOOR_DBFS
        span = miclevel.FULL_SCALE_DBFS - floor

        def x_of(dbfs: float) -> float:
            clamped = min(max(dbfs, floor), miclevel.FULL_SCALE_DBFS)
            return (clamped - floor) / span * width

        zone_paint = {
            "green": ("success_color", (0.16, 0.78, 0.42, 1.0)),
            "yellow": ("warning_color", (0.83, 0.66, 0.13, 1.0)),
            "red": ("error_color", (0.78, 0.26, 0.26, 1.0)),
        }
        zone_spans = (
            ("green", floor, miclevel.GREEN_ZONE_DBFS),
            ("yellow", miclevel.GREEN_ZONE_DBFS, miclevel.RED_ZONE_DBFS),
            ("red", miclevel.RED_ZONE_DBFS, miclevel.FULL_SCALE_DBFS),
        )
        for zone, low, high in zone_spans:
            color_name, fallback = zone_paint[zone]
            color = self._mic_meter_color(area, color_name, fallback)
            cr.set_source_rgba(color[0], color[1], color[2], 0.30)
            cr.rectangle(x_of(low), 0.0, x_of(high) - x_of(low), float(height))
            cr.fill()
        if ui["live"]:
            color_name, fallback = zone_paint[miclevel.zone_for_dbfs(ui["level_dbfs"])]
            color = self._mic_meter_color(area, color_name, fallback)
            cr.set_source_rgba(color[0], color[1], color[2], 1.0)
            cr.rectangle(0.0, 0.0, x_of(ui["level_dbfs"]), float(height))
            cr.fill()
        if ui["peak_dbfs"] > floor:
            foreground = self._mic_meter_color(area, "window_fg_color", (0.5, 0.5, 0.5, 1.0))
            cr.set_source_rgba(foreground[0], foreground[1], foreground[2], 0.9)
            cr.rectangle(max(0.0, x_of(ui["peak_dbfs"]) - 1.0), 0.0, 2.0, float(height))
            cr.fill()

    def _mic_meter_color(self, area: Gtk.Widget, name: str, fallback: tuple) -> tuple:
        """A theme colour by name for the meter; the fixed fallback keeps the
        meter readable on a GTK build without the named colours."""
        try:
            found, rgba = area.get_style_context().lookup_color(name)
            if found:
                return (rgba.red, rgba.green, rgba.blue, rgba.alpha or 1.0)
        except Exception:
            pass
        return fallback

    def _on_reset_mic_peak(self, *_args) -> None:
        """The "clipped" latch and the peak hold stay until this reset (crhy/spaced#498)."""
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None:
            return
        ui["clip_latch"].reset()
        ui["peak_dbfs"] = miclevel.METER_FLOOR_DBFS
        ui["clip_reset"].set_visible(False)
        ui["meter"].queue_draw()

    # ------------------------------------------------------------------
    # Issue #192: "Set level for me" measures five seconds of speech on the
    # SELECTED source itself - raw, before noise suppression or automatic gain -
    # with a countdown, live peak, clipping light and Stop. Command recognition
    # is suspended for the sample and the previous listening state is restored on
    # every exit; nothing is written on silence, mute, a device switch, a manual
    # gain change, Voxa speaking, a capture timeout or cancellation.
    # ------------------------------------------------------------------

    def _mic_level_device_name(self) -> str:
        """The selected microphone's name, for the words shown before measuring."""
        ui = getattr(self, "_mic_level_ui", None)
        row = ui.get("mic_row") if ui is not None else None
        if row is not None and self.devices:
            device = self.devices[min(row.get_selected(), len(self.devices) - 1)]
            if device.name:
                return device.name
        return "the selected microphone"

    def _on_set_level_for_me(self, *_args) -> None:
        """The "Set level for me" button: measure five seconds of real speech."""
        self._begin_mic_level_measure()

    def _begin_mic_level_measure(self) -> None:
        """Start the five-second raw measurement on the selected source (#192)."""
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None or ui.get("measuring"):
            return
        mic_id = self._mic_level_mic_id()
        if not mic_id:
            ui["result"].set_text("No microphone is selected - pick one in the Microphone row.")
            return
        source = miclevel.source_for(mic_id)
        if not source:
            # Never fall back to a different default input (#192).
            ui["result"].set_text(
                "I could not find that microphone - pick it again in the Microphone row.")
            return
        ui["source"] = source
        muted = miclevel.read_source_mute(source)
        if muted:
            ui["result"].set_text(
                "This microphone is muted - unmute it first, then measure.")
            return
        percent = miclevel.read_source_volume(source)
        if percent is None:
            percent = (miclevel.stored_level(mic_id, self.settings.mic_levels)
                       .get("volume_percent") or 100)
        measurement = miclevel.SpeechMeasurement(source)
        measurement.start()
        if measurement.error:
            ui["result"].set_text(f"I could not measure: {measurement.error}.")
            return
        ui["measurement"] = measurement
        ui["measuring"] = True
        ui["measure_ends"] = time.monotonic() + miclevel.SET_LEVEL_SECONDS
        ui["mic_id_at_start"] = mic_id
        ui["gain_moved"] = False
        ui["boost_answer"] = None
        ui["pending_boost"] = None
        ui["paused_by_me"] = False
        if self.conversation_active and self.assistant.is_active and not self.assistant.is_paused:
            # Suspend command recognition for the sample: the calibration phrase
            # cannot trigger tools while those five seconds are being measured.
            self.assistant.pause()
            ui["paused_by_me"] = True
        ui["set_button"].set_sensitive(False)
        ui["stop_button"].set_visible(True)
        ui["result"].set_text(
            f"{self._mic_level_device_name()} - gain {percent}% - "
            f"listening for 5 seconds, talk normally...")

    def _on_stop_mic_level_measure(self, *_args) -> None:
        """The Stop button: end the measurement without writing (#192)."""
        self._end_mic_level_measure("Stopped - nothing was changed.")

    def _end_mic_level_measure(self, text: str) -> None:
        """Every exit: release the capture, restore the listening state, show the words."""
        ui = self._mic_level_ui
        if ui is None:
            return
        measurement = ui.get("measurement")
        if measurement is not None:
            measurement.finish()  # releases the pipeline; the samples go with it
            ui["measurement"] = None
        if ui.get("paused_by_me") and self.assistant.is_paused:
            self.assistant.resume()
        ui["paused_by_me"] = False
        ui["measuring"] = False
        ui["set_button"].set_sensitive(True)
        ui["stop_button"].set_visible(False)
        ui["result"].set_text(text)

    def _tick_mic_measurement(self, ui: dict) -> None:
        """One poll of the measuring window: the stop rules, then the live words."""
        measurement = ui.get("measurement")
        if measurement is None:
            ui["measuring"] = False
            return
        mic_id = self._mic_level_mic_id()
        if mic_id != ui.get("mic_id_at_start"):
            self._end_mic_level_measure(
                "You switched microphone - the measurement stopped and nothing was changed.")
            return
        if self._barge_ctl.speaking_now():
            self._end_mic_level_measure(
                "I was speaking - the measurement stopped and nothing was changed.")
            return
        if ui.get("gain_moved"):
            self._end_mic_level_measure(
                "You moved the gain yourself - the measurement stopped and nothing was changed.")
            return
        source = ui.get("source")
        if source and miclevel.read_source_mute(source):
            self._end_mic_level_measure(
                "The microphone was muted - the measurement stopped and nothing was changed.")
            return
        if measurement.error:
            self._end_mic_level_measure(f"I could not measure: {measurement.error}.")
            return
        if measurement.timed_out():
            self._end_mic_level_measure(
                "The microphone went silent - the measurement stopped and nothing was changed.")
            return
        remaining = max(0.0, ui["measure_ends"] - time.monotonic())
        if measurement.samples:
            peak_db = level_dbfs(max(peak for peak, _ in measurement.samples))
            ui["clip_latch"].note(peak_db)
            clipped = " - clipped" if ui["clip_latch"].clipped else ""
            ui["result"].set_text(
                f"{remaining:.0f} - live peak {peak_db:.1f} dBFS{clipped} - talk normally...")
        else:
            ui["result"].set_text(f"{remaining:.0f} - listening, talk normally...")
        if time.monotonic() >= ui["measure_ends"]:
            self._finish_mic_level_measure()

    def _finish_mic_level_measure(self) -> None:
        """The window is up: set the level on the ONE calibrator (#192)."""
        ui = self._mic_level_ui
        measurement = ui.get("measurement")
        measured = measurement.finish() if measurement is not None else None
        ui["measurement"] = None
        ui["measuring"] = False
        ui["set_button"].set_sensitive(True)
        ui["stop_button"].set_visible(False)
        if ui.get("paused_by_me") and self.assistant.is_paused:
            self.assistant.resume()
        ui["paused_by_me"] = False
        if measured is None:
            ui["result"].set_text(
                "I did not hear you - talk normally for 5 seconds, a little closer to the microphone.")
            return
        peak_db, rms_db = measured
        if peak_db <= miclevel.METER_FLOOR_DBFS:
            ui["result"].set_text(
                "I did not hear you - talk normally for 5 seconds, a little closer to the microphone.")
            return
        mic_id = self._mic_level_mic_id()
        source = ui.get("source") or (miclevel.source_for(mic_id) if mic_id else None)
        current = miclevel.read_source_volume(source) if source else None
        if current is None:
            current = (miclevel.stored_level(mic_id, self.settings.mic_levels)
                       .get("volume_percent") or 100)
        want = miclevel.target_percent(current, peak_db)
        if want > 100 and ui.get("boost_answer") is None:
            # Ask separately before boosting above 100 % (#192): the software boost
            # adds noise, so it is the user's call, not a silent default.
            ui["pending_boost"] = (peak_db, rms_db, current, want)
            self._ask_boost_mic_level(current, want)
            return
        cap = 100 if ui.get("boost_answer") is False else miclevel.MAX_SOURCE_PERCENT
        result = miclevel.set_level_for_me(
            mic_id, self.settings.mic_levels, peak_db,
            speaking=self._barge_ctl.speaking_now(), source=source, cap=cap)
        self._apply_mic_level_result(ui, result, peak_db, rms_db, current)

    def _ask_boost_mic_level(self, current: int, want: int) -> None:
        """The separate question before a boost above 100 % (#192)."""
        dialog = Adw.AlertDialog(
            heading="Boost above 100 %?",
            body=(
                f"Your voice is quiet, so reaching the target needs {want} % - above "
                f"100 % the sound server amplifies in software, which adds noise. "
                f"Boost to {want} %, or stay at 100 %?"
            ),
        )
        dialog.add_response("no", "Stay at 100 %")
        dialog.add_response("yes", f"Boost to {want} %")
        dialog.set_response_appearance("yes", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("yes")
        dialog.connect("response", self._on_boost_answer)
        dialog.present()

    def _on_boost_answer(self, _dialog, response: str) -> None:
        ui = self._mic_level_ui
        if ui is None:
            return
        ui["boost_answer"] = response == "yes"
        pending = ui.get("pending_boost")
        ui["pending_boost"] = None
        if pending is None:
            return
        peak_db, rms_db, current, _want = pending
        mic_id = self._mic_level_mic_id()
        source = ui.get("source") or (miclevel.source_for(mic_id) if mic_id else None)
        cap = miclevel.MAX_SOURCE_PERCENT if ui["boost_answer"] else 100
        result = miclevel.set_level_for_me(
            mic_id, self.settings.mic_levels, peak_db,
            speaking=self._barge_ctl.speaking_now(), source=source, cap=cap)
        self._apply_mic_level_result(ui, result, peak_db, rms_db, current)

    def _apply_mic_level_result(self, ui: dict, result: dict,
                                peak_db: float, rms_db: float, current: int) -> None:
        """Show the measurement's words, offer Undo, persist the success (#192)."""
        if result.get("changed"):
            self.config_store.save(self.settings)  # the successful setting, by stable mic id
            ui["undo_percent"] = result.get("undo_percent")
            ui["undo_channels"] = result.get("undo_channels")
            ui["undo_button"].set_visible(True)
            if peak_db >= miclevel.CLIP_DBFS and result.get("target", 0) < current:
                # Already clipped: the gain came down; invite a second measurement.
                note = (f"Your voice clipped - I lowered the gain to {result['target']} % "
                        f"(peak {peak_db:.1f} dBFS, RMS {rms_db:.1f} dBFS). "
                        f"Talk normally for 5 more seconds so I can measure the new level. ")
                self._begin_mic_level_measure()
                ui["result"].set_text(note + ui["result"].get_text())
                return
            ui["result"].set_text(
                f"Set to {result['target']} % - your voice should now peak near "
                f"{miclevel.TARGET_PEAK_DBFS:.0f} dBFS, the top of yellow. "
                f"Measured over 5 s: peak {peak_db:.1f} dBFS, RMS {rms_db:.1f} dBFS, "
                f"before {current} %.")
        else:
            ui["result"].set_text(f"Level not changed: {result.get('reason', 'unknown reason')}.")
        self._refresh_mic_level_gain()

    def _on_undo_mic_level(self, *_args) -> None:
        ui = getattr(self, "_mic_level_ui", None)
        if ui is None:
            return
        percent = ui.get("undo_percent")
        channels = ui.get("undo_channels")
        if percent is None and not channels:
            return
        mic_id = self._mic_level_mic_id()
        source = ui.get("source") or (miclevel.source_for(mic_id) if mic_id else None)
        result = miclevel.undo_level(
            mic_id, self.settings.mic_levels, percent or 0,
            speaking=self._barge_ctl.speaking_now(), source=source, channels=channels)
        if result.get("changed"):
            ui["undo_percent"] = None
            ui["undo_channels"] = None
            ui["undo_button"].set_visible(False)
            ui["result"].set_text("Undone - the microphone's volume is back to what it was.")
        else:
            ui["result"].set_text(f"Could not undo: {result.get('reason', 'unknown reason')}.")
        self._refresh_mic_level_gain()

    def _voice_start_mic_level(self) -> None:
        """"Set the microphone level for me" by voice: open Preferences and measure."""
        self.show_preferences()
        self._begin_mic_level_measure()

    def _voice_undo_mic_level(self) -> None:
        """Undo by voice: restore the stored level for the selected microphone."""
        mic_id = self.settings.microphone_id or ""
        if not mic_id:
            return
        source = miclevel.source_for(mic_id)
        percent = miclevel.stored_level(mic_id, self.settings.mic_levels).get("volume_percent")
        if not source or not percent:
            return
        if miclevel.undo_level(mic_id, self.settings.mic_levels, percent,
                               source=source).get("changed"):
            self.config_store.save(self.settings)

    def _stop_mic_level_ui(self, *_args) -> None:
        """The dialog went away: stop the meter's poller and forget its widgets."""
        ui = getattr(self, "_mic_level_ui", None)
        self._mic_level_ui = None
        if ui is None:
            return
        if ui.get("measuring"):
            measurement = ui.get("measurement")
            if measurement is not None:
                measurement.finish()
            if ui.get("paused_by_me") and self.assistant.is_paused:
                self.assistant.resume()
        tick_source = ui.get("tick_source")
        if tick_source:
            GLib.source_remove(tick_source)

    def show_shortcuts(self) -> None:
        builder = Gtk.Builder.new_from_string(
            """
            <interface>
              <object class="GtkShortcutsWindow" id="shortcuts">
                <property name="modal">true</property>
                <child>
                  <object class="GtkShortcutsSection">
                    <property name="section-name">general</property>
                    <property name="title">General</property>
                    <child>
                      <object class="GtkShortcutsGroup">
                        <property name="title">Actions</property>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Start or stop dictation</property><property name="accelerator">&lt;Control&gt;r</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Start or stop conversation mode</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;r</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Ask AI</property><property name="accelerator">&lt;Control&gt;Return</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Copy transcript</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;c</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Copy AI response</property><property name="accelerator">&lt;Control&gt;&lt;Shift&gt;v</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Clear</property><property name="accelerator">&lt;Control&gt;l</property></object></child>
                        <child><object class="GtkShortcutsShortcut"><property name="title">Preferences</property><property name="accelerator">&lt;Control&gt;comma</property></object></child>
                      </object>
                    </child>
                  </object>
                </child>
              </object>
            </interface>
            """,
            -1,
        )
        window = builder.get_object("shortcuts")
        window.set_transient_for(self)
        window.present()
