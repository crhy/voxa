"""Hearing-model loading and the first-run fit flow, kept out of window.py's line budget.

Everything here is about the model that hears: the startup fit that picks the
Whisper model for the card (vdict1), the load callbacks that record a GPU
upgrade and warm the big brain up only after the hearing model has settled,
and the first-run welcome flow that benchmarks, refits or downloads the model
and the brain when something is missing. MainWindow inherits these; they use
only MainWindow state.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib  # noqa: E402

from . import braininstall, miclevel, smallbrain, speechfit, welcome  # noqa: E402
from .agent import host  # noqa: E402
from .agent.tools import transcribe_file  # noqa: E402
from .installer import ollama_installed  # noqa: E402
from .modelwait import wait_for_models  # noqa: E402
from .ollama import OllamaClient, OllamaError, set_hearing_on_gpu  # noqa: E402
from .onset import level_dbfs  # noqa: E402
from .transcription import _hearing_card_free_vram_gb  # noqa: E402
from .ui.avatars import get_avatar  # noqa: E402
from .ui.glib_idle import idle  # noqa: E402
from .ui.preferences_constants import MODEL_WAIT_ATTEMPTS, MODEL_WAIT_DELAY  # noqa: E402
from .ui.setup_dialog import SetupDialog  # noqa: E402
from .ui.state import AssistantState  # noqa: E402
from .ui.welcome_dialog import WelcomeDialog  # noqa: E402

# vdict1: the hearing model loads first and the big brain waits for it, so the
# two never compete for the same card (issue #188's OOM). This is how long the
# brain's warm-up waits for the hearing load before giving up and going anyway.
BRAIN_WARMUP_AFTER_HEARING_SECONDS = 60.0


class HearingMixin:
    def _start_whisper_fit(self) -> None:
        """The hearing model at startup (issue #188 cause 1).

        A GPU machine that never chose a Whisper model gets the largest one its
        card can hold - turbo when it fits the free VRAM with headroom for the
        Ollama model in use, else small, else base - loaded through the same
        path as any other choice. Every other machine loads exactly what the
        settings say, as before. The card probe runs off the GTK thread, so the
        load starts a moment later than the direct call used to."""
        if self._welcome_due():
            idle(self._setup_step, "Setting up speech recognition", "Looking at this computer…")

        def worker() -> None:
            model = self.settings.whisper_model
            try:
                gpu, _threads, _ram = speechfit.detect()
                if gpu and speechfit.whisper_untouched(model, self.settings.whisper_user_picked):
                    free = _hearing_card_free_vram_gb()
                    target = speechfit.gpu_upgrade_whisper(
                        free, failed=self.settings.whisper_upgrade_failed)
                    if target != model:
                        self._gpu_upgrade = (model, target)
                        model = target
            except Exception as exc:  # noqa: BLE001 - a failed probe must not block the default load
                logging.warning("gpu whisper upgrade probe failed: %s", exc)
            idle(self._load_whisper, model)

        threading.Thread(target=worker, name="whisper-fit", daemon=True).start()

    def _load_whisper(self, model_name: str) -> None:
        self._set_status(f"Loading Whisper {model_name}…", busy=True)
        self._start_progress()
        self._setup_hidden = False
        if self._welcome_due():
            self._setup_step(f"Starting Whisper {model_name}, so I can understand speech")
        # g138c: a load of an older model choice must never finish over a newer one.
        generation = self._whisper_generation.bump()
        self.whisper.load_async(
            model_name,
            lambda name, backend, note="": idle(self._on_whisper_ready, name, backend, generation, note),
            lambda error: idle(self._on_whisper_error, error, generation),
            gpu_device=self.settings.gpu_device,
            on_progress=lambda done, total: idle(
                self._on_whisper_download, model_name, done, total, generation),
        )

    # --- the "Getting Voxa ready" screen ---

    def _welcome_due(self) -> bool:
        """The first start, before the welcome has been shown."""
        return not (os.environ.get("VOXA_NO_WELCOME") or self.settings.welcomed)

    def _setup_step(self, headline: str, detail: str = "", fraction: float | None = None) -> bool:
        """Show what is being installed; once the user has closed the screen, leave it closed."""
        if self._setup_hidden or getattr(self, "_closing", False):
            return False
        if self._setup_dialog is None:
            if self.get_visible_dialog() is not None:
                return False  # never on top of another dialog; the next step tries again
            dialog = SetupDialog()

            def closed(*_args) -> None:
                if self._setup_dialog is dialog:
                    self._setup_dialog = None
                    self._setup_hidden = True

            dialog.connect("closed", closed)
            self._setup_dialog = dialog
            dialog.present(self)
        self._setup_dialog.show_step(headline, detail, fraction)
        return False

    def _setup_done(self) -> bool:
        dialog, self._setup_dialog = self._setup_dialog, None
        if dialog is not None:
            dialog.close()
        return False

    def _on_whisper_download(self, model: str, done: int, total: int, generation: int) -> bool:
        if not self._whisper_generation.is_current(generation):
            return False
        detail, fraction = welcome.download_detail(done, total)
        self._set_status(f"{welcome.whisper_step(model)}… {detail}", busy=True)
        if fraction == 1.0:
            return self._setup_step(f"Starting Whisper {model}, so I can understand speech")
        return self._setup_step(welcome.whisper_step(model), detail, fraction)

    def _on_brain_download(self, done: int, total: int) -> bool:
        self._set_status(welcome.brain_status(done, total), True)
        return self._setup_step(welcome.BRAIN_STEP, *welcome.download_detail(done, total))

    def _offer_own_brain(self) -> None:
        """Once, on a profile that thinks with a model nobody chose: offer Voxa's own brain."""
        if (
            self._welcome_due() or self._welcome_followup or self._closing
            or getattr(self, "_welcome_downloading", False) or os.environ.get("VOXA_NO_WELCOME")
            or self.settings.ollama_model_user_picked or self.settings.own_brain_offered
        ):
            return
        self.settings.own_brain_offered = True
        self.config_store.save(self.settings)
        WelcomeDialog(self._character_name(), "brain", self._on_welcome_primary).present(self)

    def _transcribe_progress(self, fraction: float | None, detail: str) -> None:
        """Show how far a transcription has got on its task row (#195)."""
        task_id = self._query_task_id
        if task_id is None:
            return
        idle(self._apply_transcribe_progress, task_id, fraction, detail)

    def _apply_transcribe_progress(self, task_id: str, fraction: float | None, detail: str) -> bool:
        try:
            self.assistant_model.update_task(task_id, detail=detail, progress=fraction)
        except (KeyError, ValueError):
            pass  # the task ended while the transcription was still going
        return False

    def _on_whisper_ready(self, name: str, backend: str, generation: int | None = None, note: str = "") -> bool:
        if generation is not None and not self._whisper_generation.is_current(generation):
            return False
        self._hearing_load_done.set()
        # vdict1 step 8: from here the brain's requests know whether the hearing
        # model holds a card, and size themselves to what Whisper left behind.
        set_hearing_on_gpu(backend.startswith("cuda"))
        upgrade, self._gpu_upgrade = self._gpu_upgrade, None
        fallback = None
        if upgrade is not None and upgrade[1] == name:
            # vdict1: the startup probe picked this model for the card. It either
            # landed on CUDA (say so once) or landed on the processor too heavy
            # to be comfortable (record the failure, go back to the default).
            fallback = speechfit.gpu_upgrade_fallback(name, backend, upgrade[0])
            if fallback is not None:
                self._record_gpu_upgrade_failed(name)
        self.settings.whisper_model = fallback or name
        transcribe_file.transcriber = lambda pcm: self.whisper.transcribe(pcm, self.settings.language)
        transcribe_file.on_progress = self._transcribe_progress
        self.config_store.save(self.settings)
        self._stop_progress()
        self._set_status(f"Ready — Whisper {name} on {backend}" + (f" ({note})" if note else ""))
        self._barge_trace("whisper-device", model=name, device=self._hearing_device())
        if self.whisper.fell_back_to_cpu:
            # vdict1 step 6 (issue #188): the load tried a card and landed on
            # the processor anyway. Say so once, in the field report's words.
            self._toast("Speech recognition fell back to the processor; it will be slow.")
        if fallback is not None:
            self._toast(f"Whisper {name} does not suit this computer — going back to Whisper {fallback}.")
            idle(self._load_whisper, fallback)
            return False
        if upgrade is not None and backend.startswith("cuda"):
            # vdict1 step 2: the one-time toast AND spoken note for the upgrade.
            upgrade_note = speechfit.spoken_note(upgrade[0], name)
            self._toast(upgrade_note)
            self.speech.speak(
                upgrade_note,
                self.settings.tts_rate,
                self._reply_voice(),
                on_started=lambda: None,
                on_done=lambda: None,
                on_error=lambda error: None,
            )
        if self._activate_when_ready:
            # ACTIVE was pressed while the model loaded: start listening by itself now.
            self._activate_when_ready = False
            self._on_shell_active()
        elif not self._announced_ready and not self.assistant.is_active and not self._welcome_due():
            # ACTIVE cannot start listening until the speech model has loaded; say when it can.
            self._announced_ready = True
            self._toast("Voxa is ready. Press Active to start listening.")
        if self._welcome_due():
            self._setup_step("Almost done", "Checking what else I need…")
            idle(self._maybe_welcome)
        else:
            self._setup_done()
        return False

    def _maybe_welcome(self) -> bool | None:
        """First start only: greet the user and offer the one missing piece (Ollama, or a model)."""
        if os.environ.get("VOXA_NO_WELCOME") or self.settings.welcomed or getattr(self, "_closing", False):
            return
        self.settings.welcomed = True
        self.config_store.save(self.settings)
        generation = self._welcome_generation.bump()

        def worker() -> None:
            # Behavior truly differs: a llama.cpp brain is a file on disk, while
            # Ollama/Strata must be probed over HTTP to know what the user has.
            if self.settings.ai_backend == "llamacpp":
                path = self.settings.llamacpp_model
                ready = bool(path) and Path(path).is_file()
                if not ready:
                    # First start: no configured brain is on disk, but one of the
                    # rungs Voxa would offer may already be (an interrupted earlier
                    # welcome); auto-select the first one installed, default first.
                    for brain in (smallbrain.DEFAULT_BRAIN, smallbrain.SPACED_BRAIN, smallbrain.SMALL_BRAIN):
                        if smallbrain.is_installed(brain):
                            self.settings.llamacpp_model = str(smallbrain.path_for(brain))
                            self.config_store.save(self.settings)
                            ready = True
                            break
                    if ready:
                        idle(self._restart_ai_server_async)
                step = welcome.brain_step(ready)
            else:
                step = welcome.probe(
                    self.settings.ai_backend,
                    ollama_installed,
                    OllamaClient(self.settings.ollama_url).list_models,
                )
            idle(self._show_welcome, step, generation)

        threading.Thread(target=worker, name="welcome-probe", daemon=True).start()

    def _show_welcome(self, step: str, generation: int | None = None, skip_mic: bool = False) -> bool:
        self._setup_done()
        if self._closing:
            return False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._welcome_followup = step != "ready"
        name = self._character_name()
        note = ""
        try:
            gpu, threads, ram = speechfit.detect()
            old_model = self.settings.whisper_model
            if not gpu and not self.settings.whisper_benchmarked and self.wake_whisper.ready:
                self._start_whisper_benchmark(old_model, gpu, threads, ram)
            elif speechfit.is_too_heavy(old_model, gpu):
                new_model = speechfit.recommend_whisper(gpu, threads, ram)
                self._load_whisper(new_model)
                note = speechfit.spoken_note(old_model, new_model)
        except Exception as exc:
            logging.warning("speechfit welcome fit failed: %s", exc)
        if step == "ready" and not skip_mic:
            if self._has_welcome_microphone():
                # The welcome's microphone check (issue #76): a live meter while the
                # user talks normally, then the level is set and the verdict said once.
                self._start_mic_welcome(name, generation)
                return False
            note = (note + " " if note else "") + welcome.NO_MIC_NOTE
        WelcomeDialog(name, step, self._on_welcome_primary, self._on_welcome_tutorial).present(self)
        if note:
            self._toast(note)
        self.speech.speak(
            welcome.spoken(step, name) + (" " + note if note else ""),
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        return False

    def _has_welcome_microphone(self) -> bool:
        """Whether there is a microphone to check - the same test the record button uses."""
        return bool(getattr(self, "devices", []))

    def _start_mic_welcome(self, name: str, generation: int | None) -> None:
        """Show the mic-step dialog and measure five seconds of normal speech on the
        selected microphone; the meter is fed by the capture's own level tap."""
        mic_id = self.settings.microphone_id or (self.devices[0].identifier if self.devices else "")
        self._mic_welcome = {
            "mic_id": mic_id,
            "generation": generation,
            "level_raw": 0.0,
            "peak_raw": 0.0,
            "ends": time.monotonic() + miclevel.SET_LEVEL_SECONDS,
        }
        dialog = WelcomeDialog(name, "mic", self._on_welcome_primary, self._on_welcome_tutorial)
        self._mic_welcome_dialog = dialog
        dialog.present(self)
        self.speech.speak(
            welcome.greeting(name) + " " + welcome.MIC_PROMPT,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        self.audio.start(mic_id, lambda pcm: None, self._mic_welcome_level, lambda error: None)
        self._mic_welcome_tick_source = GLib.timeout_add(50, self._mic_welcome_tick)

    def _mic_welcome_level(self, value: float, peak: float = 0.0) -> None:
        """The capture's level tap during the welcome check: keep only the newest and loudest."""
        state = self._mic_welcome
        if state is None:
            return
        state["level_raw"] = max(0.0, float(value))
        state["peak_raw"] = max(state["peak_raw"], float(peak))

    def _mic_welcome_tick(self) -> bool:
        state = self._mic_welcome
        dialog = self._mic_welcome_dialog
        if state is None or dialog is None or getattr(self, "_closing", False):
            self._mic_welcome_tick_source = 0
            return False
        dialog.mic_show_level(level_dbfs(state["level_raw"]))
        if time.monotonic() >= state["ends"]:
            self._finish_mic_welcome()
            return False
        return True

    def _finish_mic_welcome(self) -> None:
        """Five seconds are measured: set the level on the ONE calibrator (miclevel)
        and say the verdict once, then let the welcome go on."""
        state = self._mic_welcome or {}
        self._mic_welcome = None
        self._mic_welcome_tick_source = 0
        self.audio.stop()
        dialog, self._mic_welcome_dialog = self._mic_welcome_dialog, None
        peak_db = level_dbfs(state.get("peak_raw", 0.0))
        mic_id = state.get("mic_id", "")
        if peak_db <= miclevel.METER_FLOOR_DBFS:
            sentence = "I did not hear you — talk normally for a few seconds and I will set it up."
        else:
            runner = getattr(self, "_mic_runner", None) or subprocess.run
            source = miclevel.source_for(mic_id, runner=runner)
            miclevel.set_level_for_me(
                mic_id, self.settings.mic_levels, peak_db,
                speaking=self._barge_ctl.speaking_now(), source=source, runner=runner)
            self.config_store.save(self.settings)
            sentence = welcome.mic_verdict_sentence(peak_db)
        if dialog is not None:
            dialog.close()
        self._toast(sentence)
        self.speech.speak(
            sentence,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        self._show_welcome("ready", state.get("generation"), skip_mic=True)

    def _stop_mic_welcome(self) -> None:
        """The Skip button: stop measuring and let the welcome go on."""
        self._mic_welcome = None
        self._mic_welcome_tick_source = 0
        self._mic_welcome_dialog = None
        self.audio.stop()
        self._say_welcome_how_to()

    def _start_whisper_benchmark(self, old_model: str, gpu: bool, threads: int, ram: float | None) -> None:
        """Time the wake model on the bundled clip off the GTK thread, then pick from the measured speed."""
        generation = self._welcome_generation.value

        def worker() -> None:
            try:
                pcm, seconds = speechfit.clip_pcm()
                tiny_rtf = speechfit.measure_rtf(self.wake_whisper.transcribe, pcm, seconds)
                self.settings.whisper_rtf["tiny"] = tiny_rtf
                chosen = speechfit.choose(tiny_rtf, self.settings.whisper_rtf, gpu)
                self.settings.whisper_benchmarked = True
                self.config_store.save(self.settings)
            except Exception as exc:
                logging.warning("whisper benchmark failed: %s", exc)
                idle(self._welcome_threshold_fit, old_model, gpu, threads, ram)
                return
            if chosen != old_model:
                rtf = speechfit.predicted_rtf(tiny_rtf, self.settings.whisper_rtf)[chosen]
                idle(self._on_benchmark_choice, chosen, rtf, generation)

        threading.Thread(target=worker, name="whisper-benchmark", daemon=True).start()

    def _welcome_threshold_fit(self, old_model: str, gpu: bool, threads: int, ram: float | None) -> None:
        try:
            if speechfit.is_too_heavy(old_model, gpu):
                new_model = speechfit.recommend_whisper(gpu, threads, ram)
                self._load_whisper(new_model)
                self._toast(speechfit.spoken_note(old_model, new_model))
        except Exception as exc:
            logging.warning("speechfit welcome fit failed: %s", exc)

    def _on_benchmark_choice(self, chosen: str, rtf: float, generation: int | None = None) -> bool:
        if self._closing:
            return False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._load_whisper(chosen)
        self._toast(speechfit.summary(chosen, rtf))
        return False

    def _say_welcome_how_to(self) -> None:
        self._toast("You're all set. " + welcome.how_to())
        self.speech.speak(
            "You're all set. " + welcome.how_to(),
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )

    def _say_notice(self, text: str) -> bool:
        """Speak a short notice in the middle of a running command (for example: please enter your password)."""
        self._toast(text)
        self.speech.speak(
            text,
            self.settings.tts_rate,
            self._reply_voice(),
            on_started=lambda: None,
            on_done=lambda: None,
            on_error=lambda error: None,
        )
        return False

    def _on_welcome_download_done(self, ok: bool, message: str, generation: int | None = None) -> bool:
        self._welcome_downloading = False
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._toast(message)
        self._setup_done()
        if ok:
            self._refresh_ollama_models()   # _apply_ollama_models then says "You're all set"
        else:
            self._set_status(message)
            self._show_model_manager()      # let the user retry or pick another model by hand
        return False

    def _download_small_brain(self) -> None:
        """Fetch Voxa's default brain (Spaced 0.8b-facts) with no further click; a
        failed download falls back to the SMALL_BRAIN rung with no question asked,
        then the engine starts and she says she is ready."""
        if getattr(self, "_welcome_downloading", False):
            return
        self._welcome_downloading = True
        cancel_event = threading.Event()
        self._welcome_cancel = cancel_event
        self._setup_hidden = False
        self._on_brain_download(0, 0)

        def finish(path: Path) -> None:
            self._welcome_downloading = False
            if cancel_event.is_set():  # OFFLINE or window close cancelled the download: save nothing
                return
            self.settings.llamacpp_model = str(path)
            # vdict0: the user asked for this brain by name, the migration never overrides it.
            self.settings.llamacpp_model_user_picked = True
            self.config_store.save(self.settings)
            self._restart_ai_server_async()
            self._refresh_conversation_system_prompt()
            self._set_status("")
            self._setup_done()
            self._toast("My brain is ready. Press Active and talk to me.")

        def worker() -> None:
            def progress(done: int, total: int) -> None:
                idle(self._on_brain_download, done, total)

            model = smallbrain.DEFAULT_BRAIN
            while True:
                try:
                    path = smallbrain.download(model, on_progress=progress, cancel=cancel_event)
                except smallbrain.DownloadCancelled:
                    self._welcome_downloading = False
                    idle(self._set_status, "")
                    idle(self._setup_done)
                    return
                except smallbrain.DownloadError as exc:
                    # Network/404/bad hash on the default: fall back to the smaller
                    # rung quietly, then give up only if that fails too.
                    if model is smallbrain.DEFAULT_BRAIN:
                        model = smallbrain.SMALL_BRAIN
                        continue
                    self._welcome_downloading = False
                    idle(self._toast, str(exc))
                    idle(self._set_status, "")
                    idle(self._setup_done)
                    return
                idle(finish, path)
                return

        threading.Thread(target=worker, name="welcome-brain", daemon=True).start()

    def _install_welcome_brain(self) -> None:
        """Welcome flow on Ollama: create the default brain locally — the pinned
        Q4_K_M asset sha256-verified and imported with the vendored Modelfile, no
        registry trust (braininstall). An Ollama too old to load it is offered
        the update (#186) rather than left on a default that can never load; any
        other failure falls to the model manager so the user can retry by hand."""
        if getattr(self, "_welcome_downloading", False):
            return
        self._welcome_downloading = True
        cancel_event = threading.Event()
        self._welcome_cancel = cancel_event
        generation = self._welcome_generation.value
        self._setup_hidden = False
        self._on_brain_download(0, 0)

        def finish(name: str) -> None:
            self._welcome_downloading = False
            if cancel_event.is_set():  # OFFLINE or window close cancelled the install: save nothing
                return
            self.settings.ollama_model = name
            # vdict0: the user asked for this brain by name, the migration never overrides it.
            self.settings.ollama_model_user_picked = True
            self.config_store.save(self.settings)
            self._set_status("")
            self._setup_done()
            self._refresh_ollama_models()   # _apply_ollama_models then says "You're all set"

        def worker() -> None:
            client = OllamaClient(self.settings.ollama_url)
            try:
                # Right after its installation Ollama needs a moment before it answers.
                if wait_for_models(
                    client.list_models, attempts=MODEL_WAIT_ATTEMPTS, delay=MODEL_WAIT_DELAY,
                    should_stop=cancel_event.is_set,
                ) is None and not cancel_event.is_set():
                    raise OllamaError("The AI server never came up.")
                name = braininstall.install_default_brain(
                    client,
                    cancel_event=cancel_event,
                    on_progress=lambda _status, done, total: idle(self._on_brain_download, done, total),
                )
            except braininstall.OllamaTooOldError as exc:
                self._welcome_downloading = False
                idle(self._on_welcome_brain_too_old, str(exc), generation)
            except smallbrain.DownloadCancelled:
                self._welcome_downloading = False
                idle(self._set_status, "")
                idle(self._setup_done)
            except (OllamaError, smallbrain.DownloadError) as exc:
                self._welcome_downloading = False
                idle(self._on_welcome_download_done, False, str(exc), generation)
            else:
                idle(finish, name)

        threading.Thread(target=worker, name="welcome-brain-install", daemon=True).start()

    def _on_welcome_brain_too_old(self, message: str, generation: int | None = None) -> bool:
        """This Ollama can never load the default brain (task vdict0): say why and
        offer the Ollama update (#186), never a default that sits there broken."""
        if generation is not None and not self._welcome_generation.is_current(generation):
            return False
        self._toast(message)
        self._setup_done()
        self._start_ollama_install()
        return False

    def _on_welcome_primary(self, step: str) -> None:
        self.speech.stop()
        if step == "install":
            self._start_ollama_install()
        elif step == "brain":
            if self.settings.ai_backend == "ollama":
                self._install_welcome_brain()
            else:
                self._download_small_brain()
        elif step == "mic":
            self._stop_mic_welcome()

    def _on_welcome_tutorial(self) -> None:
        host.spawn(["xdg-open", welcome.TUTORIAL_URL])

    def _character_name(self) -> str:
        avatar = get_avatar(self.settings.character_id) if self.settings.character_id else None
        return getattr(avatar, "name", "") or "Voxa"

    def _on_whisper_error(self, error: str, generation: int | None = None) -> bool:
        if generation is not None and not self._whisper_generation.is_current(generation):
            return False
        self._hearing_load_done.set()
        # A load that failed leaves whatever was resident before it in place.
        set_hearing_on_gpu(self.whisper.backend.startswith("cuda"))
        self._stop_progress()
        upgrade = self._gpu_upgrade
        if upgrade is not None:
            # vdict1: the startup probe's model could not load at all. Record the
            # failure so a later launch skips it, and bring up the untouched
            # default - a machine with no hearing model is worse than a slow one.
            self._gpu_upgrade = None
            self._record_gpu_upgrade_failed(upgrade[1])
            self._toast(f"Whisper {upgrade[1]} could not load — going back to Whisper {upgrade[0]}.")
            idle(self._load_whisper, upgrade[0])
            return False
        self._set_status("Whisper could not be loaded.")
        if self._setup_dialog is not None:
            self._setup_dialog.show_failure(
                "Whisper could not be installed",
                f"I need it to understand speech. Is this computer online? ({error})",
                lambda: self._load_whisper(self.settings.whisper_model),
            )
        self._activate_when_ready = False
        self.assistant_model.set_state(AssistantState.OFFLINE, f"Speech model failed — {error}")
        self._toast(error)
        return False

    def _record_gpu_upgrade_failed(self, model: str) -> None:
        """Remember a GPU upgrade attempt that did not stick, so the next launch
        does not try it again (issue #188: recorded, not retried every launch)."""
        self.settings.whisper_upgrade_failed = model
        self.config_store.save(self.settings)

    def _warm_up_brain_after_hearing(self) -> None:
        """Load the brain, and let it read her instructions, once the hearing model has settled (vdict1, #230).

        The field failure (issue #188) was two brains resident at once: Ollama's
        model and the Whisper upgrade competing for one card, which ended in a
        CUDA out-of-memory and a silent fall back to the CPU. The hearing load
        starts first and signals here when it is done - success or failure - so
        the brain goes up after it, on the card the hearing model left free."""

        def worker() -> None:
            self._hearing_load_done.wait(timeout=BRAIN_WARMUP_AFTER_HEARING_SECONDS)
            if getattr(self, "_closing", False):
                return
            idle(self._query.warm_up_once, self._chat_model())

        threading.Thread(target=worker, name="brain-warmup", daemon=True).start()
