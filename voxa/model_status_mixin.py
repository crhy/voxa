"""The Local AI status button (crhy/voxa#27), kept out of window.py's line budget.

The Online / Starting… / Offline words beside the backend choice are a button:
a click takes the engine Voxa owns offline and brings it back, and for a server
Voxa does not own (a system Ollama, Strata) it makes Voxa stop using it without
ever stopping the server itself.  MainWindow inherits these; they use only
MainWindow state.
"""

from __future__ import annotations

from .modelwait import models_to_show
from .ollama import OllamaClient, disk_models
from .server import SERVER_READY, SERVER_STARTING


def dead_backend() -> OllamaClient:
    """A client every request of which fails as DOWN: Voxa is not using the backend."""
    return OllamaClient("http://127.0.0.1:1")


class ModelStatusMixin:
    # True when the user switched the current backend off with the status button:
    # a server Voxa does not own keeps running, but Voxa stops using it for its
    # own questions until the button is clicked again.
    _backend_unused = False

    def _status_hint(self, state: str) -> str:
        """The status button's tooltip: what its click takes, in plain words."""
        label = self._backend_label()
        if self._backend_unused:
            return f"Voxa is not using {label}. Click the dot to use it again."
        if self.ai_server.health().owned:
            if state == "online":
                return f"Click to take {label} offline, and click again to bring it back."
            return f"Click to start {label} again."
        return (
            f"{label} runs outside Voxa, so Voxa never stops it. "
            f"Click to make Voxa stop using it; {label} itself keeps running."
        )

    def _on_status_button_clicked(self) -> None:
        """The status button beside the backend choice: offline, or back."""
        backend = self.settings.ai_backend
        if self._backend_unused:
            # Back: use the backend again and bring its server up.
            self._backend_unused = False
            self._refresh_ollama_models()
            if backend != "strata":
                self._start_ai_server_async()
            return
        health = self.ai_server.health()
        if health.owned:
            if health.status in (SERVER_READY, SERVER_STARTING):
                self._stop_ai_server_async()
                self._show_backend_stopped()
            else:
                self._start_ai_server_async()
                self._refresh_ollama_models()
        else:
            # A server Voxa does not own is never stopped: Voxa only stops using it.
            self._backend_unused = True
            self._show_backend_unused()

    def _show_backend_stopped(self) -> None:
        """Voxa's own engine was just stopped: offline at once, installed models kept."""
        self._bump_models_generation()
        self._show_offline_with_disk_models()
        self._set_status(f"{self._backend_label()} is offline. Click the dot to start it again.")

    def _show_backend_unused(self) -> None:
        """The backend the user switched off: offline, installed models kept."""
        self._bump_models_generation()
        self._show_offline_with_disk_models()
        self._set_status(f"Voxa is not using {self._backend_label()}. Click the dot to use it again.")

    def _show_offline_with_disk_models(self) -> None:
        """The offline dot, and the models installed on disk when there are any."""
        if self.settings.ai_backend == "ollama":
            shown = models_to_show(disk_models(), None)
            if shown:
                self._apply_ollama_models(shown)
            else:
                self._show_no_models("Ollama")
        else:
            self._show_backend_offline(self._backend_label())
        # _apply_ollama_models reads the server's health, which a stop that has
        # not finished yet still reports as ready; the dot says what the user did.
        self.shell.model_selector.set_status("offline")

    def _bump_models_generation(self) -> int:
        """Retire any model-list worker already in flight, as a refresh does."""
        self._models_generation = getattr(self, "_models_generation", 0) + 1
        return self._models_generation