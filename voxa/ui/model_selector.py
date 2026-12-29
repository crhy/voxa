"""Compact "Local AI" picker: a model dropdown plus a backend dropdown."""

from __future__ import annotations

from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Pango", "1.0")
from gi.repository import Gtk, Pango  # noqa: E402

from ..config import gpu_choice_index, normalize_gpu_choice  # noqa: E402
from ..server import SERVER_READY, SERVER_STARTING  # noqa: E402

EMPTY_LABEL = "No models available"
NOT_INSTALLED_SUFFIX = " (not installed)"
BACKENDS = ["llama.cpp", "Ollama", "Strata"]
BACKEND_VALUES = ["llamacpp", "ollama", "strata"]
MAX_BUTTON_CHARS = 24

# The card the Local AI dot reports: "Processor only" says "processor", a chosen
# card says its index, and "Automatic" says nothing because the backend's own
# pick is not Voxa's choice to report.
GPU_AUTO_LABEL = ""
GPU_CPU_LABEL = "processor"
GPU_CPU_FULL_LABEL = "CPU (GPUs full)"
GPU_MISSING_LABEL = "card {index} (not in this machine)"

# Issue #144: the dot names the fallback, so its hint says why it happened and
# how to fix it - a card freed or a smaller model - not only the state.
CPU_FALLBACK_EXPLANATION = (
    "the small brain runs on the processor because no card can hold it right now; "
    "free a card or pick a smaller model"
)

AI_STATUS = {"online": "● Online", "starting": "● Starting…", "offline": "● Offline"}
AI_STATUS_HINTS = {
    "online": "The AI engine is running and has a model ready",
    "starting": "The AI engine is starting up",
    "offline": "The AI engine is not running, or has no model",
}


def ai_status_for(models: list[str]) -> str:
    """"online" when the list holds real model names (they never contain spaces), else "offline"."""
    return "online" if any(name and " " not in name for name in models) else "offline"


def gpu_status_detail(choice: str, card_indexes: tuple[int, ...], gpus_full: bool = False) -> str:
    """Name the graphics card the Local AI status dot should report.

    ``card_indexes`` are the indexes ``hardware.detect_gpus`` listed on this machine,
    so a saved choice pointing at a card that is not here says so instead of lying.
    ``gpus_full`` is the measured decision of task vx04: nothing saved says "cpu",
    but no card can hold the small brain right now, so the dot says where it runs.
    """
    choice = normalize_gpu_choice(choice)
    if choice == "cpu":
        return GPU_CPU_LABEL
    index = gpu_choice_index(choice)
    if index is None:
        return GPU_CPU_FULL_LABEL if gpus_full else GPU_AUTO_LABEL
    if index not in card_indexes:
        return GPU_MISSING_LABEL.format(index=index)
    return f"card {index}"


def ai_status_for_backend(backend: str, models: list[str], server_status: str) -> str:
    """The status dot for the chosen backend.

    For llama.cpp the model list is GGUF paths and for Ollama it can be models
    read from disk, so in both cases a non-empty list says nothing about whether
    the server is answering: the engine's own health decides instead. Only a
    backend Voxa does not manage (Strata) keeps the list rule.
    """
    if backend in ("llamacpp", "ollama"):
        if server_status == SERVER_READY:
            return "online"
        if server_status == SERVER_STARTING:
            return "starting"
        return "offline"
    return ai_status_for(models)


class ModelSelector(Gtk.Box):
    """Dropdowns over the available local models and the AI backend.

    Programmatic updates (``set_models`` / ``set_backend``) never fire the
    callbacks; only a real user selection does.
    """

    def __init__(
        self,
        on_model_selected: Callable[[str], None] | None = None,
        on_backend_selected: Callable[[str], None] | None = None,
        on_status_clicked: Callable[[], None] | None = None,
        stacked: bool = False,
    ) -> None:
        # ``stacked`` gives three short lines (label, model, engine + status): a narrow block for the left column.
        super().__init__(
            orientation=Gtk.Orientation.VERTICAL if stacked else Gtk.Orientation.HORIZONTAL,
            spacing=6 if stacked else 8,
        )

        label = Gtk.Label(label="Local AI")
        label.add_css_class("voxa-section")

        self._items = Gtk.StringList.new([])
        self._dropdown = Gtk.DropDown(model=self._items)
        self._dropdown.set_sensitive(False)

        button_factory = Gtk.SignalListItemFactory()
        button_factory.connect("setup", self._setup_button_label)
        button_factory.connect("bind", self._bind_button_label)
        self._dropdown.set_factory(button_factory)

        list_factory = Gtk.SignalListItemFactory()
        list_factory.connect("setup", self._setup_list_label)
        list_factory.connect("bind", self._bind_list_label)
        self._dropdown.set_list_factory(list_factory)

        self._backend_items = Gtk.StringList.new(BACKENDS)
        self._backend_dropdown = Gtk.DropDown(model=self._backend_items)
        self._backend_dropdown.set_selected(BACKEND_VALUES.index("ollama"))

        self.on_model_selected = on_model_selected
        self.on_backend_selected = on_backend_selected
        self.on_status_clicked = on_status_clicked
        self._models: list[str] = []
        self._updating = False
        self._backend_updating = False
        self._dropdown.connect("notify::selected", self._on_selected)
        self._backend_dropdown.connect("notify::selected", self._on_backend_selected)

        # Whether the chosen AI engine is answering: a coloured dot and one word,
        # a button whose click takes the engine Voxa owns offline and back (#27).
        self._status = Gtk.Button()
        self._status.add_css_class("voxa-ai-status")
        self._status.set_visible(False)
        self._status.connect("clicked", lambda *_: self.on_status_clicked() if self.on_status_clicked else None)
        # The window may replace the built-in hints with what its click really
        # takes (a server Voxa owns vs one of the system); None keeps the defaults.
        self.status_hint: Callable[[str], str] | None = None
        if stacked:
            # Same look as the FACIAL QUALITY caption above it.
            label.set_label("LOCAL AI")
            label.remove_css_class("voxa-section")
            label.add_css_class("voxa-control-caption")
            label.set_xalign(0)
            label.set_halign(Gtk.Align.START)
            self._dropdown.set_halign(Gtk.Align.START)
            engine_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            engine_row.append(self._backend_dropdown)
            engine_row.append(self._status)
            self.append(label)
            self.append(self._dropdown)
            self.append(engine_row)
        else:
            self.append(label)
            self.append(self._dropdown)
            self.append(self._backend_dropdown)
            self.append(self._status)
        self._status_state = ""

    def set_status(self, state: str, detail: str = "") -> None:
        """Show "online", "starting" or "offline"; anything else hides the indicator.

        ``detail`` names the graphics card in use, so the dot reads
        "● Online · card 0" once a card has been chosen.
        """
        text = AI_STATUS.get(state, "")
        if text and detail:
            text = f"{text} · {detail}"
        for name in AI_STATUS:
            self._status.remove_css_class(f"voxa-ai-{name}")
        self._status_state = state if text else ""
        self._status.set_label(text)
        self._status.set_visible(bool(text))
        if text:
            self._status.add_css_class(f"voxa-ai-{state}")
            hint = self.status_hint(state) if self.status_hint is not None else AI_STATUS_HINTS[state]
            if detail:
                hint = f"{hint} — {detail}"
            if detail == GPU_CPU_FULL_LABEL:
                # Issue #144: say why the brain fell back to the processor and
                # offer the fix, where rhY saw the bare "CPU (GPUs full)".
                hint = f"{hint}. {CPU_FALLBACK_EXPLANATION}"
            self._status.set_tooltip_text(hint)

    def get_status(self) -> str:
        return self._status_state

    def _setup_button_label(self, _factory, list_item: Gtk.ListItem) -> None:
        lbl = Gtk.Label(xalign=0)
        lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        lbl.set_width_chars(12)
        lbl.set_max_width_chars(MAX_BUTTON_CHARS)
        list_item.set_child(lbl)

    def _bind_button_label(self, _factory, list_item: Gtk.ListItem) -> None:
        item = list_item.get_item()
        if item is None:
            return
        text = item.get_string()
        lbl = list_item.get_child()
        lbl.set_text(text)
        lbl.set_tooltip_text(text)

    def _setup_list_label(self, _factory, list_item: Gtk.ListItem) -> None:
        lbl = Gtk.Label(xalign=0)
        list_item.set_child(lbl)

    def _bind_list_label(self, _factory, list_item: Gtk.ListItem) -> None:
        item = list_item.get_item()
        if item is None:
            return
        lbl = list_item.get_child()
        lbl.set_text(item.get_string())

    def set_models(
        self, models: list[str], selected: str = "", reachable: bool = True, backend: str = "ollama"
    ) -> None:
        """Fill the dropdown from a model list without triggering the callback.

        The dropdown always shows a real model name, never GTK's empty "(None)":

        * the configured ``selected`` model is selected when it is in the list;
        * a reachable Ollama whose list is missing the configured model shows it
          with ``(not installed)`` instead of silently dropping it - the name is
          one Ollama should have from ``/api/tags``, so "missing" really means
          "not installed".  llama.cpp lists brain labels, and a label that is
          not in the current list is not a missing model: it keeps its old
          behaviour and the first item is simply selected;
        * otherwise the first item is selected.
        """
        self._updating = True
        try:
            self._models = list(models)
            if not self._models:
                self._items.splice(0, self._items.get_n_items(), [EMPTY_LABEL])
                self._dropdown.set_sensitive(False)
            else:
                items = list(self._models)
                if selected and selected in items:
                    sel_index = items.index(selected)
                elif selected and reachable and backend == "ollama":
                    items.append(selected + NOT_INSTALLED_SUFFIX)
                    sel_index = len(items) - 1
                else:
                    sel_index = 0
                self._items.splice(0, self._items.get_n_items(), items)
                self._dropdown.set_selected(sel_index)
                self._dropdown.set_sensitive(True)
            self._dropdown.set_tooltip_text(self.get_selected() or None)
        finally:
            self._updating = False

    def get_selected(self) -> str:
        if not self._models:
            return ""
        item = self._dropdown.get_selected_item()
        return item.get_string() if item is not None else ""

    def set_backend(self, backend: str) -> None:
        """Select the backend ("llamacpp", "ollama" or "strata") without triggering the callback."""
        index = BACKEND_VALUES.index(backend) if backend in BACKEND_VALUES else BACKEND_VALUES.index("ollama")
        self._backend_updating = True
        try:
            self._backend_dropdown.set_selected(index)
        finally:
            self._backend_updating = False

    def get_backend(self) -> str:
        item = self._backend_dropdown.get_selected_item()
        text = item.get_string() if item is not None else ""
        for label, value in zip(BACKENDS, BACKEND_VALUES, strict=True):
            if text == label:
                return value
        return "ollama"

    def _on_selected(self, *_args) -> None:
        self._dropdown.set_tooltip_text(self.get_selected() or None)
        if self._updating or not self._models or self.on_model_selected is None:
            return
        self.on_model_selected(self.get_selected())

    def _on_backend_selected(self, *_args) -> None:
        if self._backend_updating or self.on_backend_selected is None:
            return
        index = self._backend_dropdown.get_selected()
        backend = BACKEND_VALUES[index] if 0 <= index < len(BACKEND_VALUES) else "ollama"
        self.on_backend_selected(backend)
