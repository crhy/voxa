from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

from voxa.ui.model_selector import AI_STATUS, MAX_BUTTON_CHARS, ModelSelector  # noqa: E402


def test_programmatic_update_does_not_fire_callback() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_model_selected=fired.append)
    selector.set_models(["qwen3.8", "llama3"], selected="llama3")
    assert selector.get_selected() == "llama3"
    assert fired == []
    selector.set_models(["qwen3.8"])
    assert fired == []


def test_user_selection_fires_callback() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_model_selected=fired.append)
    selector.set_models(["qwen3.8", "llama3"])
    # set_models() leaves the first item selected, so a user picking the other
    # one is the real change that must fire the callback.
    selector._dropdown.set_selected(1)
    assert fired == ["llama3"]


def test_empty_model_list() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_model_selected=fired.append)
    selector.set_models([])
    assert not selector._dropdown.get_sensitive()
    assert selector._items.get_n_items() == 1
    assert selector._items.get_item(0).get_string() == "No models available"
    assert selector.get_selected() == ""
    selector._dropdown.set_selected(0)
    assert fired == []


def test_backend_dropdown_exists_and_defaults_to_ollama() -> None:
    selector = ModelSelector()
    backend = selector._backend_dropdown
    assert isinstance(backend, Gtk.DropDown)
    items = [backend.get_model().get_string(i) for i in range(backend.get_model().get_n_items())]
    assert items == ["llama.cpp", "Ollama", "Strata"]
    assert backend.get_selected() == 1
    assert selector.get_backend() == "ollama"


def test_set_backend_does_not_fire_callback() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_backend_selected=fired.append)
    selector.set_backend("ollama")
    assert selector.get_backend() == "ollama"
    assert fired == []
    selector.set_backend("llamacpp")
    assert fired == []


def test_user_backend_choice_fires_callback_with_backend_id() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_backend_selected=fired.append)
    # The selector starts on Ollama (index 1), so switch away first.
    selector._backend_dropdown.set_selected(0)
    assert fired == ["llamacpp"]
    selector._backend_dropdown.set_selected(1)
    assert fired == ["llamacpp", "ollama"]


def test_backend_dropdown_is_a_real_control_not_a_label() -> None:
    selector = ModelSelector()
    backend = selector._backend_dropdown
    assert backend.get_sensitive()
    assert not isinstance(backend, Gtk.Label)


def test_long_model_name_get_selected_returns_full_name() -> None:
    long_name = "hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S" * 2
    selector = ModelSelector()
    selector.set_models([long_name])
    assert selector.get_selected() == long_name


def test_dropdown_tooltip_is_full_name_after_set_models() -> None:
    long_name = "hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S" * 2
    selector = ModelSelector()
    selector.set_models([long_name])
    assert selector._dropdown.get_tooltip_text() == long_name


def test_button_and_list_factories_are_set_and_different() -> None:
    selector = ModelSelector()
    button_factory = selector._dropdown.get_factory()
    list_factory = selector._dropdown.get_list_factory()
    assert button_factory is not None
    assert list_factory is not None
    assert button_factory is not list_factory


def test_max_button_chars_constant() -> None:
    assert MAX_BUTTON_CHARS == 24


def test_three_backends_are_listed() -> None:
    selector = ModelSelector()
    items = [
        selector._backend_dropdown.get_model().get_string(i)
        for i in range(selector._backend_dropdown.get_model().get_n_items())
    ]
    assert items == ["llama.cpp", "Ollama", "Strata"]


def test_each_backend_maps_to_its_value() -> None:
    selector = ModelSelector()
    for index, value in enumerate(["llamacpp", "ollama", "strata"]):
        selector._backend_dropdown.set_selected(index)
        assert selector.get_backend() == value


def test_set_backend_strata_selects_third_without_callback() -> None:
    fired: list[str] = []
    selector = ModelSelector(on_backend_selected=fired.append)
    selector.set_backend("strata")
    assert selector._backend_dropdown.get_selected() == 2
    assert selector.get_backend() == "strata"
    assert fired == []


MODEL = "qwen3.5-0.8b-q4km:latest"


def test_empty_then_filled_selects_the_configured_model() -> None:
    # The fake backend is unreachable at first (empty list), then fills up.
    selector = ModelSelector()
    selector.set_models([], selected=MODEL)
    assert selector.get_selected() == ""
    selector.set_models(["othermodel", MODEL], selected=MODEL)
    assert selector.get_selected() == MODEL


def test_configured_model_missing_from_list_is_shown_not_installed() -> None:
    # A reachable backend whose list lacks the configured model still names it.
    selector = ModelSelector()
    selector.set_models(["othermodel"], selected=MODEL)
    items = [selector._items.get_string(i) for i in range(selector._items.get_n_items())]
    assert f"{MODEL} (not installed)" in items
    assert selector.get_selected() == f"{MODEL} (not installed)"


def test_unreachable_backend_shows_a_name_not_none() -> None:
    selector = ModelSelector()
    selector.set_models(["Ollama not running"], selected=MODEL, reachable=False)
    assert selector.get_selected() == "Ollama not running"
    assert selector._dropdown.get_sensitive()


def test_a_real_model_list_never_shows_none() -> None:
    # GTK's empty "(None)" placeholder is exactly what 2b removes: with a model
    # list and a configured model that is not in it, something is always selected.
    selector = ModelSelector()
    selector.set_models(["firstmodel", "secondmodel"], selected="absent-model")
    assert selector.get_selected() == "absent-model (not installed)"


def test_status_is_a_clickable_button_not_a_label() -> None:
    # crhy/voxa#27: the Online / Starting… / Offline words are a button whose
    # click takes the engine Voxa owns offline and brings it back.
    fired: list[int] = []
    selector = ModelSelector(on_status_clicked=lambda: fired.append(1))
    assert isinstance(selector._status, Gtk.Button)
    selector.set_status("online")
    selector._status.emit("clicked")
    assert fired == [1]


def test_status_button_keeps_the_state_text_and_colour_class() -> None:
    selector = ModelSelector()
    selector.set_status("online")
    assert selector._status.get_label() == AI_STATUS["online"]
    assert selector._status.has_css_class("voxa-ai-online")
    assert selector._status.get_visible()
    selector.set_status("nonsense")
    assert not selector._status.get_visible()


def test_status_button_tooltip_can_be_hinted_by_the_window() -> None:
    # The window owns what a click takes (Voxa's own engine vs a system one);
    # the selector only shows the hint it is given.
    selector = ModelSelector()
    selector.status_hint = lambda state: f"hint for {state}"
    selector.set_status("online")
    assert selector._status.get_tooltip_text() == "hint for online"


def test_status_button_is_mapped_and_sized_in_a_real_window() -> None:
    # crhy/voxa#27 review rule: prove the widget by measuring it under xvfb.
    from gi.repository import GLib

    window = Gtk.Window()
    selector = ModelSelector(stacked=True)
    window.set_child(selector)
    window.present()
    selector.set_status("online")
    ctx = GLib.MainContext.default()
    for _ in range(150):
        ctx.iteration(False)
    button = selector._status
    assert button.get_mapped()
    assert button.get_allocated_width() > 20
    assert button.get_allocated_height() > 10
    assert button.get_label() == AI_STATUS["online"]
    window.destroy()
