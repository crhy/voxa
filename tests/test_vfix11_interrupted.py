"""Issue #143: the yield and barge-in paths land a visible "Interrupted" state."""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no GTK display available")

from voxa.ui.assistant_view import STATE_CAPTIONS, STATE_HINTS  # noqa: E402
from voxa.ui.state import AssistantModel, AssistantState, can_transition  # noqa: E402
from voxa.ui.styles import VOXA_CSS  # noqa: E402


def test_interrupted_has_a_caption_and_a_hint() -> None:
    assert STATE_CAPTIONS[AssistantState.INTERRUPTED] == "Interrupted"
    assert STATE_HINTS[AssistantState.INTERRUPTED] == "Go ahead"


def test_interrupted_state_is_in_the_enum() -> None:
    assert AssistantState.INTERRUPTED.name == "INTERRUPTED"


@pytest.mark.parametrize("source", [
    AssistantState.LISTENING,
    AssistantState.THINKING,
    AssistantState.SPEAKING,
    AssistantState.WORKING,
])
def test_speaking_and_listening_can_reach_interrupted(source: AssistantState) -> None:
    assert can_transition(source, AssistantState.INTERRUPTED)


@pytest.mark.parametrize("source", [
    AssistantState.READY,
    AssistantState.WAITING,
    AssistantState.PAUSED,
    AssistantState.DICTATING,
])
def test_every_state_adjacent_to_speaking_can_reach_interrupted(source: AssistantState) -> None:
    """Issue #143 (task vrel23): the transitions this task opened. A spoken cancel/stop
    or a pause that cut off a reply lands INTERRUPTED from wherever it happened, so the
    states adjacent to speaking no longer reject it silently."""
    assert can_transition(source, AssistantState.INTERRUPTED)


def test_offline_and_error_still_refuse_interrupted() -> None:
    """Issue #143 (task vrel23): the new edges do not touch OFFLINE/ERROR semantics."""
    assert not can_transition(AssistantState.OFFLINE, AssistantState.INTERRUPTED)
    assert not can_transition(AssistantState.ERROR, AssistantState.INTERRUPTED)


def test_ready_can_land_interrupted_and_report_it() -> None:
    """Issue #143 (task vrel23): the repro - from READY the INTERRUPTED move used to be
    rejected silently; it now applies and fires the callback."""
    model = AssistantModel()
    seen: list[AssistantState] = []
    model.on_state_changed = lambda state, _detail: seen.append(state)
    assert model.set_state(AssistantState.READY)
    assert model.set_state(AssistantState.INTERRUPTED)
    assert model.state is AssistantState.INTERRUPTED
    assert seen[-1] is AssistantState.INTERRUPTED


def test_interrupted_recovers_to_listening() -> None:
    assert can_transition(AssistantState.INTERRUPTED, AssistantState.LISTENING)
    assert can_transition(AssistantState.INTERRUPTED, AssistantState.THINKING)


def test_model_lands_interrupted_and_reports_it() -> None:
    model = AssistantModel()
    seen: list[AssistantState] = []
    model.on_state_changed = lambda state, _detail: seen.append(state)
    assert model.set_state(AssistantState.READY)
    assert model.set_state(AssistantState.THINKING)
    assert model.set_state(AssistantState.SPEAKING)
    assert model.set_state(AssistantState.INTERRUPTED)
    assert model.state is AssistantState.INTERRUPTED
    assert seen[-1] is AssistantState.INTERRUPTED


def test_interrupted_caption_css_has_its_own_colour() -> None:
    assert ".voxa-assistant-view.interrupted .voxa-state" in VOXA_CSS
    # The interrupted caption is anchored to libadwaita's purple so it reads as
    # a distinct state rather than the default text colour.
    block = VOXA_CSS.split(".voxa-assistant-view.interrupted .voxa-state", 1)[1]
    assert "#a371f7" in block.split("}", 1)[0]