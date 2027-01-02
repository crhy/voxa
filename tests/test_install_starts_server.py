"""#112, #71: after an Ollama install or update finishes, the tail of the flow
refreshes the model list and (when the welcome flow sent the user here) installs
her own brain. The server restart itself now happens inside the update flow, before
its re-check (#185 step 3 — covered by tests/test_ollama_update.py), so finishing
here must not restart a second time."""

from types import SimpleNamespace

import pytest

window = pytest.importorskip("voxa.window")


def _fake(welcome_followup: bool) -> SimpleNamespace:
    calls: list[str] = []
    fake = SimpleNamespace(
        _installing=True,
        _welcome_followup=welcome_followup,
        _toast=lambda _message: None,
        _refresh_ollama_models=lambda: calls.append("refresh"),
        _install_welcome_brain=lambda: calls.append("own brain"),
        calls=calls,
    )
    return fake


def _finish(fake: SimpleNamespace, success: bool) -> None:
    dialog = SimpleNamespace(close=lambda: None)
    window.MainWindow._on_install_finished(fake, dialog, success, "done")


def test_a_finished_ollama_update_refreshes_then_downloads_without_a_second_restart() -> None:
    fake = _fake(welcome_followup=True)
    _finish(fake, True)
    # The restart already happened inside the update flow before its re-check
    # (#185 step 3), so finishing here only refreshes the model list and then
    # installs Voxa's own brain — a restart attribute would fail this loudly.
    assert fake.calls == ["refresh", "own brain"]
    assert fake._installing is False


def test_a_failed_update_starts_nothing() -> None:
    fake = _fake(welcome_followup=True)
    _finish(fake, False)
    assert fake.calls == []


def test_a_finished_update_without_the_welcome_followup_only_refreshes() -> None:
    fake = _fake(welcome_followup=False)
    _finish(fake, True)
    assert fake.calls == ["refresh"]