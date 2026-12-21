"""The editor receives exactly one complete paste, never a partial correction."""
import pytest

from voxa.agent.tools import typing


@pytest.mark.parametrize("failure", ["none", "clipboard", "focus", "session", "timeout"])
def test_paste_delivery(monkeypatch, failure):
    monkeypatch.delenv("VOXA_SIMULATE_ACTIONS", raising=False)
    written, keys = [], []
    windows = iter(["42", "99" if failure == "focus" else "42"])

    def press(key):
        keys.append(key)
        if failure == "timeout":
            raise TimeoutError

    monkeypatch.setattr(typing, "press_keys", press)

    def deliver():
        typing.paste_dictation(
            "Café, one two. ", write=written.append,
            read=lambda: "old" if failure == "clipboard" else written[-1],
            active=lambda: next(windows), ready=lambda: failure != "session",
        )

    if failure == "none":
        deliver()
    else:
        with pytest.raises(typing.PasteError):
            deliver()
    assert written == ["Café, one two. "]
    assert keys == (["ctrl+v"] if failure in ("none", "timeout") else [])
