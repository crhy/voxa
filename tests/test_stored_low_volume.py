"""Issue #187: versions up to 0.1.14 could leave her volume lowered in the sound server, also after a restart."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("gi")

from voxa import speech

Gst = speech._ensure_gstreamer()


class Element:
    def __init__(self, factory: str, volume: float) -> None:
        self.volume, self.factory = volume, factory

    def get_factory(self):
        return SimpleNamespace(get_name=lambda: self.factory)

    def get_property(self, _name: str) -> float:
        return self.volume

    def set_property(self, _name: str, value: float) -> None:
        self.volume = value


@pytest.mark.parametrize(("factory", "stored", "after"), [
    ("pulsesink", speech.DUCK_GAIN, 1.0),  # what an interrupted reply left behind
    ("pulsesink", 0.63 ** 3, 0.63 ** 3),  # the nearest step in a mixer is the user's own setting
    ("pulsesink", 1.0, 1.0),
    ("volume", speech.DUCK_GAIN, speech.DUCK_GAIN),  # her own gain, lowered for this moment
])
def test_only_the_leftover_volume_is_put_back(factory, stored, after) -> None:
    element = Element(factory, stored)
    steps = iter([(Gst.IteratorResult.OK, element), (Gst.IteratorResult.DONE, None)])
    pipeline = SimpleNamespace(iterate_recurse=lambda: SimpleNamespace(next=lambda: next(steps)))
    assert speech._forget_stored_duck(pipeline) is False  # a timeout that runs once
    assert element.volume == after
