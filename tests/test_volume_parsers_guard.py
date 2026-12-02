"""Never-tested parsing helpers of voxa/agent/tools/volume.py.

tests/test_volume_tool.py (10 tests) drives the system_volume HANDLER end to
end with a fake subprocess.run (louder/quieter/mute/unmute/mocked pactl) but
never names these two internals. At this tip (``strata/f603-voxa-reminders-
store-helpers-guard``, the guard-chain tip this task resets onto) both
``git grep -cw _clamp -- tests`` and ``git grep -cw _parse_volume -- tests``
are EMPTY. The helpers are pure: no subprocess, no simulation, no pactl is
touched by calling them - and the module imports offline (the gate sets
PYTHONPATH=/Voxa/.venv/lib/python3.14/site-packages for its aiohttp).

Observed behaviour is the contract: every assert below was re-probed at this
tip and is pinned as-is, including the measured quirks - ``_clamp`` runs its
value through plain ``int()``, which strips whitespace (' 12 ' -> 12) and
accepts an explicit plus ('+7' -> 7) but rejects a decimal dot ('12.0' ->
None); ``_parse_volume``'s regex takes only 1-3 digits, so '1000%' matches
the trailing '000%' and yields 0, and re.search stops at the FIRST percent
('a 45% b 90% c' -> 45). The 0/150 constants are pinned only through the
clamp boundaries below, never re-asserted directly. These are not new
expectations.
"""

from __future__ import annotations

import pytest

from voxa.agent.tools.volume import _clamp, _parse_volume


# --- _clamp -----------------------------------------------------------------


@pytest.mark.parametrize(
    "percent,expected",
    [
        ("0", 0),  # exact floor
        ("-5", 0),  # below the floor -> clamped to _MIN_VOLUME
        ("150", 150),  # exact max
        ("200", 150),  # above the max -> clamped to _MAX_VOLUME
        ("", None),  # int('') raises ValueError -> None
        ("abc", None),  # non-numeric -> None
        ("12.0", None),  # QUIRK: int() rejects the dot, no float fallback
    ],
)
def test_clamp_table(percent, expected):
    assert _clamp(percent) == expected


@pytest.mark.parametrize(
    "percent,expected",
    [
        (" 12 ", 12),  # QUIRK: int() strips surrounding whitespace
        ("+7", 7),  # QUIRK: int() accepts an explicit plus sign
    ],
)
def test_clamp_int_quirks(percent, expected):
    assert _clamp(percent) == expected


# --- _parse_volume -----------------------------------------------------------


def test_parse_volume_real_pactl_line():
    line = "Volume: mono: 45880 /  70% / -9.29 dB"
    assert _parse_volume(line) == 70


@pytest.mark.parametrize(
    "stdout,expected",
    [
        ("no percent here", None),
        ("0%", 0),
        ("100%", 100),
        ("%", None),
        ("", None),
    ],
)
def test_parse_volume_table(stdout, expected):
    assert _parse_volume(stdout) == expected


def test_parse_volume_1000_percent_quirk():
    # QUIRK: the regex is (\d{1,3})%, so on '1000%' the match starts at the
    # second digit and captures the trailing '000' -> 0, never 1000.
    assert _parse_volume("1000%") == 0


def test_parse_volume_first_match_wins():
    # re.search scans left to right and returns the FIRST percent; the later
    # 90% is never seen.
    assert _parse_volume("a 45% b 90% c") == 45


if __name__ == "__main__":  # pragma: no cover
    pytest.main()
