"""Never-tested hearing-calibration helpers in voxa/anccal.py.

``voxa/anccal.py`` lets Voxa play her own outputs until she can no longer hear
herself (the "how well did I cancel my own echo" summary she speaks, and the
filter state she saves between runs). The devices are injected by the caller,
so the pure helpers below run with no sound hardware, no GTK and no network:
``_safe``, ``profile_path``, ``spoken_summary``, ``save_profile`` and
``load_profile`` and the ``CalibrationResult`` they share. None of them were
referenced anywhere in tests/ before this file. Guarded exactly as measured at
this tip.
"""

from __future__ import annotations

import json
from pathlib import Path

from voxa.anccal import (
    CalibrationResult,
    _safe,
    load_profile,
    profile_path,
    save_profile,
    spoken_summary,
)


def _result(erle_db: float, delay: int = 0, state: dict | None = None) -> CalibrationResult:
    """A CalibrationResult with the fields the guarded helpers actually read."""
    return CalibrationResult(delay=delay, erle_db=erle_db, passes=1,
                             per_signal={}, state={} if state is None else state)


def test_safe_sanitises_device_names() -> None:
    assert _safe("a b/c") == "a_b_c"  # each run of unsafe chars -> a single "_"
    assert _safe("***") == "x"  # nothing filesystem-safe is left -> the "x" rule
    assert _safe("") == "x"  # empty name -> the "x" rule
    assert _safe("__sink 1__") == "sink_1"  # inner space -> "_", leading/trailing "_" stripped


def test_profile_path_honours_xdg_data_home(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    # base/voxa/hearing/<safe sink>__<safe source>.json, names run through _safe.
    assert profile_path("sink x", "src y") == tmp_path / "voxa" / "hearing" / "sink_x__src_y.json"
    # an entirely unsafe name collapses to the empty "x" rule on both sides.
    assert profile_path("***", "***") == tmp_path / "voxa" / "hearing" / "x__x.json"


def test_profile_path_defaults_to_home_without_xdg(monkeypatch) -> None:
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert profile_path("sink", "src") == (
        Path.home() / ".local/share" / "voxa" / "hearing" / "sink__src.json"
    )


def test_spoken_summary_four_erle_db_thresholds() -> None:
    # Pinned at the four measured buckets (35/25/15/5) with the exact strings.
    assert spoken_summary(_result(35.0)) == "I can't hear myself any more."
    assert spoken_summary(_result(25.0)) == "I can barely hear myself now."
    assert spoken_summary(_result(15.0)) == (
        "I still hear myself a little. Turning the speakers down or moving "
        "the microphone away from them will help."
    )
    assert spoken_summary(_result(5.0)) == (
        "I couldn't cancel my own sound. Check that the microphone can hear the speakers."
    )
    # The four buckets meet at these exact erle_db boundaries (>=30 / >=20 / >=10).
    assert spoken_summary(_result(30.0)) == "I can't hear myself any more."
    assert spoken_summary(_result(29.999)) == "I can barely hear myself now."
    assert spoken_summary(_result(20.0)) == "I can barely hear myself now."
    assert spoken_summary(_result(19.999)) == (
        "I still hear myself a little. Turning the speakers down or moving "
        "the microphone away from them will help."
    )
    assert spoken_summary(_result(10.0)) == (
        "I still hear myself a little. Turning the speakers down or moving "
        "the microphone away from them will help."
    )
    assert spoken_summary(_result(9.999)) == (
        "I couldn't cancel my own sound. Check that the microphone can hear the speakers."
    )


def test_save_and_load_profile_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    result = _result(12.0, delay=7, state={"k": [1, 2, 3], "taps": 4})

    saved = save_profile(result, "sink x", "src y")
    # save returns exactly the path profile_path names.
    assert saved == profile_path("sink x", "src y")
    # The file holds the filter plus the pair and volume it was saved for,
    # and a UTC timestamp.
    text = saved.read_text()
    profile = json.loads(text)
    assert profile["delay"] == 7
    assert profile["state"] == {"k": [1, 2, 3], "taps": 4}
    assert profile["sink"] == "sink x"
    assert profile["source"] == "src y"
    assert profile["level"] == 0.0
    assert set(profile) == {"delay", "state", "sink", "source", "level", "saved_at"}

    loaded = load_profile("sink x", "src y")
    # bytes-for-bytes: load reads back exactly what save wrote.
    assert loaded == profile
    assert json.dumps(loaded) == text


def test_load_profile_missing_file_is_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert load_profile("nope", "nada") is None


def test_load_profile_corrupt_file_is_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = profile_path("sink x", "src y")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ this is not json ]")
    assert load_profile("sink x", "src y") is None
