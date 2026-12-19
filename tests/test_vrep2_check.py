"""Task vrep2r: the one-button end-user setup check (``voxatest check`` with no report).

The level math, the verdict thresholds, the volume rule (never lower without
being asked), the case selection, the whole orchestrated check against fixture
hardware, and the report it writes through vrep1's own machinery - the CLI runs
headless on the fixtures, so no test touches a microphone, a speaker or the
network.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import pytest

from voxatest import checkmysetup as cms
from voxatest.__main__ import main


def _write_wav(path: Path, amplitude: float, seconds: float = 0.5, rate: int = 16000) -> None:
    """A synthetic 16-bit WAV: a sine at ``amplitude`` (full scale 1.0)."""
    import numpy as np

    t = np.arange(int(rate * seconds)) / rate
    samples = (np.sin(2 * math.pi * 220.0 * t) * amplitude * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def _sine(amplitude: float, seconds: float = 0.5, rate: int = 16000) -> list[float]:
    import numpy as np

    t = np.arange(int(rate * seconds)) / rate
    return (np.sin(2 * math.pi * 220.0 * t) * amplitude).tolist()


# --------------------------------------------------------------------------- level math


def test_level_math_measures_a_known_sine():
    loud = _sine(0.5)
    assert cms.peak_dbfs(loud) == pytest.approx(-6.0, abs=0.2)
    assert cms.rms_dbfs(loud) == pytest.approx(-9.0, abs=0.3)
    quiet = _sine(0.01)
    assert cms.rms_dbfs(quiet) == pytest.approx(cms.rms_dbfs(loud) - 34.0, abs=0.2)


def test_level_math_handles_silence_and_int16():
    assert cms.rms_dbfs([0.0] * 100) == cms.SILENCE_DBFS
    assert cms.peak_dbfs([0.0] * 100) is None
    assert cms.peak_dbfs([]) is None
    assert cms.rms_dbfs(None) is None
    # Raw 16-bit integers measure the same as their float equivalents.
    as_int = [int(v * 32767) for v in _sine(0.5)]
    assert cms.peak_dbfs(as_int) == pytest.approx(cms.peak_dbfs(_sine(0.5)), abs=0.1)


def test_clipping_ratio_sees_distortion():
    clipped = [1.0 if i % 2 == 0 else -1.0 for i in range(1000)]
    assert cms.clipping_ratio(clipped) == pytest.approx(1.0)
    clean = _sine(0.3)
    assert cms.clipping_ratio(clean) == 0.0
    almost = _sine(0.96)  # above the -0.5 dBFS threshold
    assert cms.clipping_ratio(almost) > 0.0


def test_audibility_gap_threshold():
    assert cms.is_audible(cms.audibility_gap_db(-20.0, -40.0))  # 20 dB over the floor
    assert not cms.is_audible(cms.audibility_gap_db(-40.0, -40.0))
    assert cms.audibility_gap_db(-20.0, None) is None
    assert cms.MIN_AUDIBLE_GAP_DB == 6.0


# --------------------------------------------------------------------------- verdicts


def test_mic_verdict_thresholds():
    status, detail, advice = cms.mic_verdict(None, -60.0, 0.0)
    assert status == cms.NEEDS_ATTENTION and "heard nothing" in detail
    status, _, advice = cms.mic_verdict(-1.0, -60.0, 0.5)
    assert status == cms.NEEDS_ATTENTION and "gain down" in advice
    status, _, advice = cms.mic_verdict(-40.0, -40.0, 0.0)  # peak sits in the floor
    assert status == cms.NEEDS_ATTENTION and "gain up" in advice
    status, detail, _ = cms.mic_verdict(-6.0, -60.0, 0.0)
    assert status == cms.GOOD and "clearly" in detail


def test_speaker_verdict_never_blames_the_volume_it_cannot_see():
    status, detail, _advice = cms.speaker_verdict(-20.0, -60.0, 60, True)
    assert status == cms.NEEDS_ATTENTION and "muted" in detail
    status, _, _ = cms.speaker_verdict(-20.0, -60.0, 60, False)
    assert status == cms.GOOD
    status, _, advice = cms.speaker_verdict(-60.0, -58.0, 100, False)  # under the floor, volume maxed
    assert status == cms.NEEDS_ATTENTION and "Raise the output volume" in advice


def test_echo_and_wake_verdicts():
    assert cms.echo_verdict(15.0, "dtln")[0] == cms.GOOD
    assert cms.echo_verdict(2.0, "webrtc")[0] == cms.NEEDS_ATTENTION
    assert cms.echo_verdict(None, None)[0] == cms.SKIPPED
    assert cms.wake_verdict(2, 2)[0] == cms.GOOD
    assert cms.wake_verdict(1, 2)[0] == cms.NEEDS_ATTENTION
    assert cms.wake_verdict(0, 2)[0] == cms.NEEDS_ATTENTION


def test_speed_verdict_names_the_slow_half():
    fast = [{"passed": True, "stt_ms": 200, "reply_start_ms": 800}]
    assert cms.speed_verdict(fast)[0] == cms.GOOD
    slow_stt = [{"passed": True, "stt_ms": 5000, "reply_start_ms": 800}]
    status, detail, _ = cms.speed_verdict(slow_stt)
    assert status == cms.NEEDS_ATTENTION and "CPU" in detail
    slow_brain = [{"passed": True, "stt_ms": 200, "reply_start_ms": 12000}]
    status, detail, _ = cms.speed_verdict(slow_brain)
    assert status == cms.NEEDS_ATTENTION and "brain" in detail
    assert cms.speed_verdict([])[0] == cms.SKIPPED


# --------------------------------------------------------------------------- volume rule


def test_volume_plan_never_lowers():
    assert cms.volume_raise_plan(60) == [65, 70, 75, 80, 85, 90, 95, 100]
    assert cms.volume_raise_plan(100) == []
    assert cms.volume_raise_plan(98) == [100]
    assert cms.volume_raise_plan(None) == []
    with pytest.raises(ValueError):
        cms.set_volume_checked(lambda *args: (0, ""), "@DEFAULT_SINK@", 50, 60)
    calls: list[tuple] = []
    cms.set_volume_checked(lambda *args: calls.append(args) or (0, ""), "@DEFAULT_SINK@", 80, 60)
    assert calls == [("set-sink-volume", "@DEFAULT_SINK@", "80%")]


# --------------------------------------------------------------------------- case selection


def test_speed_case_selection_is_deterministic_and_spread():
    cases = [{"id": f"c{i:03d}", "category": f"cat{i % 3}", "prompt": f"prompt {i}"} for i in range(123)]
    picked = cms.select_speed_cases(cases)
    assert len(picked) == cms.SPEED_CASE_COUNT
    assert picked == cms.select_speed_cases(list(cases))  # same file, same cases, every time
    ids = [case["id"] for case in picked]
    assert len(set(ids)) == len(ids)
    assert ids[0] == "c000" and ids[-1] == "c122"  # spread across the whole file
    assert len({case["id"] for case in cms.select_speed_cases(cases[:5])}) == 5  # a small file is used whole


def test_shipped_wide_case_file_loads():
    cases = cms.load_speed_cases(cms.default_cases_wide_path())
    assert len(cases) >= 100
    assert all(case.get("prompt") for case in cases)
    assert len(cms.select_speed_cases(cases)) == cms.SPEED_CASE_COUNT


# --------------------------------------------------------------------------- the orchestrated check


def _good_fixture(tmp_path: Path) -> Path:
    directory = tmp_path / "fixtures-good"
    directory.mkdir()
    _write_wav(directory / "floor.wav", 0.002)
    _write_wav(directory / "mic.wav", 0.5)
    _write_wav(directory / "voice.wav", 0.5)
    (directory / "manifest.json").write_text(json.dumps({
        "floor_recording": "floor.wav",
        "mic_recording": "mic.wav",
        "voice_recording": "voice.wav",
        "output_volume_percent": 60,
        "output_muted": False,
        "erle_db": 18.0,
        "echo_mode": "dtln",
        "wake_heard": True,
        "wake_transcript": "vox what time is it",
        "speed_timings": [{"passed": True, "stt_ms": 200, "route_ms": 40,
                           "reply_start_ms": 900, "total_ms": 1600}],
    }))
    return directory


def test_full_check_on_a_good_setup_is_good(tmp_path):
    hardware = cms.FixtureHardware(_good_fixture(tmp_path))
    cases = cms.load_speed_cases(cms.default_cases_wide_path())
    result = cms.run_setup_check(hardware, cases=cases)
    assert result.status == cms.GOOD, result.verdict_summary()
    assert [step.name for step in result.steps] == list(cms.STEP_ORDER)
    assert all(step.status == cms.GOOD for step in result.steps[:5])
    assert "everything checks out" in result.verdict_summary()


def test_quiet_speakers_fail_the_check_but_the_mic_step_still_runs(tmp_path):
    directory = _good_fixture(tmp_path)
    _write_wav(directory / "voice.wav", 0.002)  # the test voice now sits in the floor
    hardware = cms.FixtureHardware(directory)
    cases = cms.load_speed_cases(cms.default_cases_wide_path())
    result = cms.run_setup_check(hardware, cases=cases)
    assert result.status == cms.NEEDS_ATTENTION
    speakers = result.step(cms.STEP_SPEAKERS)
    assert speakers is not None and speakers.status == cms.NEEDS_ATTENTION
    assert result.step(cms.STEP_MIC).status == cms.GOOD


def test_cancel_stops_the_check(tmp_path):
    hardware = cms.FixtureHardware(_good_fixture(tmp_path))
    result = cms.run_setup_check(hardware, cases=[], cancel=lambda: True)
    assert result.status == cms.CANCELLED
    assert len(result.steps) <= 1  # the microphone step runs, then it stops


def test_declined_consent_skips_the_sounding_steps(tmp_path):
    hardware = cms.FixtureHardware(_good_fixture(tmp_path))
    cases = cms.load_speed_cases(cms.default_cases_wide_path())
    result = cms.run_setup_check(hardware, cases=cases, confirm=lambda message: False)
    assert result.step(cms.STEP_SPEAKERS).status == cms.SKIPPED
    assert result.step(cms.STEP_ECHO).status == cms.SKIPPED
    assert not any("test voice" in spoken or "echo test" in spoken for spoken in hardware.spoken)


# --------------------------------------------------------------------------- the report


def test_check_report_reuses_the_vrep1_report_machinery(tmp_path):
    hardware = cms.FixtureHardware(_good_fixture(tmp_path))
    cases = cms.load_speed_cases(cms.default_cases_wide_path())
    result = cms.run_setup_check(hardware, cases=cases)
    files = cms.build_check_report_files(code="TESTCODE", result=result)
    assert "report.txt" in files and "system.json" in files and "logs/setup-check.log" in files
    assert b"VoxaTest setup check" in files["report.txt"]
    assert b"microphone" in files["logs/setup-check.log"]
    assert cms.send_summary(result).startswith("VoxaTest setup check: ")
    from voxa import report as voxa_report

    zip_bytes = voxa_report.zip_report_files(files)
    folder = tmp_path / "report"
    voxa_report.write_report(folder, files, zip_bytes)
    assert (folder / "report.zip").read_bytes() == zip_bytes


def test_transcripts_stay_out_unless_asked_for():
    result = cms.CheckResult(status=cms.GOOD, transcripts=["wake attempt 1: vox what time is it"])
    without = cms.format_check_log(result)
    with_transcripts = cms.format_check_log(result, include_transcripts=True)
    assert "vox what time is it" not in without
    assert "vox what time is it" in with_transcripts


# --------------------------------------------------------------------------- the CLI


def test_cli_check_runs_headless_on_fixtures_and_writes_a_report(tmp_path, capsys):
    fixtures = _good_fixture(tmp_path)
    reports = tmp_path / "reports"
    code = main(["check", "--offline-fixtures", str(fixtures), "--yes", "--report-dir", str(reports)])
    assert code == 0, capsys.readouterr().out
    written = list(reports.glob("setup-check-*/report.txt"))
    assert len(written) == 1
    assert "VoxaTest setup check" in written[0].read_text()
    out = capsys.readouterr().out
    assert "@@VOXATEST" in out
    assert "check_done" in out


def test_cli_check_exits_one_when_something_needs_attention(tmp_path, capsys):
    fixtures = _good_fixture(tmp_path)
    _write_wav(fixtures / "voice.wav", 0.002)  # speakers inaudible over the floor
    reports = tmp_path / "reports"
    code = main(["check", "--offline-fixtures", str(fixtures), "--yes", "--report-dir", str(reports)])
    assert code == 1
    assert list(reports.glob("setup-check-*/report.txt"))