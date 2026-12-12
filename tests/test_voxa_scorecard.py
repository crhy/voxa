"""The scorecard's numbers, checked against the synthetic fixtures (task vqual1).

The fixtures are anonymised stand-ins for the real log formats: actions.jsonl rows, barge.log
trace lines (both the current ``request heard turn_ms=`` shape and the older ``request heard=``
shape) and a VoxaTest run report. Nothing here reads rhY's own logs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools import voxa_scorecard as sc

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "scorecard"
ACTIONS = FIXTURES / "actions.jsonl"
BARGE = FIXTURES / "barge.log"
VOXATEST = FIXTURES / "voxatest_report.json"


@pytest.fixture(scope="module")
def score() -> dict:
    return sc.build_scorecard(ACTIONS, BARGE, [VOXATEST])


def test_request_counts_and_routes(score):
    assert score["requests"]["total"] == 7
    assert score["requests"]["by_route"] == {"dictation": 1, "model": 2, "search": 1, "tool": 3}


def test_failures_by_tool_with_heard_text(score):
    failures = score["failures_by_tool"]
    assert list(failures) == ["close_app"]
    assert failures["close_app"]["count"] == 1
    item = failures["close_app"]["items"][0]
    assert item["heard"] == "Close Brutal Chess"
    assert item["time"] == "2026-12-01T10:01:02"


def test_act_ms_percentiles(score):
    open_app = score["act_ms_by_tool"]["open_app"]
    assert (open_app["count"], open_app["mean"], open_app["p50"], open_app["p90"]) == (2, 105.0, 100.0, 110.0)
    everything = score["act_ms_all"]
    assert everything["count"] == 7
    assert (everything["p50"], everything["p90"]) == (110.0, 2000.0)


def test_refusals_only_scan_the_opening(score):
    refusals = score["refusals"]
    assert refusals["count"] == 1
    item = refusals["items"][0]
    assert item["speech"].startswith("I can't write that essay")
    # The poem row carries "I cannot" past the 120-char scan limit: not a refusal.
    assert "Read me a poem" not in [entry["heard"] for entry in refusals["items"]]


def test_duplicates_grouped_by_heard_text(score):
    duplicates = score["duplicates"]
    assert (duplicates["groups"], duplicates["extra"]) == (1, 1)
    item = duplicates["items"][0]
    assert item["heard"] == "open libreoffice"
    assert item["count"] == 2
    assert (item["first"], item["last"]) == ("2026-12-01T10:00:01", "2026-12-01T10:02:30")


def test_latency_percentiles_from_speak_start_turn_ms(score):
    latency = score["latency_ms"]
    assert latency["count"] == 4
    assert latency["unmeasured_turns"] == 1
    assert (latency["p50"], latency["p90"], latency["p99"]) == (700, 1500, 1500)
    assert latency["mean"] == 1000.0
    assert (latency["min"], latency["max"]) == (600, 1500)


def test_orphan_speak_start_is_not_a_latency_sample(tmp_path):
    log = tmp_path / "orphan.log"
    log.write_text(
        "09:59:00.000 speak-start path='whole-reply' conversation=True turn_ms=400 text='x'\n",
        encoding="utf-8",
    )
    events, skipped = sc.parse_barge(log)
    values, unmeasured = sc.latency_values(events)
    assert (values, unmeasured, skipped) == ([], 0, 0)


def test_taken_classifications(score):
    counts = score["wake_word_free"]["taken"]["counts"]
    assert counts["wake_word"] == 3
    assert counts["dictation_mode"] == 3
    assert counts["misheard_wake"] == 3
    assert counts["followup_allowed"] == 1
    assert counts["violation_long_in_window"] == 1
    assert counts["violation_no_window"] == 1
    assert counts["empty"] == 0


def test_ignored_captures_are_never_violations(score):
    ignored = score["wake_word_free"]["ignored"]["counts"]
    assert ignored["followup_allowed"] == 1
    assert ignored["violation_no_window"] == 1  # would be a violation if it had been taken
    assert score["verdict"]["wake_word_violations"] == 2


def test_verdict_lists_each_violation_with_time_and_text(score):
    verdict = score["verdict"]
    assert not verdict["ok"]
    assert verdict["wake_word_violations"] == 2
    by_time = {item["time"]: item for item in verdict["items"]}
    assert by_time["10:02:05.000"]["why"] == "long_or_narration"
    assert by_time["10:02:05.000"]["text"].startswith("She said she would meet us")
    assert by_time["10:00:20.000"]["why"] == "no_window_open"


def test_old_request_format_counts_as_taken(score):
    # The 10:00:20 violation came from the older ``request heard='...'`` line shape.
    taken_no_window = score["wake_word_free"]["taken"]["items"]["violation_no_window"]
    assert len(taken_no_window) == 1
    assert taken_no_window[0]["text"].startswith("And then she told me")


def test_exact_wake_and_misheard_wake_are_distinct():
    assert sc.has_exact_wake("Voxa what time is it", "voxa")
    assert sc.has_exact_wake("Voxa, open Pluma", "voxa")
    assert sc.has_exact_wake("Okay Voxa open the browser", "voxa")
    assert not sc.has_exact_wake("Fox of paws", "voxa")
    assert not sc.has_exact_wake("Vloksa what is the weather", "voxa")
    assert not sc.has_exact_wake("Box open Pluma", "voxa")


def test_voxatest_pass_rate_per_category(score):
    voxatest = score["voxatest"]
    report = voxatest["reports"][0]
    assert (report["passed"], report["total"], report["pass_rate"]) == (3, 4, 75.0)
    assert report["by_category"]["desktop_apps"] == {"total": 3, "passed": 2, "rate": 66.7}
    assert report["by_category"]["web_searches"] == {"total": 1, "passed": 1, "rate": 100.0}
    assert voxatest["aggregate"] == {"total": 4, "passed": 3, "pass_rate": 75.0}


def test_percentile_edge_cases():
    assert sc.percentile([], 50) is None
    assert sc.percentile([5], 99) == 5
    assert sc.percentile([1, 2, 3, 4], 50) == 2
    assert sc.percentile([600, 700, 1200, 1500], 90) == 1500


def test_midnight_rollover_keeps_events_in_order(tmp_path):
    log = tmp_path / "midnight.log"
    log.write_text(
        "23:59:50.000 user-end turn_ms=0\n"
        "23:59:55.000 speak-start path='whole-reply' conversation=True turn_ms=100 text='x'\n"
        "00:00:10.000 user-end turn_ms=0\n",
        encoding="utf-8",
    )
    events, skipped = sc.parse_barge(log)
    assert skipped == 0
    assert events[-1]["seconds"] - events[0]["seconds"] == 20.0


def test_unparseable_lines_are_counted(score):
    assert score["settings"]["barge_lines_skipped"] == 1
    assert score["settings"]["actions_lines_skipped"] == 0


def test_markdown_renders_the_same_numbers(score):
    markdown = sc.render_markdown(score)
    assert "## Verdict" in markdown
    assert "Wake-word violations: 2 - FAIL" in markdown
    assert "| tool | 3 |" in markdown
    assert "p50: 700 ms" in markdown
    assert "desktop_apps: 2/3 (66.7%)" in markdown


def test_exit_codes(tmp_path, capsys):
    assert sc.main([str(ACTIONS), str(BARGE), str(VOXATEST)]) == 1  # violations found
    capsys.readouterr()
    clean_actions = tmp_path / "clean.jsonl"
    clean_actions.write_text(
        '{"time": "2026-12-02T10:00:00", "heard": "Voxa hello", "route": "tool", "tool": "", '
        '"ok": true, "speech": "Hello.", "timings": {}}\n',
        encoding="utf-8",
    )
    clean_barge = tmp_path / "clean.log"
    clean_barge.write_text(
        "10:00:00.000 request heard turn_ms=0 heard='Voxa hello' text='hello'\n",
        encoding="utf-8",
    )
    assert sc.main([str(clean_actions), str(clean_barge)]) == 0  # clean verdict
    capsys.readouterr()
    assert sc.main([str(tmp_path / "missing.jsonl"), str(BARGE)]) == 2  # bad input
    capsys.readouterr()