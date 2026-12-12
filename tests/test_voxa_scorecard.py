"""The scorecard tool: parsing, the wake-word audit, the latency pairing, the action
measures and the end-to-end report over the anonymised fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from tools import voxa_scorecard

FIXTURES = Path(__file__).parent / "fixtures" / "scorecard"


def event(stamp: str, seconds: float, name: str, **fields: str) -> dict:
    return {"stamp": stamp, "seconds": seconds, "event": name, "fields": dict(fields)}


def test_parse_barge_line_handles_new_and_old_request_formats() -> None:
    new = voxa_scorecard.parse_barge_line("09:00:01.500 request heard turn_ms=438 heard='Voxa, hello'")
    assert new is not None
    assert new["event"] == "request heard"
    assert new["fields"]["heard"] == "Voxa, hello"
    assert new["fields"]["turn_ms"] == "438"
    assert abs(new["seconds"] - (9 * 3600 + 1.5)) < 1e-9

    old = voxa_scorecard.parse_barge_line("09:00:02 request heard='Voxa, hello'")
    assert old is not None
    assert old["event"] == "request heard"
    assert old["fields"]["heard"] == "Voxa, hello"

    escaped = voxa_scorecard.parse_barge_line(r"09:00:03 request heard turn_ms=10 heard='it\'s fine\nreally'")
    assert escaped is not None
    assert escaped["fields"]["heard"] == "it's fine\nreally"

    assert voxa_scorecard.parse_barge_line("not a log line") is None


def test_wake_word_and_misheard_wake_categories() -> None:
    events = [
        event("09:00:01", 1.0, "request heard", heard="Voxa, what time is it"),
        event("09:00:02", 2.0, "request heard", heard="okay Voxa, stop"),
        event("09:00:03", 3.0, "request heard", heard="Vloksa, what are you doing"),
        event("09:00:04", 4.0, "request heard", heard="Loxa, spin the cube"),
    ]
    audit = voxa_scorecard.classify_requests(events, "voxa", 10.0)
    assert audit["counts"][voxa_scorecard.WAKE_CATEGORY] == 2
    assert audit["counts"][voxa_scorecard.MISHEARD_CATEGORY] == 2
    assert [m["stamp"] for m in audit["misheard"]] == ["09:00:03", "09:00:04"]


def test_dictation_control_and_mode_categories() -> None:
    events = [
        event("09:00:01", 1.0, "request heard", heard="Voxa, start dictation."),
        event("09:00:02", 2.0, "request heard", heard="buy milk and eggs"),
        event("09:00:03", 3.0, "request heard", heard="Start the dictation."),
        event("09:00:04", 4.0, "request heard", heard="stop dictating"),
        event("09:00:05", 5.0, "request heard", heard="Voxa, what is 5x4"),
    ]
    audit = voxa_scorecard.classify_requests(events, "voxa", 10.0)
    assert audit["counts"][voxa_scorecard.DICTATION_CONTROL_CATEGORY] == 3
    assert audit["counts"][voxa_scorecard.DICTATION_CATEGORY] == 1
    assert audit["counts"][voxa_scorecard.WAKE_CATEGORY] == 1
    assert audit["violations"] == []


def test_followup_window_allows_short_and_flags_long_or_missing() -> None:
    events = [
        event("09:00:00", 0.0, "request heard", heard="Voxa, hello"),
        event("09:00:01", 1.0, "reply-end"),
        event("09:00:03", 3.0, "request heard", heard="what is the weather"),
        event("09:00:05", 5.0, "request heard", heard="thanks"),
        event("09:00:07", 7.0, "reply-end"),
        event("09:00:09", 9.0, "request heard", heard="She said the harbour was full of fish and she laughed"),
    ]
    audit = voxa_scorecard.classify_requests(events, "voxa", 10.0)
    assert audit["counts"][voxa_scorecard.WAKE_CATEGORY] == 1
    assert audit["counts"][voxa_scorecard.FOLLOWUP_CATEGORY] == 1
    assert audit["counts"][voxa_scorecard.VIOLATION_NOWINDOW_CATEGORY] == 1
    assert audit["counts"][voxa_scorecard.VIOLATION_LONG_CATEGORY] == 1
    assert [v["category"] for v in audit["violations"]] == [
        voxa_scorecard.VIOLATION_NOWINDOW_CATEGORY,
        voxa_scorecard.VIOLATION_LONG_CATEGORY,
    ]


def test_latency_pairs_requests_with_whole_reply_speak_starts() -> None:
    events = [
        event("09:00:00", 0.0, "request heard", heard="Voxa, hello"),
        event("09:00:00.5", 0.5, "speak-start", path="barge-in", turn_ms="9999"),
        event("09:00:01", 1.0, "speak-start", path="whole-reply", turn_ms="250"),
        event("09:00:02", 2.0, "request heard", heard="Voxa, bye"),
    ]
    audit = voxa_scorecard.classify_requests(events, "voxa", 10.0)
    assert [sample["turn_ms"] for sample in audit["latency"]] == [250]
    assert audit["latency"][0]["request"] == "Voxa, hello"
    assert voxa_scorecard.percentile([100.0, 200.0, 300.0], 50) == 200.0
    assert voxa_scorecard.percentile([100.0, 200.0, 300.0], 90) == 280.0
    assert voxa_scorecard.percentile([], 50) is None


def test_window_crosses_midnight(tmp_path: Path) -> None:
    log = tmp_path / "barge.log"
    log.write_text(
        "23:59:58.000 reply-end\n"
        "00:00:03.000 request heard heard='what is the weather'\n",
        encoding="utf-8",
    )
    audit = voxa_scorecard.classify_requests(voxa_scorecard.parse_barge(log), "voxa", 10.0)
    assert audit["counts"].get(voxa_scorecard.FOLLOWUP_CATEGORY) == 1
    assert audit["violations"] == []


def test_action_measures_failures_refusals_duplicates_act_ms(tmp_path: Path) -> None:
    path = tmp_path / "actions.jsonl"
    records = [
        {"time": "2026-12-01T10:00:00", "heard": "open firebox", "route": "tool", "tool": "open_app",
         "ok": False, "speech": "Opening firebox."},
        {"time": "2026-12-01T10:01:00", "heard": "what is 5x4", "route": "model", "tool": "calculate",
         "ok": True, "speech": "I can't do that.", "timings": {"act_ms": 120}},
        {"time": "2026-12-01T10:02:00", "heard": "what is 5x4", "route": "search", "tool": "search",
         "ok": True, "speech": "20.", "timings": {"act_ms": 40}},
    ]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    parsed = voxa_scorecard.parse_actions(path)
    assert len(parsed) == 3
    failures = voxa_scorecard.failures(parsed)
    assert [(failure["tool"], failure["heard"]) for failure in failures] == [("open_app", "open firebox")]
    refusals = voxa_scorecard.refusal_like(parsed)
    assert [refusal["heard"] for refusal in refusals] == ["what is 5x4"]
    duplicates = voxa_scorecard.duplicates(parsed)
    assert duplicates[0]["heard"] == "what is 5x4"
    assert duplicates[0]["count"] == 2
    assert duplicates[0]["routes"] == ["model", "search"]
    act = voxa_scorecard.act_ms_stats(parsed)
    assert act["by_tool"]["calculate"]["mean_ms"] == 120
    assert act["by_tool"]["search"]["max_ms"] == 40
    assert act["overall"]["count"] == 2


def test_voxatest_categories_from_results_and_summary(tmp_path: Path) -> None:
    results = tmp_path / "run.json"
    results.write_text(json.dumps({"results": [
        {"category": "tools", "passed": True},
        {"category": "tools", "passed": False},
        {"category": "questions", "passed": False},
    ]}), encoding="utf-8")
    summary = tmp_path / "old.json"
    summary.write_text(json.dumps({"summary": {"by_category": {"plan": {"total": 4, "passed": 3}}}}), encoding="utf-8")
    out = voxa_scorecard.voxatest_categories([results, summary])
    assert out["by_category"]["tools"] == {"total": 2, "passed": 1, "rate": 0.5}
    assert out["by_category"]["questions"] == {"total": 1, "passed": 0, "rate": 0.0}
    assert out["by_category"]["plan"] == {"total": 4, "passed": 3, "rate": 0.75}
    assert len(out["reports"]) == 2


def test_end_to_end_fixture_report() -> None:
    report = voxa_scorecard.build_report(
        FIXTURES / "actions_sample.jsonl",
        FIXTURES / "barge_sample.log",
        [FIXTURES / "voxatest_sample.json"],
    )
    assert report["barge"]["wake_audit"] == {
        "wake-word": 3,
        "misheard-wake": 2,
        "dictation": 2,
        "dictation-control": 2,
        "follow-up-allowed": 1,
        "violation-long-or-narration": 2,
        "violation-no-wake-no-window": 1,
    }
    assert report["verdict"]["result"] == "FAIL"
    assert report["verdict"]["wake_word_violations"] == 3
    assert all(violation["stamp"] and violation["text"] for violation in report["verdict"]["violations"])
    latency = report["barge"]["latency_ms"]
    assert latency["count"] == 5
    assert latency["requests_without_reply"] == 8
    assert latency["p50"] == 650.0
    assert latency["p90"] == 852.0
    assert latency["p99"] == 895.2
    assert report["voxatest"]["by_category"]["tools"] == {"total": 2, "passed": 2, "rate": 1.0}
    assert report["voxatest"]["by_category"]["questions"] == {"total": 2, "passed": 1, "rate": 0.5}
    markdown = voxa_scorecard.render_markdown(report)
    assert "**FAIL**" in markdown
    assert "## Wake-word audit" in markdown
    assert "09:00:18.300 [long speech/narration inside the window]" in markdown


def test_verdict_pass_and_exit_codes(tmp_path: Path, capsys) -> None:
    actions = tmp_path / "actions.jsonl"
    actions.write_text(json.dumps({
        "time": "2026-12-01T10:00:00", "heard": "hello", "route": "model", "ok": True, "speech": "Hi.",
    }) + "\n", encoding="utf-8")
    barge = tmp_path / "barge.log"
    barge.write_text(
        "09:00:00.000 request heard heard='Voxa, hello'\n"
        "09:00:01.000 speak-start path='whole-reply' turn_ms=400\n"
        "09:00:02.000 reply-end\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "report.json"
    code = voxa_scorecard.main([str(actions), str(barge), "--json", str(out_json)])
    captured = capsys.readouterr()
    assert code == 0
    assert "**PASS**" in captured.out
    assert json.loads(out_json.read_text(encoding="utf-8"))["verdict"]["result"] == "PASS"

    code = voxa_scorecard.main([str(FIXTURES / "actions_sample.jsonl"), str(FIXTURES / "barge_sample.log")])
    capsys.readouterr()
    assert code == 1