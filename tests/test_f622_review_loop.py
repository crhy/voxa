"""Review-loop improvement data from crhy/voxa#116 §6 (task f622).

The logged disagreements (brainreview.ReviewCaseLog) become VoxaTest cases and
the turn log becomes a periodic report. No model, no audio, no network: only
injected JSONL rows and temp paths. The loop never auto-runs the big brain,
never edits escalation rules, and never touches the shipped case files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.review_loop import DEFAULT_OUT, main
from voxa.agent.reviewloop import cases_from_reviews, read_jsonl, render_report, review_report
from voxa.agent.turnlog import summarize
from voxatest.cases import load_cases
from voxatest.generate_cases import CATEGORIES

ROW = {
    "question": "what year did the berlin wall fall",
    "small": "it fell in 1991",
    "better": "The Berlin Wall fell in 1989, and German reunification followed in 1990.",
    "time": "2026-12-01T10:00:00",
}

TURNS = [
    {"time": "2026-12-01T09:00:00", "kind": "model", "brain": "little", "escalated": False, "review_verdict": "agree", "first_spoken_ms": 400},
    {"time": "2026-12-01T09:10:00", "kind": "model", "brain": "little", "escalated": False, "review_verdict": "disagree", "first_spoken_ms": 600},
    {"time": "2026-12-02T09:00:00", "kind": "model", "brain": "little", "escalated": False, "review_verdict": "agree", "first_spoken_ms": 900},
    {"time": "2026-12-02T09:10:00", "kind": "model", "brain": "big", "escalated": True, "review_verdict": "disagree", "first_spoken_ms": 1500},
    {"time": "2026-12-02T09:20:00", "kind": "command", "brain": "big", "escalated": True, "review_verdict": "", "first_spoken_ms": 2000},
    {"time": "2026-12-03T08:00:00", "kind": "dictation", "brain": "little", "escalated": None, "review_verdict": "", "first_spoken_ms": 0},
]

REVIEW_ROWS = [
    dict(ROW),
    {"question": "why is the sky blue", "small": "because of magic", "better": "Rayleigh scattering makes the sky blue.", "time": "2026-12-02T11:00:00"},
]


def test_every_field_of_a_mapped_case_is_pinned() -> None:
    (case,) = cases_from_reviews([ROW])
    assert case.id == "review-" + hashlib.sha256(b"what year did the berlin wall fall\x00it fell in 1991").hexdigest()[:12]
    assert case.prompt == "what year did the berlin wall fall"
    assert case.category == "software_help_and_knowledge"
    assert case.category in CATEGORIES
    assert case.expected_contains == ["the berlin wall fell in 1989"]
    assert case.expected_keywords == ["berlin", "wall", "fell"]
    assert case.expected_tool == ""
    assert case.expected_args == {}
    assert "disagreement" in case.rubric
    assert case.rubric.endswith(ROW["better"])


def test_whitespace_in_a_row_is_collapsed() -> None:
    row = {"question": "  what  year   did the wall fall ", "small": " in 1991 ", "better": "  It  fell\nin 1989.  "}
    (case,) = cases_from_reviews([row])
    assert case.prompt == "what year did the wall fall"
    assert case.expected_contains == ["it fell in 1989"]
    assert case.expected_keywords == ["fell", "1989"]


def test_the_category_comes_from_the_fixed_kind_mapping() -> None:
    for kind in ("", "model", "chat", "some unknown kind"):
        (case,) = cases_from_reviews([dict(ROW, kind=kind)])
        assert case.category == "software_help_and_knowledge"


def test_the_same_question_and_small_dedupe_and_reruns_are_stable() -> None:
    twin = dict(ROW, better="A different correction.", time="2026-12-02T10:00:00")
    cases = cases_from_reviews([ROW, twin])
    assert len(cases) == 1  # the first occurrence of the id wins
    assert cases_from_reviews([ROW]) == cases_from_reviews([ROW])
    other = dict(ROW, small="a different wrong answer")
    assert cases_from_reviews([other])[0].id != cases_from_reviews([ROW])[0].id


def test_malformed_rows_are_skipped_and_never_raise() -> None:
    rows = [
        "not a dict",
        42,
        [],
        {"question": "", "better": "x"},
        {"question": "   ", "better": "x"},
        {"question": "q"},
        {"better": "x"},
        {"question": 42, "better": "x"},
        {"question": "q", "better": None},
    ]
    assert cases_from_reviews(rows) == []
    (good,) = cases_from_reviews([ROW])
    assert cases_from_reviews([*rows, ROW])[0].id == good.id


def test_read_jsonl_skips_bad_lines_and_missing_files(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\nnot json\n\n{"b": 2}\n[1,2]\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"b": 2}]
    assert read_jsonl(tmp_path / "missing.jsonl") == []


def test_the_report_pins_the_window_numbers_and_reuses_summarize() -> None:
    report = review_report(TURNS, REVIEW_ROWS)
    summary = summarize(TURNS)
    assert report["turns"] == 6
    assert report["logged_disagreements"] == 2
    assert report["escalation"] == summary["escalation"]
    assert report["review"] == summary["review"]
    assert report["escalation"] == {"decisions": 5, "escalated": 2, "confirmed": 2, "missed": 1, "accuracy": pytest.approx(0.667)}
    assert report["review"] == {"reviewed": 4, "disagreed": 2, "hit_rate": pytest.approx(0.5)}
    assert report["latency_trend"] == [
        {"day": "2026-12-01", "median_ms": 500, "turns": 2},
        {"day": "2026-12-02", "median_ms": 1500, "turns": 3},
    ]


def test_the_report_survives_malformed_rows() -> None:
    row = {"time": "not a date", "kind": "model", "brain": "little", "escalated": False, "review_verdict": "agree", "first_spoken_ms": 500}
    report = review_report(["junk", 42, row], ["junk"])
    assert report["turns"] == 1
    assert report["logged_disagreements"] == 0
    assert report["escalation"]["decisions"] == 1
    assert report["escalation"]["accuracy"] == pytest.approx(1.0)
    assert report["latency_trend"] == []  # the time is not a day, so it trends nowhere


def test_empty_inputs_give_a_zero_report() -> None:
    report = review_report([], [])
    assert report == {
        "turns": 0,
        "logged_disagreements": 0,
        "escalation": {"decisions": 0, "escalated": 0, "confirmed": 0, "missed": 0, "accuracy": None},
        "review": {"reviewed": 0, "disagreed": 0, "hit_rate": None},
        "latency_trend": [],
    }
    assert "no data" in render_report(report)


def test_render_report_is_plain_text_with_the_pinned_numbers() -> None:
    text = render_report(review_report(TURNS, REVIEW_ROWS))
    assert "turns logged: 6" in text
    assert "logged disagreements: 2" in text
    assert "escalation accuracy: 0.667" in text
    assert "little-brain error rate: 0.500" in text
    assert "2026-12-01: 500 ms (2 turns)" in text
    assert "2026-12-02: 1500 ms (3 turns)" in text


def test_the_generated_cases_land_in_voxatest_data_only(tmp_path: Path, capsys) -> None:
    assert DEFAULT_OUT == Path(__file__).resolve().parents[1] / "voxatest" / "data" / "review_cases_generated.json"
    reviews = tmp_path / "review_cases.jsonl"
    reviews.write_text(json.dumps(ROW) + "\nnot json\n\n", encoding="utf-8")
    turns = tmp_path / "turns.jsonl"
    turns.write_text(json.dumps(TURNS[0]) + "\n", encoding="utf-8")
    out = tmp_path / "generated.json"
    assert main(["--reviews", str(reviews), "--turns", str(turns), "--out", str(out)]) == 0
    cases = load_cases(out)
    assert len(cases) == 1  # the bad line is skipped, the logged row becomes one case
    assert cases[0].prompt == ROW["question"]
    printed = capsys.readouterr().out
    assert "escalation accuracy" in printed
    assert "logged disagreements: 1" in printed
    written = {part.relative_to(tmp_path) for part in tmp_path.rglob("*") if part.is_file()}
    assert written == {Path("review_cases.jsonl"), Path("turns.jsonl"), Path("generated.json")}


def test_missing_inputs_still_exit_zero_with_an_empty_conversion(tmp_path: Path, capsys) -> None:
    out = tmp_path / "generated.json"
    assert main(["--reviews", str(tmp_path / "missing.jsonl"), "--turns", str(tmp_path / "nope.jsonl"), "--out", str(out)]) == 0
    assert load_cases(out) == []
    printed = capsys.readouterr().out
    assert "turns logged: 0" in printed
    assert "logged disagreements: 0" in printed
    assert "no data" in printed