"""The AI-written summary of a meeting note (f637; crhy/voxa#65).

The brain writes the summary paragraph when a caller is available; the sentence
rules stay the fallback and stay the source of the decisions and action items.
Offline only: the caller is a fake callable, no model server, no network, no mic.
"""

from __future__ import annotations

from datetime import date

from voxa.agent import meeting_notes as archive
from voxa.agent.meeting_notes import parse, record, search
from voxa.agent.tools import meeting_notes as notes

SAMPLE = (
    "Dana: We agreed to book the dentist on Friday.\n"
    "Me: OK, and we'll use the cheaper crown.\n"
    "Dana: I'll call the office back about the insurance.\n"
)

AI_SUMMARY = "The pair settled the dental plan and the insurance call."


def _plain_block() -> str:
    return record("Dentist call", date(2026, 11, 15), SAMPLE)


def _stub_store(monkeypatch) -> dict:
    store = {"content": ""}
    monkeypatch.setattr(notes, "_read", lambda: store["content"])
    monkeypatch.setattr(notes, "_write", lambda content: store.__setitem__("content", content))
    monkeypatch.setattr(notes, "_locate", lambda name, folder: "/home/rhy/Documents/Dentist call.mp3")
    monkeypatch.setattr(notes, "transcriber", lambda pcm: SAMPLE)
    return store


def test_the_summary_section_is_the_callers_text() -> None:
    block = record("Dentist call", date(2026, 11, 15), SAMPLE, summary=lambda text: AI_SUMMARY)
    assert f"Summary:\n{AI_SUMMARY}\n" in block
    # Everything else is today's block, byte for byte.
    assert block.replace(f"Summary:\n{AI_SUMMARY}\n", "", 1) == _plain_block()


def test_the_sentence_rules_stay_the_source() -> None:
    block = record("Dentist call", date(2026, 11, 15), SAMPLE, summary=lambda text: AI_SUMMARY)
    saved = parse(block)[0]
    assert saved.decisions == ("We agreed to book the dentist on Friday.", "OK, and we'll use the cheaper crown.")
    assert saved.actions == ("I'll call the office back about the insurance.",)
    assert saved.speakers == ("Dana", "Me")
    assert saved.summary == AI_SUMMARY


def test_without_a_caller_the_note_is_today_s_note() -> None:
    plain = _plain_block()
    assert record("Dentist call", date(2026, 11, 15), SAMPLE, summary=None) == plain
    assert "Summary:" not in plain


def test_a_caller_that_raises_falls_back() -> None:
    plain = _plain_block()

    def broken(text: str) -> str:
        raise RuntimeError("the brain is down")

    assert record("Dentist call", date(2026, 11, 15), SAMPLE, summary=broken) == plain


def test_an_empty_answer_falls_back() -> None:
    plain = _plain_block()
    assert record("Dentist call", date(2026, 11, 15), SAMPLE, summary=lambda text: "   \n  ") == plain


def test_an_over_long_answer_falls_back() -> None:
    plain = _plain_block()
    too_long = "x" * (archive._SUMMARY_MAX + 1)
    assert record("Dentist call", date(2026, 11, 15), SAMPLE, summary=lambda text: too_long) == plain


def test_the_note_still_round_trips() -> None:
    content = archive.append_record(
        "", record("Dentist call", date(2026, 11, 15), SAMPLE, summary=lambda text: AI_SUMMARY)
    )
    items = parse(content)
    assert items[0].title == "Dentist call"
    assert items[0].day == date(2026, 11, 15)
    assert items[0].summary == AI_SUMMARY
    assert [item.title for item in search(content, keyword="settled")] == ["Dentist call"]
    # Blocks written before the summary existed parse exactly as before.
    old = archive.append_record("", _plain_block())
    assert parse(old)[0].summary == ""
    assert [item.title for item in search(old, keyword="crown")] == ["Dentist call"]


def test_the_tool_without_a_model_is_what_it_is_today(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)
    monkeypatch.setattr(notes, "ask_model", None)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert result.speech == (
        "I saved Dentist call in your meeting notes: 2 decisions and 1 action item. "
        "The transcript stays on this machine. Dana and Me spoke."
    )
    assert "Summary:" not in store["content"]


def test_the_tool_writes_the_summary_when_the_brain_answers(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)
    asked: list[dict] = []

    def brain(messages: list[dict]) -> str:
        asked.extend(messages)
        return AI_SUMMARY

    monkeypatch.setattr(notes, "ask_model", brain)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert f"Summary:\n{AI_SUMMARY}\n" in store["content"]
    assert SAMPLE.strip() in " ".join(message["content"] for message in asked)
    assert result.speech == (
        "I saved Dentist call in your meeting notes: 2 decisions and 1 action item. "
        "The transcript stays on this machine. Dana and Me spoke."
    )


def test_the_tool_falls_back_when_the_brain_fails(monkeypatch) -> None:
    monkeypatch.setenv("VOXA_SIMULATE_ACTIONS", "1")
    store = _stub_store(monkeypatch)

    def down(messages: list[dict]) -> str:
        raise RuntimeError("the brain is down")

    monkeypatch.setattr(notes, "ask_model", down)

    result = notes._meeting_note_from_recording_handler({"name": "dentist call"})
    assert result.ok
    assert "Summary:" not in store["content"]