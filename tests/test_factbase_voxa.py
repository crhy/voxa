"""Task vd03b: Voxa answers from the Spaced fact base before asking the model.

The fact base is the user's own (~/factbase, FACTBASE_DIR honoured) and the
database the Spaced 0.8b release ships; the lookup order is the user's first, and
the answer reaches the model in brackets behind the user's own question.
"""

from __future__ import annotations

import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from voxa import factsdb
from voxa.factbase.db import FactDB

CHECKOUT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def factbase(tmp_path, monkeypatch):
    """A private ~/factbase and a private model folder: no test ever reads or
    writes the real ones."""
    root = tmp_path / "factbase"
    monkeypatch.setenv("FACTBASE_DIR", str(root))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    for sub in ("inbox", "done"):
        (root / sub).mkdir(parents=True)
    return root


def write_shipped_db(tmp_path, rows) -> Path:
    """A stand-in for the database the release ships, in Voxa's model folder."""
    path = factsdb.shipped_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = FactDB(path)
    for entity, relation, value in rows:
        db.insert(entity, relation, value, source="spaced-12.26.md", line=8)
    db.close()
    return path


def test_a_fact_in_the_users_own_db_answers_before_the_shipped_one(factbase) -> None:
    write_shipped_db(factbase, [("voxa", "uses", "Whisper")])
    inbox = factbase / "inbox" / "voxa-2026-12-02.txt"
    inbox.write_text("Voxa uses Piper.\n", encoding="utf-8")
    factsdb.ingest_file(inbox)

    context = factsdb.context("what does voxa use")
    assert "Piper" in context
    assert "Whisper" not in context
    # the line format upstream's adapter uses, unchanged by the vendoring
    assert any(line == "- voxa uses = Piper (from voxa-2026-12-02.txt:1)"
               for line in context.splitlines())


def test_a_question_nothing_answers_for_sends_the_same_messages(factbase) -> None:
    write_shipped_db(factbase, [("voxa", "uses", "Whisper")])
    messages = [
        {"role": "system", "content": "You are Voxa."},
        {"role": "user", "content": "What is the airspeed of a swallow?"},
    ]
    sent = factsdb.inject(messages, "What is the airspeed of a swallow?")
    assert sent is messages
    assert len(sent) == 2

    # A fact base with something to say joins the user's newest message (#230): never a second
    # system message, which chat templates such as Qwen3.5's reject (Ollama HTTP 500, 2026-12-03),
    # and never her instructions, which the brain would have to read again for every question.
    asked = factsdb.inject(messages, "what does voxa use")
    assert asked is not messages
    assert len(asked) == 2
    assert [m["role"] for m in asked] == ["system", "user"]
    assert asked[0] == messages[0]
    assert asked[-1]["content"].startswith("What is the airspeed of a swallow? (")
    assert "Whisper" in asked[-1]["content"]
    assert "(from your notes)" in asked[-1]["content"] and ".txt:" not in asked[-1]["content"]  # no file name to read aloud
    assert messages[-1]["content"] == "What is the airspeed of a swallow?"  # the history itself is left alone

    bare = [{"role": "user", "content": "what does voxa use"}]
    asked = factsdb.inject(bare, "what does voxa use")
    assert [m["role"] for m in asked] == ["user"]
    assert "Whisper" in asked[0]["content"]
    assert bare == [{"role": "user", "content": "what does voxa use"}]


def test_the_words_the_fact_base_takes_and_the_words_it_leaves_alone() -> None:
    assert factsdb.remembered_fact("remember that Merlin keeps his tools in the shed") == (
        "Merlin keeps his tools in the shed"
    )
    assert factsdb.forgotten_fact("forget Merlin keeps his tools") == "Merlin keeps his tools"
    # "forget that ..."/"forget about ..." stay the memory file's own command
    # (voxa/agent/tools/memory_facts.py), and a question is never a command.
    assert factsdb.forgotten_fact("forget about the spare key") == ""
    assert factsdb.forgotten_fact("forget that the gate is locked") == ""
    assert factsdb.remembered_fact("what do you remember about the shed") == ""
    assert factsdb.forgotten_fact("what is the capital of France") == ""


def test_remember_and_forget_round_trip(factbase) -> None:
    line = "Serena rides her bike to the bakery on Sundays"
    path = factsdb.remember(line)
    assert path.parent.name == "inbox"
    assert path.name.startswith(f"voxa-{time.strftime('%Y-%m-%d')}")
    assert line in path.read_text(encoding="utf-8")

    assert "Serena rides her bike to the bakery on Sundays." in factsdb.context("serena bike sundays")
    assert factsdb.forget("Serena rides her bike") >= 1
    assert factsdb.context("serena bike sundays") == ""


@pytest.mark.parametrize("said", ["Forget it.", "forget it, it doesn't matter", "Please forget him", "forget them!", "forget this"])
def test_forget_it_names_no_fact(said) -> None:
    assert factsdb.forgotten_fact(said) == ""


def test_forgetting_matches_whole_words_and_never_a_small_word(factbase) -> None:
    lines = ["My kitchen is blue", "I visit Rome in May", "I like banana bread", "My sister is called Ana", "The spare key is under the pot"]
    for line in lines:
        factsdb.remember(line)
    for small in ("it", "is", "him", "the", "my", "in"):
        assert factsdb.forget(small) == 0, small
    assert factsdb.forget("Ana") >= 1
    assert "banana" in factsdb.context("do I like banana bread")
    assert factsdb.context("what is my sister called") == ""
    assert factsdb.forget("the spare key") >= 1
    assert factsdb.context("where is the spare key") == ""


def test_a_free_form_line_survives_as_a_note(factbase) -> None:
    path = factbase / "inbox" / "notes-2026-12-02.txt"
    path.write_text(
        "Merlin prefers the blue pot.\n"
        "Merlin keeps his tools in the shed behind the house.\n",
        encoding="utf-8",
    )
    factsdb.ingest_file(path)

    db = FactDB(factsdb.user_db_path())
    try:
        facts = [(str(r["entity"]), str(r["relation"])) for r in db.all_facts()]
        notes = [(str(r["text"]), str(r["source"]), int(r["line"])) for r in db.all_notes()]
    finally:
        db.close()
    assert facts == [("merlin", "prefers")]
    assert notes == [
        ("Merlin keeps his tools in the shed behind the house.", "notes-2026-12-02.txt", 2)
    ]
    found = factsdb.context("where does merlin keep his tools")
    assert "Merlin keeps his tools in the shed behind the house." in found
    assert "notes-2026-12-02.txt:2" in found


def test_what_is_already_filed_away_is_read_once_and_stays_where_it_is(factbase) -> None:
    done = factbase / "done" / "2026-12-01"
    done.mkdir(parents=True)
    (done / "notes.md").write_text(
        "Merlin keeps his tools in the shed behind the house.\n", encoding="utf-8"
    )
    assert factsdb.ingest_done_once() is True
    assert (done / "notes.md").is_file(), "the file is read where it lies, never moved"
    found = factsdb.context("merlin tools shed")
    assert "Merlin keeps his tools in the shed behind the house." in found
    assert factsdb.ingest_done_once() is False, "the pass runs once"


def test_the_lookup_is_computed_once_per_prompt_until_the_base_changes(factbase, monkeypatch) -> None:
    """vrel22 (issue #148): one heard turn pays for the fact-base scan once - the
    injection and the read-aloud share it - and a write to the base drops the memo,
    so a stale answer can never outlive the fact it came from."""
    scanned: list[str] = []
    real_lookup = factsdb.fact_context

    def counting_lookup(question, db_path=None):
        scanned.append(question)
        return real_lookup(question, db_path)

    monkeypatch.setattr(factsdb, "fact_context", counting_lookup)
    write_shipped_db(factbase, [("voxa", "uses", "Whisper")])

    assert factsdb.context("what does voxa use") != ""
    assert len(scanned) == 1, "the first lookup scans"
    assert factsdb.context("what does voxa use") != ""
    assert len(scanned) == 1, "the same question in the same turn is a memo hit, not a second scan"
    factsdb.context("who has no facts at all")
    assert len(scanned) == 2, "a different question is a different memo key"

    inbox = factbase / "inbox" / "voxa-test.txt"
    inbox.write_text("Voxa uses Piper.\n", encoding="utf-8")
    factsdb.ingest_file(inbox)
    assert factsdb.context("what does voxa use") != ""
    assert len(scanned) == 3, "a write to the fact base drops the memo, so the next lookup is fresh"


def test_the_lookup_adds_under_five_milliseconds_median(factbase) -> None:
    """200 calls over both databases and a notes store the size of rhY's own."""
    write_shipped_db(factbase, [("voxa", "uses", "Whisper"), ("rhy", "uses", "Spaced Linux")])
    path = factbase / "inbox" / "notes.txt"
    path.write_text(
        "".join(
            f"Line {n} of the log says the workshop lamp needs a new bulb and a switch.\n"
            for n in range(40)
        ),
        encoding="utf-8",
    )
    factsdb.ingest_file(path)

    questions = ["what does voxa use", "workshop lamp switch", "who has no facts at all"]
    timings = []
    for question in questions:
        for _ in range(200):
            started = time.perf_counter()
            factsdb.context(question)
            timings.append(time.perf_counter() - started)
    median = statistics.median(timings) * 1000
    print(f"factbase lookup: {len(timings)} calls, median {median:.3f} ms, "
          f"max {max(timings) * 1000:.3f} ms")
    assert median < 5.0


def test_the_shipped_facts_database_pin_is_real() -> None:
    """One real download of the release asset, re-verified byte-for-byte (task step 2)."""
    result = subprocess.run(
        [sys.executable, "tools/fetch_spaced_facts.py", ".build/facts_dl"],
        cwd=CHECKOUT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK spaced-facts-12.26.db" in result.stdout
    assert factsdb.SPACED_FACTS_DB.bytes == 28672
    assert not (CHECKOUT / ".build" / "facts_dl" / "spaced-facts-12.26.db").exists()


def test_reading_a_writable_release_db_does_not_migrate_it(factbase):
    import sqlite3

    path = write_shipped_db(factbase, [])
    with sqlite3.connect(path) as con:
        con.execute("DROP TABLE notes")
    before = path.read_bytes()
    factsdb.context("Where is the library?")
    assert path.read_bytes() == before


def test_unavailable_models_do_not_abort_the_query(factbase, monkeypatch):
    def unavailable():
        raise OSError("Read-only file system")

    monkeypatch.setattr(factsdb.engine, "models_dir", unavailable)
    messages = [{"role": "user", "content": "hello"}]
    assert factsdb.inject(messages, "hello") is messages
