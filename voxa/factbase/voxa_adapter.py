"""Voxa brain-path adapter: inject stored facts before the model answers.

Mirrors LMLM's generate_with_lookup: the model never answers a stored fact
from its weights; the DB value is put in front of it as context.
See docs/factbase-voxa.md for where this plugs into the Voxa repo.

vd03b adds two things on the Voxa side, and a re-vendor must keep them:

* ``db_path`` also takes a sequence of DB paths, tried in order, so the user's
  own ``~/factbase/facts.db`` answers before the database a release ships;
* the notes store: the top 3 notes by keyword overlap travel with the facts, so
  free-form lines the rules cannot turn into rows still reach the model verbatim.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from .db import FactDB
from .ingest import default_dirs
from .query import ask, keywords
from .schema import Schema

# How many notes fact_context puts in front of the model at most (vd03b).
NOTE_LIMIT = 3

_FACTS_HEAD = "Known facts from the user's factbase (use these, quote the source):"
_NOTES_HEAD = "Notes from the user's factbase, word for word (use these, quote the source):"


def _db_files(db_path: Path | str | None) -> list[Path]:
    """The DB files to read, in lookup order; empty when none of them exists."""
    if db_path is None:
        db_path = default_dirs()["db"]
    items = [db_path] if isinstance(db_path, (str, Path)) else list(db_path)
    return [Path(p) for p in items if p is not None and Path(p).is_file()]


def _open(path: Path) -> FactDB:
    """Read one DB; a file Voxa cannot write (the database a release ships) is never
    written to, not even to add its schema."""
    return FactDB(path, read_only=not os.access(path, os.W_OK))


def _note_score(note: sqlite3.Row, words: set[str]) -> int:
    tokens = set(keywords(str(note["text"])))
    return len(words & tokens)


def _note_lines(db: FactDB, words: set[str]) -> list[tuple[int, int, str]]:
    """(score, id, rendered line) for every note, best first; [] with no notes table."""
    if not words:
        return []
    scored = []
    for note in db.all_notes():
        score = _note_score(note, words)
        if score > 0:
            scored.append((score, note["id"],
                           f"- {note['text']} (from {note['source']}:{note['line']})"))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def fact_context(question: str, db_path: Path | str | None = None) -> str:
    """Facts matching `question` as a context string ('' when nothing fits).

    ``db_path`` is one DB, or a sequence tried in lookup order: the first DB that
    holds a fact for the question is the one the answer comes from, so the user's
    own facts win over the facts a release ships. Notes travel with them."""
    files = _db_files(db_path)
    if not files:
        return ""
    words = keywords(question)
    fact_lines: list[str] | None = None
    scored_notes: list[tuple[int, int, int, str]] = []
    for rank, path in enumerate(files):
        db = _open(path)
        try:
            if fact_lines is None:
                ans = ask(db, Schema(), question)
                if ans and ans.rows:
                    fact_lines = [f"- {r['entity']} {r['relation']} = {r['value']} "
                                  f"(from {r['source']}:{r['line']})" for r in ans.rows]
            for score, note_id, line in _note_lines(db, words):
                scored_notes.append((score, rank, note_id, line))
        finally:
            db.close()

    if fact_lines is None and not scored_notes:
        return ""
    parts = []
    if fact_lines:
        parts.append(_FACTS_HEAD + "\n" + "\n".join(fact_lines))
    if scored_notes:
        # The best-matching notes of every DB together, not NOTE_LIMIT per DB.
        scored_notes.sort(key=lambda item: (-item[0], item[1], item[2]))
        lines = [line for _, _, _, line in scored_notes[:NOTE_LIMIT]]
        parts.append(_NOTES_HEAD + "\n" + "\n".join(lines))
    return "\n".join(parts)
