# SPDX-License-Identifier: GPL-3.0-or-later
"""The Spaced fact base Voxa answers from before asking the model (task vd03b).

``fact_context`` (voxa/factbase, vendored from crhy/spaced-0.8b) fuzzy-matches the
entity and relation of a question against a SQLite fact base and returns the
values as a context string; this module holds the two files it reads, in order:

* the user's own ``~/factbase/facts.db`` (``FACTBASE_DIR`` honoured), where
  everything said to Voxa lands first, and
* the database the Spaced release ships, ``spaced-facts-12.26.db``, which sits
  next to the Spaced brain in Voxa's model folder and is checked the same way the
  brain is (pinned size, sha256 from the release's own SHA256SUMS).

The rules are LMLM's (arXiv:2505.15962): the stored value goes in front of the
model, which words the answer from it instead of answering from its weights.
Nothing here reads, judges or screens what rhY wrote: the fact base is his, and
the notes store keeps whatever the rule extractor cannot turn into a row exactly
as he wrote it (rhY 2026-12-02: "the facts go in no matter what").
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Callable
from datetime import date
from pathlib import Path

from . import engine
from .agent.memory_facts import STOPWORDS
from .factbase.db import FactDB
from .factbase.ingest import Ingester, default_dirs
from .factbase.query import forget as db_forget
from .factbase.schema import Schema
from .factbase.voxa_adapter import _NOTES_HEAD, fact_context
from .smallbrain import DownloadCancelled, DownloadError, ModelFile, download

log = logging.getLogger(__name__)

# The facts database of the Spaced 0.8b release (v12.26). Size and digest are the
# release's own SHA256SUMS entry, never invented; the file has no .torrent, so
# there is no swarm path for it and smallbrain.download takes it plain.
SPACED_FACTS_DB = ModelFile(
    "Spaced facts 12.26",
    "crhy/spaced-0.8b",
    "v12.26",
    "spaced-facts-12.26.db",
    28672,
    "975dc09a03a950fb9533adb48174141b8082055368d7e7edb19aa20bc299b706",
    "https://github.com/crhy/spaced-0.8b/releases/download/v12.26/spaced-facts-12.26.db",
)

# Marks that the one-off re-ingest of ~/factbase/done (step 4b) already ran.
DONE_MARKER = ".voxa-facts-done-ingested"

# "remember that the spare key is under the blue pot" / "forget the wifi password".
_REMEMBER = re.compile(r"^(?:please\s+)?remember that\s+(?P<fact>.+)$", re.I | re.S)
# "forget X" with no "that"/"about": those two forms are already the memory file's
# own voice command (voxa/agent/tools/memory_facts.py) and are left to it.
# A pronoun alone names no fact: "forget it" and "forget him" are only something people say.
_FORGET = re.compile(
    r"^(?:please\s+)?forget\s+(?!(?:that|what|about)\s)(?!(?:it|this|that|these|those|him|her|them|me|us|you)\s*(?:[.,!?;]|$))(?P<fact>.+)$",
    re.I | re.S,
)


def shipped_db_path(directory: Path | None = None) -> Path:
    """The shipped database, next to the Spaced brain it belongs to."""
    return (directory or engine.models_dir()) / SPACED_FACTS_DB.filename


def is_installed(directory: Path | None = None) -> bool:
    path = shipped_db_path(directory)
    return path.is_file() and path.stat().st_size == SPACED_FACTS_DB.bytes


def user_db_path() -> Path:
    """The user's own database: ~/factbase/facts.db, FACTBASE_DIR honoured."""
    return Path(default_dirs()["db"])


def db_paths(directory: Path | None = None) -> list[Path]:
    """The databases in lookup order: the user's own first, then the shipped one."""
    return [user_db_path(), shipped_db_path(directory)]


# vrel22 (issue #148): one heard turn used to pay for the full lookup twice -
# once when the system message was injected and once when his notes were read
# aloud - and both scans ran on the UI thread. The query worker now looks the
# question up once, off the UI thread, and this one-entry memo makes the second
# lookup of the same question (and the same databases) free. It is dropped
# whenever the fact base is written, so it can never hand out a stale answer.
_context_cache_lock = threading.Lock()
_context_cache_key: tuple[str, str, str] | None = None
_context_cache_value = ""


def _context_cache_key_for(question: str, directory: Path | None) -> tuple[str, str, str]:
    return (question, str(user_db_path()), str(shipped_db_path(directory)))


def _forget_context_cache() -> None:
    global _context_cache_key, _context_cache_value
    with _context_cache_lock:
        _context_cache_key = None
        _context_cache_value = ""


def context(question: str, directory: Path | None = None) -> str:
    """The fact-base context for a question ("" when nothing fits).

    The user's own facts answer before the shipped ones, so a value he wrote
    beats the release's; the notes store adds the best-matching lines he wrote
    that no rule could turn into a row. A database that can't be read is simply
    no answer: the question goes to the model as it always did.

    The answer for a question is memoised until the fact base changes, so the
    injection and the read-aloud in one turn share a single scan (vrel22)."""
    global _context_cache_key, _context_cache_value
    try:
        key = _context_cache_key_for(question, directory)
    except OSError as exc:
        log.warning("factbase: models directory unavailable: %s", exc)
        return ""
    with _context_cache_lock:
        if _context_cache_key == key:
            return _context_cache_value
    try:
        found = fact_context(question, db_paths(directory))
    except (sqlite3.Error, OSError) as exc:
        log.warning("factbase: the lookup failed: %s", exc)
        found = ""
    with _context_cache_lock:
        _context_cache_key = key
        _context_cache_value = found
    return found


def inject(
    messages: list[dict[str, str]] | None,
    question: str,
    directory: Path | None = None,
) -> list[dict[str, str]] | None:
    """The messages to send for `question`, with the fact-base context added to the
    leading system message (vd03b, docs/factbase-voxa.md step 3).

    Chat templates such as Qwen3.5's raise "System message must be at the
    beginning" for a second system message mid-conversation (Ollama HTTP 500/400,
    rhY 2026-12-03), so the context joins the first system message, or becomes
    one at the very start when there is none.

    Nothing is added, and the very same list comes back, when the fact base has
    nothing for the question: the free-reply path must be untouched in that case."""
    known = context(question, directory)
    if not known or not messages:
        return messages
    out = list(messages)
    if out[0].get("role") == "system":
        out[0] = {**out[0], "content": f"{out[0]['content']}\n\n{known}"}
    else:
        out.insert(0, {"role": "system", "content": known})
    return out


# -- reading his notes aloud (vx21) -------------------------------------------
# The best two matching notes, spoken as the user's own notes before she answers;
# the ranking and the line format belong to fact_context, this only reads them.
_SPEECH_NOTES_LIMIT = 2
_SOURCE_TAG = re.compile(r" \(from [^()]*:\d+\)$")


def matching_notes(question: str, directory: Path | None = None) -> list[str]:
    """The notes of ``context`` that answered the question, as he wrote them:
    best matches first, at most two, with the source tag the notes store appends
    removed and no trailing punctuation."""
    found = context(question, directory)
    _, sep, tail = found.partition(_NOTES_HEAD)
    if not sep:
        return []
    notes: list[str] = []
    for line in tail.strip().splitlines():
        line = line.strip()
        if not line.startswith("- "):
            break
        text = _SOURCE_TAG.sub("", line[2:]).strip().rstrip(".!?,;:")
        if text:
            notes.append(text)
        if len(notes) >= _SPEECH_NOTES_LIMIT:
            break
    return notes


def notes_prefix(question: str, directory: Path | None = None) -> str:
    """The matching notes quoted as the user's own notes ("" when none fit):
    "Your notes say: ...". His words, said as his, never restated by Voxa as her
    claim or as established fact; the model's answer continues behind them.
    At most the best two; source tags are not spoken."""
    notes = matching_notes(question, directory)
    if not notes:
        return ""
    said = f"Your notes say: {notes[0]}."
    if len(notes) > 1:
        said += f" Your notes also say: {notes[1]}."
    return said


def ensure_shipped_db(
    on_progress: Callable[[int, int], None] = lambda done, total: None,
    cancel: threading.Event | None = None,
    directory: Path | None = None,
) -> Path:
    """Fetch the release's database with the same checks as the brain; it is only
    trusted when it hashes to the published digest."""
    try:
        download(
            SPACED_FACTS_DB,
            on_progress=on_progress,
            cancel=cancel if cancel is not None else threading.Event(),
            directory=directory,
        )
    finally:
        _forget_context_cache()
    return shipped_db_path(directory)


# -- the voice commands -------------------------------------------------------
def remembered_fact(prompt: str) -> str:
    """The fact of a spoken "remember that ..." ("" when the words are not that)."""
    match = _REMEMBER.match(prompt.strip())
    return match.group("fact").strip() if match else ""


def forgotten_fact(prompt: str) -> str:
    """The target of a spoken bare "forget ..." ("" for any other wording)."""
    match = _FORGET.match(prompt.strip())
    return match.group("fact").strip() if match else ""


def remember(fact: str) -> Path:
    """Write one spoken fact to the inbox and ingest it at once, no prompt.

    The file is the user's own record, named voxa-<date>.txt and appended to
    through the day, so a day of facts sits in one file he can read. Ingesting it
    adds the fact rows and, for every line the rules make no row for, a verbatim
    note; both are idempotent, so the CLI's own later pass over the inbox changes
    nothing. A fact that cannot be written is logged and None, so the voice
    command never raises on the UI thread."""
    fact = " ".join((fact or "").split())
    if not fact:
        return None
    if not fact.endswith((".", "!", "?")):
        fact += "."
    try:
        dirs = default_dirs()
        inbox = Path(dirs["inbox"])
        inbox.mkdir(parents=True, exist_ok=True)
        path = inbox / f"voxa-{date.today().isoformat()}.txt"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{fact}\n")
        ingest_file(path)
    except OSError as exc:
        log.warning("factbase: could not remember that fact: %s", exc)
        return None
    return path


def forget(target: str) -> int:
    """`factbase forget`, plus the lines a spoken "forget ..." can name.

    The vendored command matches an entity or a fact id; a whole sentence, or any
    phrase inside one, is matched against the rendered rows and the notes too."""
    target = " ".join((target or "").split())
    if not target:
        return 0
    db_file = user_db_path()
    if not db_file.is_file():
        return 0
    try:
        db = FactDB(db_file)
    except OSError as exc:
        log.warning("factbase: could not open %s: %s", db_file, exc)
        return 0
    try:
        removed = db_forget(db, target)
        removed += _drop_matching_lines(db, target)
        return removed
    except (OSError, sqlite3.Error) as exc:
        log.warning("factbase: could not forget: %s", exc)
        return 0
    finally:
        db.close()
        _forget_context_cache()


def _drop_matching_lines(db: FactDB, target: str) -> int:
    """Delete rows whose text says the target, keeping their history.

    Matching is on the words, never on their meaning: nothing here decides that a
    line is unwanted, it only compares what the user said with what he wrote."""
    probe = target.lower().strip(" .!?,")
    if not any(word.strip(" .!?,") not in STOPWORDS for word in probe.split()):
        return 0
    # Whole words only: "it" is not in "kitchen", and "Ana" is not in "banana".
    said = re.compile(rf"(?<!\w){re.escape(probe)}(?!\w)")
    removed = 0
    for row in db.all_facts():
        line = f"{row['entity']} {row['relation']} {row['value']}".lower()
        if said.search(line) or line in probe:
            db.delete(row["id"], f"forget: {target}")
            removed += 1
    if db.has_notes():
        for note in db.all_notes():
            text = str(note["text"]).lower()
            if said.search(text) or text in probe:
                db.con.execute("DELETE FROM notes WHERE id=?", (note["id"],))
                removed += 1
        db.con.commit()
    return removed


# -- the first run ------------------------------------------------------------
def ingest_file(path: Path) -> None:
    """Ingest one file into the user's database.

    Every line the rules extractor makes a fact row for lands in facts; every line
    it cannot is kept verbatim as a note (voxa/factbase/ingest.py). Re-ingesting the
    same file changes nothing: rows are keyed by entity/relation/value and notes by
    source and line."""
    db = FactDB(user_db_path())
    try:
        Ingester(db, Schema()).ingest_file(Path(path))
    finally:
        db.close()
        _forget_context_cache()


def done_marker_path() -> Path:
    return Path(default_dirs()["root"]) / DONE_MARKER


def ingest_done_once() -> bool:
    """Ingest everything already in ~/factbase/done once, so nothing dropped
    before the notes store existed stays lost.

    Files are read where they are: they are his own records, already filed away,
    and re-reading them must not move anything back into the inbox."""
    marker = done_marker_path()
    if marker.is_file():
        return False
    dirs = default_dirs()
    done = Path(dirs["done"])
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        for path in sorted(done.rglob("*")) if done.is_dir() else []:
            if path.suffix.lower() in {".txt", ".md"} and path.is_file():
                ingest_file(path)
        marker.write_text(date.today().isoformat(), encoding="utf-8")
    except OSError as exc:
        log.warning("factbase: could not re-ingest %s: %s", done, exc)
        return False
    return True


def start_factbase(
    on_ready: Callable[[], None] = lambda: None,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
) -> None:
    """Background start-up pass: fetch the release's database if it is missing and
    re-ingest what is already in the user's done folder once."""
    def worker() -> None:
        try:
            if not is_installed():
                ensure_shipped_db(on_progress)
            ingest_done_once()
        except (DownloadError, DownloadCancelled, OSError) as exc:
            log.warning("factbase: start-up pass failed: %s", exc)
        else:
            on_ready()

    threading.Thread(target=worker, name="factbase-startup", daemon=True).start()
