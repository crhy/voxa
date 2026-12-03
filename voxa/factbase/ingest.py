"""Ingest inbox files into facts.db with LMLM-style conflict handling.

Facts live in the DB only. A new value for a single-valued relation
replaces the old row (old row -> history with why). Explicit negations
delete the matching row. Every conflict is logged for rhY to see.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from .db import FactDB, norm_entity, norm_value
from .extract import DEFAULT_MODEL, OLLAMA_URL, extract_rules, llm_extract, merge_extractions
from .schema import Schema

TEXT_SUFFIXES = {".txt", ".md"}


class Contradiction:
    def __init__(self, kind: str, entity: str, relation: str, old: str,
                 new: str | None, source: str, line: int):
        self.kind = kind          # replaced | deleted | negation
        self.entity = entity
        self.relation = relation
        self.old = old
        self.new = new
        self.source = source
        self.line = line

    def __str__(self) -> str:
        if self.kind == "deleted":
            return (f"deleted  {self.entity} {self.relation} = {self.old}"
                    f"  [{self.source}:{self.line}]")
        if self.kind == "negation":
            return (f"negation {self.entity} {self.relation or '*'}"
                    f"  ->  deleted value(s) {self.old}  [{self.source}:{self.line}]")
        return (f"replaced {self.entity} {self.relation}: {self.old}"
                f"  ->  {self.new}  [{self.source}:{self.line}]")

    def as_dict(self) -> dict:
        return {"kind": self.kind, "entity": self.entity,
                "relation": self.relation, "old": self.old, "new": self.new,
                "source": self.source, "line": self.line}


class IngestError(Exception):
    pass


class Ingester:
    def __init__(self, db: FactDB, schema: Schema, use_llm: bool = False,
                 llm_model: str = DEFAULT_MODEL,
                 llm_url: str = OLLAMA_URL):
        self.db = db
        self.schema = schema
        self.use_llm = use_llm
        self.llm_model = llm_model
        self.llm_url = llm_url

    # -- one text -----------------------------------------------------------
    def apply_text(self, text: str, source: str) -> list[Contradiction]:
        log: list[Contradiction] = []
        extr = extract_rules(text, self.schema)
        if self.use_llm:
            llm = llm_extract(text, self.schema, self.llm_model, self.llm_url)
            extr = merge_extractions(extr, llm)
        for f in extr:
            if f["kind"] == "negate":
                log.extend(self._negate(f, source))
            else:
                log.extend(self._add(f, source))
        self._note_leftovers(text, source)
        return log

    def _note_leftovers(self, text: str, source: str) -> int:
        """vd03b (Voxa): keep verbatim every sentence the rules make no row for.

        The extractor only knows "entity relation value" sentences, so free-form
        prose from rhY's own fact base is lost by ingest (his SpacedFacts1226.md
        gave the shipped DB 0 rows). A note keeps it word for word, with the file
        and line it came from, and fact_context can still answer from it. Nothing
        is read, judged or skipped by content: the sentence split is all there is.

        A sentence that only produces a negation is a leftover too: "X is not Y"
        deletes a row when there is one and, on its own, writes nothing at all, so
        without this the words in it would be gone."""
        kept = 0
        for lineno, raw in enumerate(text.splitlines(), 1):
            for sent in re.split(r"(?<=[.!?])\s+", raw):
                clean = sent.split("#", 1)[0].strip()
                if not clean:
                    continue
                if any(f["kind"] == "fact" for f in extract_rules(sent, self.schema)):
                    continue
                self.db.insert_note(clean, source, lineno)
                kept += 1
        return kept

    def _add(self, f: dict, source: str) -> list[Contradiction]:
        ent = f["entity"]
        key_guess = self.db.resolve_entity(ent) or norm_entity(ent)
        value = norm_value(f["value"])
        rel = f["relation"]
        line = f.get("line", 0)
        conf = float(f.get("conf", 0.9))
        log: list[Contradiction] = []
        existing = self.db.find(key_guess, rel)
        exact = [r for r in existing if r["value"] == value]
        if exact:
            self.db.update_confidence(exact[0]["id"], conf)
            return log
        if self.schema.is_single(rel):
            # a low-confidence annotator must not overwrite a fact the rules
            # proved from a file rhY dropped
            if existing and max(r["confidence"] for r in existing) > conf + 0.15:
                return log
            for old in existing:
                self.db.retire(old["id"], f"replaced by {source}:{line}")
            row = self.db.insert(key_guess, rel, value, source, line,
                                 confidence=conf)
            for old in existing:
                log.append(Contradiction("replaced", row["entity"], rel,
                                         old["value"], value, source, line))
        else:
            self.db.insert(key_guess, rel, value, source, line, confidence=conf)
        return log

    def _negate(self, f: dict, source: str) -> list[Contradiction]:
        ent = f["entity"]
        key = self.db.resolve_entity(ent) or norm_entity(ent)
        rel = f["relation"]
        value = norm_value(f["value"]) if f.get("value") else None
        alt = re.sub(r"^(?:in|at|on)\s+", "", value or "")
        line = f.get("line", 0)

        def hit(r):
            return not value or r["value"] == value or r["value"] == alt

        log: list[Contradiction] = []
        if rel is None:
            # "X is not Y": delete any row (X, *, Y); if Y names another
            # single-valued relation's value, that row is what goes.
            hits = [r for r in self.db.find(key) if hit(r)]
            for row in hits:
                self.db.delete(row["id"], f"negation by {source}:{line}")
                log.append(Contradiction(
                    "negation", key, row["relation"], row["value"], None,
                    source, line))
            return log
        hits = [r for r in self.db.find(key, rel) if hit(r)]
        for row in hits:
            self.db.delete(row["id"], f"negation by {source}:{line}")
            log.append(Contradiction(
                "deleted", key, rel, row["value"], None, source, line))
        return log

    # -- files ---------------------------------------------------------------
    def ingest_file(self, path: Path) -> list[Contradiction]:
        text = path.read_text(encoding="utf-8", errors="replace")
        return self.apply_text(text, path.name)

    @staticmethod
    def inbox_files(inbox: Path) -> list[Path]:
        if not inbox.is_dir():
            return []
        return sorted(p for p in inbox.iterdir()
                      if p.suffix.lower() in TEXT_SUFFIXES and p.is_file())

    def move_done(self, path: Path, done_root: Path) -> Path:
        dest_dir = done_root / date.today().isoformat()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / path.name
        n = 1
        while dest.exists():
            dest = dest_dir / f"{path.stem}-{n}{path.suffix}"
            n += 1
        path.rename(dest)
        return dest


def default_dirs() -> dict:
    import os
    root = Path(os.environ.get("FACTBASE_DIR", Path.home() / "factbase"))
    return {"root": root, "inbox": root / "inbox",
            "done": root / "done", "db": root / "facts.db"}
