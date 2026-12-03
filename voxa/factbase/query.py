"""Query side: fuzzy ask, list, forget, export."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .db import FactDB, norm_entity
from .schema import Schema

# words that carry no meaning when matching an entity inside a question
_QUESTION_FILL = re.compile(
    r"\b(what|whats|who|whos|where|when|which|is|are|does|do|did|of|the|a|"
    r"an|to|tell|me|about|my|your|his|her|their|s)\b", re.I)


class Answer:
    def __init__(self, rows, entity_key: str, relation: str | None):
        self.rows = rows
        self.entity_key = entity_key
        self.relation = relation


def keywords(text: str) -> set[str]:
    """The meaningful words of a phrase (vd03b): lowercase, longer than two letters,
    with the same filler words a question is stripped of. Used to score how well a
    note or fact line answers it."""
    return {w for w in re.findall(r"[a-z0-9']+", text.lower())
            if len(w) > 2 and not _QUESTION_FILL.fullmatch(w)}


def _strip_q(q: str, schema: Schema) -> str:
    """Remove relation synonyms and filler words from a question phrase."""
    out = q
    for phrase, _ in sorted(_synonym_pairs(schema), key=lambda t: -len(t[0])):
        out = re.sub(rf"\b{re.escape(phrase)}\b", " ", out)
    out = _QUESTION_FILL.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip(" ?,.!'\"")


def _find_entity(db: FactDB, q: str, schema: Schema) -> str | None:
    import difflib
    key = db.resolve_entity(_strip_q(q, schema))
    if key:
        return key
    hits = [k for k in db.entity_names()
            if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", q)]
    if hits:
        return max(hits, key=len)
    chunks = [_clean_phrase(_strip_q(c, schema))
              for c in re.split(r"\b(?:is|are|was|were|where|what|who|when|"
                                r"how|does|do)\b|[,?.!]+", q)]
    for ck in chunks:
        key = db.resolve_entity(ck)
        if key:
            return key
    names = db.entity_names()
    for ck in chunks:
        close = difflib.get_close_matches(ck, names, n=1, cutoff=0.8)
        if close:
            return close[0]
    return None


def ask(db: FactDB, schema: Schema, question: str) -> Answer | None:
    """Fuzzy-match entity aliases and relation synonyms; return rows."""
    q = question.lower()
    rel = _scan_relation(schema, q)
    key = _find_entity(db, q, schema)
    if key is None:
        return None
    rows = db.find(key, rel) if rel else db.find(key)
    if not rows:
        rows = db.find(key)  # entity known, relation wording unusual
        rel = None
    if not rows:
        return None
    return Answer(rows, key, rel)


def _clean_phrase(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" ?,.!'\"")


def _scan_relation(schema: Schema, q: str) -> str | None:
    for phrase, canon in sorted(_synonym_pairs(schema), key=lambda t: -len(t[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            return canon
    return None


def _synonym_pairs(schema: Schema):
    pairs = []
    for canon, phrases in schema.synonyms.items():
        for p in phrases:
            pairs.append((p, canon))
    return pairs


def list_facts(db: FactDB, entity: str | None = None):
    if entity:
        key = db.resolve_entity(entity) or norm_entity(entity)
        return db.find(key)
    return db.all_facts()


def forget(db: FactDB, target: str, relation: str | None = None) -> int:
    """`forget <fact-id>` or `forget <entity> <relation>`; returns #deleted."""
    if target.isdigit():
        row = db.delete(int(target), "explicit forget")
        return 1 if row else 0
    key = db.resolve_entity(target) or norm_entity(target)
    rows = db.find(key, relation) if relation else db.find(key)
    n = 0
    for row in rows:
        if db.delete(row["id"], "explicit forget"):
            n += 1
    return n


def export_jsonl(db: FactDB, dest: Path) -> int:
    rows = db.all_facts()
    with open(dest, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r)) + "\n")
    return len(rows)
