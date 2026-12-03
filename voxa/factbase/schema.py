"""Load the factbase relation schema (schema.yaml, stdlib-only mini parser)."""
from __future__ import annotations

from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.yaml")


def _clean(line: str) -> str:
    return line.split("#", 1)[0].rstrip()


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    data: dict = {}
    top_key = None
    sub_key = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = _clean(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        s = line.strip()
        if indent == 0 and s.endswith(":") and not s.startswith("- "):
            top_key = s[:-1].strip()
            data[top_key] = {} if _is_map(top_key) else []
            sub_key = None
        elif top_key is not None and _is_map(top_key):
            if s.endswith(":") and not s.startswith("- "):
                sub_key = s[:-1].strip()
                data[top_key][sub_key] = []
            elif s.startswith("- ") and sub_key is not None:
                data[top_key][sub_key].append(s[2:].strip().strip("\"'"))
        elif top_key is not None and s.startswith("- "):
            data[top_key].append(s[2:].strip().strip("\"'"))
    return data


def _is_map(key: str) -> bool:
    return key.endswith("synonyms") or key == "aliases"


class Schema:
    def __init__(self, path: Path = SCHEMA_PATH):
        raw = load_schema(path)
        self.single_valued = set(raw.get("single_valued", []))
        self.multi_valued = set(raw.get("multi_valued", []))
        self.synonyms = raw.get("relation_synonyms", {})
        self.relations = self.single_valued | self.multi_valued
        # reverse: synonym phrase -> canonical relation, longest phrase first
        rev: list[tuple[str, str]] = []
        for canon, phrases in self.synonyms.items():
            rev.append((canon, canon))
            rev.extend((p, canon) for p in phrases)
        self._rev = sorted(rev, key=lambda t: -len(t[0]))

    def is_single(self, relation: str) -> bool:
        return relation in self.single_valued

    def canonical_relation(self, phrase: str) -> str | None:
        """Map a question phrase ('born in', 'capital city') to its relation."""
        p = phrase.strip().lower()
        for probe, canon in self._rev:
            if p == probe.lower():
                return canon
        return None

    def relation_like(self, phrase: str) -> str | None:
        """Best canonical relation for a phrase, tolerant (substring/difflib)."""
        canon = self.canonical_relation(phrase)
        if canon:
            return canon
        import difflib

        p = phrase.strip().lower()
        best, best_score = None, 0.0
        for probe, canon2 in self._rev:
            score = difflib.SequenceMatcher(None, p, probe.lower()).ratio()
            if p in probe.lower() or p.startswith(probe.lower()):
                score += 0.4
            if score > best_score:
                best, best_score = canon2, score
        return best if best_score >= 0.6 else None
