"""Fact extraction: rule patterns first, optional small-LLM annotator (Ollama)."""
from __future__ import annotations

import json
import re
import urllib.request

from .schema import Schema

STOP_ENTITIES = {
    "there", "it", "this", "that", "one", "we", "they", "he", "she", "you",
    "i", "everything", "nothing", "somebody", "everybody", "someone",
}

_VALUE = r"([^,.;:!?]+)"
_NP = r"([A-Za-z0-9][^,.;:!?'\"+]*?)"
_NPG = r"([A-Za-z0-9][^,.;:!?'\"+]*)"

# (regex, relation, negate?) - checked in order; earlier wins per sentence.
RULES: list[tuple[re.Pattern, str, bool]] = [
    # --- negations first (delete), most specific to most general ------------
    (re.compile(rf"{_NP}\s+(?:does not|doesn't|did not|didn't) (?:like|likes|love|loves|enjoy|enjoys|be into)\s+(?P<v>{_VALUE})", re.I), "likes", True),
    (re.compile(rf"{_NP}\s+(?:is not|isn't|was not|wasn't) (?:into|fond of)\s+(?P<v>{_VALUE})", re.I), "likes", True),
    (re.compile(rf"{_NP}\s+(?:quit|quits|stopped|stops|gave up|kicked|cut out|no longer (?:like|likes|loves|enjoys))\s+(?P<v>{_VALUE})", re.I), "likes", True),
    (re.compile(rf"{_NP}\s+no longer\s+(?:live[sd]?|reside[sd]?|lives|resides)\s+(?:in|at)\s+(?P<v>{_VALUE})", re.I), "lives_in", True),
    (re.compile(rf"{_NP}\s+(?:does not|doesn't|did not|didn't) (?:use|uses)\s+(?P<v>{_VALUE})", re.I), "uses", True),
    (re.compile(rf"{_NP}\s+no longer\s+works?\s+(?:at|for)\s+(?P<v>{_VALUE})", re.I), "works_at", True),
    (re.compile(rf"{_NP}\s+(?:is not|isn't|was not|wasn't) (?:from|born in)\s+(?P<v>{_VALUE})", re.I), "born_in", True),
    # --- positive patterns ---------------------------------------------------
    (re.compile(rf"(?P<e>{_NP})\s+(?:was|is|were|are|being) born in\s+(?P<v>{_VALUE})", re.I), "born_in", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:is from|comes from|came from)\s+(?P<v>{_VALUE})", re.I), "born_in", False),
    (re.compile(rf"(?P<v>{_NP})\s+is the (?:birthplace|birth city|hometown) of\s+(?P<e>{_NPG})", re.I), "born_in", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:live|lives|lived|reside|resides|resided|settled)\s+(?:in|at)\s+(?P<v>{_VALUE})", re.I), "lives_in", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:moved to|relocated to)\s+(?P<v>{_VALUE})", re.I), "lives_in", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:is|are)\s+(?:based in|based at|headquartered in|headquartered at)\s+(?P<v>{_VALUE})", re.I), "based_on", False),
    (re.compile(rf"(?P<v>{_NP})\s+is the capital (?:of|city of)\s+(?P<e>{_NPG})", re.I), "capital_of", False),
    (re.compile(rf"(?:the|its)\s+capital (?:of|city of)?\s*(?P<e>[^,.;:!?]+?)\s+is\s+(?P<v>{_VALUE})", re.I), "capital_of", False),
    (re.compile(rf"(?P<e>{_NP})\s+prefers?\s+(?P<v>{_VALUE})", re.I), "prefers", False),
    (re.compile(rf"(?P<e>{_NP})['’]s\s+favourite\s+[^,.;:!?]+\s+is\s+(?P<v>{_VALUE})", re.I), "prefers", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:likes|like|loves|adores|enjoys)\s+(?P<v>{_VALUE})", re.I), "likes", False),
    (re.compile(rf"{_NP}\s+(?:is|was)\s+(?:fond of|into)\s+(?P<v>{_VALUE})", re.I), "likes", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:uses|use|used)\s+(?P<v>{_VALUE})", re.I), "uses", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:knows|knew)\s+(?P<v>{_VALUE})", re.I), "knows", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:works?|worked)\s+(?:at|for)\s+(?P<v>{_VALUE})", re.I), "works_at", False),
    (re.compile(rf"(?P<e>{_NP})\s+(?:has|holds)\s+(?P<v>{_VALUE})\s+(?:nationality|citizenship)", re.I), "nationality", False),
    (re.compile(rf"(?P<e>{_NP})['’]?\s*'?s?\s?nationality\s+is\s+(?P<v>{_VALUE})", re.I), "nationality", False),
    # generic explicit "X is not Y" -> delete whatever matches (entity, value)
    (re.compile(rf"(?P<e>{_NP})\s+(?:is|was)\s+not\s+(?P<v>{_VALUE})", re.I), None, True),
]


def _clean_entity(e: str) -> str:
    e = e.strip().strip('\'"')
    e = re.sub(r"^(?:the|his|her|its|their)\s+", "", e, flags=re.I)
    e = e.rstrip(" .,;:")
    return e.strip()


def _clean_value(v: str) -> str:
    v = re.split(r"\s+(?:in|on)\s+\d{4}\b", v)[0]  # born in Warsaw in 1867
    v = v.strip().strip('\'"').rstrip(" .,;:")
    return v.strip()


def _good_entity(e: str) -> bool:
    e = e.strip().lower()
    return (bool(e) and len(e) >= 2 and e.split()[0] not in STOP_ENTITIES
            and len(e) <= 60)


def extract_rules(text: str, schema: Schema) -> list[dict]:
    """Yield {'kind','entity','relation','value','line'} for each fact/negation."""
    out: list[dict] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        for sent in re.split(r"(?<=[.!?])\s+", raw):
            if not sent.strip():
                continue
            sent = sent.split("#", 1)[0]
            cands, seen = [], set()
            for rx, relation, negate in RULES:
                m = rx.search(sent)
                if not m:
                    continue
                try:
                    e = m.group("e")
                except IndexError:
                    e = None
                entity = _clean_entity(e if e is not None else m.group(1))
                value = _clean_value(m.group("v"))
                if not value or not _good_entity(entity):
                    continue
                if relation is not None and relation not in schema.relations:
                    continue
                key = (relation, entity.lower(), value.lower(), negate)
                if key in seen:
                    continue
                seen.add(key)
                cands.append({
                    "kind": "negate" if negate else "fact",
                    "entity": entity,
                    "relation": relation,
                    "value": value,
                    "line": lineno,
                    "conf": 0.9,
                })
            # if a negation and a positive form hit the same (relation,value),
            # the negation was the true reading of that sentence
            negs = {(c["relation"], c["value"].lower())
                    for c in cands if c["kind"] == "negate"}
            out.extend(c for c in cands
                       if not (c["kind"] == "fact"
                               and (c["relation"], c["value"].lower()) in negs))
    return out


# --------------------------------------------------------------------------
# optional annotator: small instruct model via Ollama, JSON-schema (format)
# --------------------------------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "qwen3.5-0.8b-q4km"

_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "relation": {"type": "string"},
                    "value": {"type": "string"},
                    "negated": {"type": "boolean"},
                },
            },
        }
    },
}

_PROMPT = """Extract facts about people/things from the text.
Relation must be one of: {rels}. Use null if not stated.
Return JSON: {{"facts":[{{"entity":"..","relation":"..","value":"..","negated":false}}]}}
negated=true only for explicit negations ("X is not Y", "X quit Y").
No extra facts. Text:
---
{text}
---
JSON:"""


def llm_extract(text: str, schema: Schema, model: str = DEFAULT_MODEL,
                url: str = OLLAMA_URL, timeout: int = 120) -> list[dict]:
    """Annotate `text` with the small model; constrained JSON output."""
    body = {
        "model": model,
        "prompt": _PROMPT.format(rels=", ".join(sorted(schema.relations)),
                                 text=text[:6000]),
        "format": _JSON_SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        reply = json.loads(resp.read().decode())
    try:
        facts = json.loads(reply["response"])["facts"]
    except (KeyError, ValueError, TypeError):
        return []
    out = []
    lower = text.lower()
    for f in facts:
        if not isinstance(f, dict):
            continue
        rel = (f.get("relation") or "").strip().lower()
        ent = (f.get("entity") or "").strip()
        val = (f.get("value") or "").strip()
        if rel not in schema.relations or not ent or not val:
            continue
        # hallucination guard: entity mention must appear in the text
        probe = ent.lower().strip()
        if probe and probe not in lower and probe[:4] not in lower:
            continue
        out.append({"kind": "negate" if f.get("negated") else "fact",
                    "entity": ent, "relation": rel, "value": val, "line": 0,
                    "conf": 0.6})
    return out


def annotate_ollama_alive(url: str = OLLAMA_URL) -> bool:
    try:
        with urllib.request.urlopen(url.replace("/api/generate", "/api/tags"),
                                    timeout=3):
            return True
    except Exception:
        return False


def merge_extractions(rules: list[dict], llm: list[dict] | None) -> list[dict]:
    """Rules win; LLM candidates add only what rules did not find."""
    seen = set()
    merged = []
    for f in rules:
        seen.add((f["relation"], f["entity"].lower(), f["value"].lower()))
        merged.append(f)
    for f in llm or []:
        key = (f["relation"], f["entity"].lower(), f["value"].lower())
        if key in seen:
            continue
        seen.add(key)
        merged.append(f)
    return merged
