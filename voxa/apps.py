"""Find and launch the desktop applications listed in the host's app menu."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from .agent.host import run as run_on_host
from .simulation import actions_simulated

log = logging.getLogger(__name__)

IN_FLATPAK = os.path.exists("/.flatpak-info")
_OPEN_VERB = re.compile(
    r"^\s*(?:please\s+|try\s+to\s+|i\s+need\s+to\s+)?"
    r"(?:open|launch|start|run)\s+(?:up\s+)?(?P<name>.+?)\s*[.!?]*\s*$",
    re.I,
)
_SKIP_IDS = {"io.github.crhy.voxa.desktop"}

# One grep for all files and only the lines that are used: a "cat" for each of 100 files took 120 ms, this takes 4 (#226).
_LIST_SCRIPT = r'''exec grep -asZHE '^(\[|(Type|Name|GenericName|NoDisplay|Hidden|Keywords|Exec|StartupWMClass) *=)' \
  "$HOME/.local/share/applications"/*.desktop "$HOME/.local/share/flatpak/exports/share/applications"/*.desktop \
  /var/lib/flatpak/exports/share/applications/*.desktop /usr/local/share/applications/*.desktop /usr/share/applications/*.desktop'''


_SKIP_EXEC = {"flatpak", "env", "sh", "bash", "python", "python3", "gio", "/usr/bin/flatpak"}
_LEADING_WORDS = re.compile(r"^(?:the|my|a)\s+")

_GENERIC_APP_NAMES = {
    "file manager": "file browser",
    "document editor": "LibreOffice Writer",
    "word processor": "LibreOffice Writer",
    "write": "LibreOffice Writer",
    "notepad": "text editor",
    "terminal window": "terminal",
}


@dataclass(frozen=True, slots=True)
class DesktopApp:
    name: str
    path: str
    keywords: str = ""
    aliases: tuple[str, ...] = ()


def parse_open_command(prompt: str) -> str | None:
    """The app name from "open X" / "launch X", or None when it isn't such a command."""
    match = _OPEN_VERB.match(prompt)
    return clean_spoken_app_name(match.group("name")) if match else None


def clean_spoken_app_name(name: str) -> str:
    """Remove conversational wrappers and map generic app names to menu aliases."""
    cleaned = name.strip()
    cleaned = re.sub(r"^(?:the|my|a|an)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^new\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(
        r"^(?:nonexistent\s+)?app(?:lication)?\s+called\s+", "", cleaned, flags=re.I
    )
    cleaned = re.sub(
        r"\s+(?:app|application|instance|for\s+playback|right\s+now|now|quickly|please)\s*$",
        "",
        cleaned,
        flags=re.I,
    ).strip()
    return _GENERIC_APP_NAMES.get(_normalize(cleaned), cleaned)


_NAME_PUNCTUATION = re.compile(r"[.,;:?!]")
# "minds are rare these days" and "with the basics" are pieces of a sentence, not names (#235).
_SENTENCE_PIECE = re.compile(r"^(?:with|up to|of|from|by)\b|\b(?:is|are|was|were)\b", re.I)
_YOU_WORD = re.compile(r"\b(?:you|your|yours)\b", re.I)


def plausible_app_name(name: str) -> bool:
    """True when a spoken name could be an app at all: short, plain, not a question.

    The router cannot read the app menu (it must stay fast and pure), so it only
    checks the shape of the name; the tools still match it against the real menu
    with match_app. A question about the assistant ("would you run faster if you
    were in Rust") never names an app, and words picked up mid-conversation
    ("music, comment. Commitment") are not an app name either.
    """
    if not name or len(name.split()) > 5:
        return False
    if _NAME_PUNCTUATION.search(name) or _SENTENCE_PIECE.search(name):
        return False
    return not _YOU_WORD.search(name)


def parse_desktop_dump(dump: str) -> list[DesktopApp]:
    """The programs in several desktop files, one after the other: "@@@path", then the text of the file."""
    files = [chunk.partition("\n") for chunk in dump.split("@@@")[1:]]
    return desktop_apps({path.strip(): body.splitlines() for path, _, body in files})


def desktop_apps(files: dict[str, list[str]]) -> list[DesktopApp]:
    """The programs that a menu would show; ``files`` holds the lines of each desktop file by its path."""
    apps: dict[str, DesktopApp] = {}
    for path, lines in files.items():
        if os.path.basename(path) in _SKIP_IDS:
            continue
        entry: dict[str, str] = {}
        in_entry = False
        for line in lines:
            if line.startswith("["):
                in_entry = line.strip() == "[Desktop Entry]"
            elif in_entry and "=" in line:
                key, _, value = line.partition("=")
                entry.setdefault(key.strip(), value.strip())
        if entry.get("Type", "Application") != "Application" or not entry.get("Name"):
            continue
        if entry.get("NoDisplay", "").lower() == "true" or entry.get("Hidden", "").lower() == "true":
            continue
        # earlier directories (the user's own) win over system ones with the same file name
        apps.setdefault(
            os.path.basename(path),
            DesktopApp(entry["Name"], path, entry.get("Keywords", ""), build_aliases(entry["Name"], path, entry)),
        )
    return sorted(apps.values(), key=lambda app: app.name.casefold())


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.casefold()).split())


def build_aliases(name: str, path: str, entry: dict[str, str]) -> tuple[str, ...]:
    """Sound- and spelling-friendly names for an app, derived from its desktop entry."""
    norm = _normalize(name)
    raw: list[str] = []
    if entry.get("GenericName"):
        raw.append(entry["GenericName"])
    stem = os.path.basename(path)
    if stem.endswith(".desktop"):
        stem = stem[: -len(".desktop")]
    parts = [p for p in stem.split(".") if p]
    if parts:
        raw.append(parts[-1])
        if len(parts) >= 2:
            raw.append(parts[-2])
    exec_line = entry.get("Exec", "")
    if exec_line:
        token = exec_line.split()[0]
        base = os.path.basename(token)
        if token not in _SKIP_EXEC and base not in _SKIP_EXEC:
            raw.append(re.sub(r"-\d+(?:\.\d+)*$", "", base))
    if entry.get("StartupWMClass"):
        raw.append(entry["StartupWMClass"])
    words = name.split()
    if len(words) >= 3:
        raw.append("".join(w[0] for w in words))
    if len(words) == 2:
        raw.append(words[1])
    seen: set[str] = set()
    out: list[str] = []
    for alias in raw:
        key = _normalize(alias)
        if len(key) >= 2 and key != norm and key not in seen:
            seen.add(key)
            out.append(key)
    return tuple(out)


def phonetic_key(text: str) -> str:
    """A small pure-Python sound key: how the text sounds, not how it is spelled."""
    s = re.sub(r"[^a-z]", "", text.casefold())
    s = s.replace("ph", "f").replace("ck", "k").replace("wr", "r").replace("gh", "")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k")
    s = s.replace("q", "k").replace("x", "ks").replace("z", "s").replace("v", "f").replace("y", "i")
    collapsed: list[str] = []
    for ch in s:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    if not collapsed:
        return ""
    return collapsed[0] + "".join(ch for ch in collapsed[1:] if ch not in "aeiou")


def match_app(query: str, apps: list[DesktopApp]) -> DesktopApp | None:
    wanted = _LEADING_WORDS.sub("", _normalize(query), count=1)
    if not wanted:
        return None
    qkey = phonetic_key(wanted)
    if len(qkey) < 2:
        return None
    for app in apps:
        if _normalize(app.name) == wanted or wanted in app.aliases:
            return app

    def word_match(candidate: str) -> bool:
        norm = _normalize(candidate)
        if wanted in norm or norm in wanted:
            return True
        wwords, nwords = set(wanted.split()), set(norm.split())
        return bool(wwords) and (wwords <= nwords or nwords <= wwords)

    def sound_spelling_ok(candidate: str) -> bool:
        # A sound-alike match still has to be spelled close enough; "google" vs "gigolo"
        # sounds alike but is not a spelling match, so it must not be accepted.
        return word_match(candidate) or SequenceMatcher(None, wanted, _normalize(candidate)).ratio() >= 0.6

    best: tuple[float, DesktopApp] | None = None
    for app in apps:
        name = _normalize(app.name)
        score = SequenceMatcher(None, wanted, name).ratio()
        if word_match(name):
            score = max(score, 0.8)
        if score >= 0.8 and (best is None or score > best[0] or (score == best[0] and len(app.name) < len(best[1].name))):
            best = (score, app)
    if best is not None:
        return best[1]
    exact = [
        app
        for app in apps
        if (qkey == phonetic_key(app.name) or any(qkey == phonetic_key(a) for a in app.aliases))
        and (sound_spelling_ok(app.name) or any(sound_spelling_ok(a) for a in app.aliases))
    ]
    if exact:
        return min(exact, key=lambda app: len(app.name))
    if len(qkey) >= 3:
        best = None
        for app in apps:
            if not (sound_spelling_ok(app.name) or any(sound_spelling_ok(a) for a in app.aliases)):
                continue
            for candidate in (app.name, *app.aliases):
                score = SequenceMatcher(None, qkey, phonetic_key(candidate)).ratio()
                if score >= 0.82 and (best is None or score > best[0] or (score == best[0] and len(app.name) < len(best[1].name))):
                    best = (score, app)
        if best is not None:
            return best[1]
        # Mishearings of very short names ("VLT" for "vlc"): a letter-swap
        # mishearing keeps the shape of the sound key ("flt"/"flk"), so for a
        # short query a candidate that is itself spelled close enough is accepted
        # at a lower sound score. The opening sound stays ("flt"/"flk" both start
        # "f"), which keeps noise like "bmc" out. Longer names are covered by the
        # passes above.
        if len(wanted) <= 4:
            best = None
            for app in apps:
                for candidate in (app.name, *app.aliases):
                    if not sound_spelling_ok(candidate):
                        continue
                    key = phonetic_key(candidate)
                    if len(key) != len(qkey) or key[0] != qkey[0]:
                        continue
                    score = SequenceMatcher(None, qkey, key).ratio()
                    if score >= 0.65 and (best is None or score > best[0] or (score == best[0] and len(app.name) < len(best[1].name))):
                        best = (score, app)
            return best[1] if best else None
        return None
        return None


_NAME_WORD = re.compile(r"[A-Za-z']+")


def correct_names(text: str, names: Sequence[str]) -> str:
    """Rewrite a near-misheard installed app name in a transcript.

    Sliding windows of one to four words are compared with the sound of each app
    name, so "space to monitor" becomes "Spaced Monitor" and "each top" becomes
    "Htop", while ordinary speech ("the base", "play the radio") is left alone.
    """
    words = list(_NAME_WORD.finditer(text))
    if not words or not names:
        return text
    candidates: list[tuple[str, int, str]] = []
    for name in names:
        parts = _NAME_WORD.findall(name)
        joined = phonetic_key(name)
        if name == name.casefold():
            continue  # all-lowercase .desktop aliases ("dictionary", "start") mis-correct ordinary speech
        if len(name) >= 4 and 1 <= len(parts) <= 4 and len(joined) >= 4:
            candidates.append((name, parts, len(parts), joined))
    if not candidates:
        return text
    exact_forms = {name.replace(" ", "").casefold(): name for name, _p, _n, _k in candidates}

    # Whisper sometimes glues a command verb onto an app name ("opendolphin").
    # Split such tokens when a properly named app sits at their end.
    splits: list[tuple[int, int, str]] = []
    for match in _NAME_WORD.finditer(text):
        word = match.group(0)
        low = word.casefold()
        if low in exact_forms:
            continue
        best_split: tuple[int, str] | None = None
        for name, _parts, _nw, _key in candidates:
            if not name[:1].isupper():
                continue
            name0 = name.replace(" ", "").casefold()
            junk_len = len(low) - len(name0)
            if not (1 <= junk_len <= 5) or not low.endswith(name0):
                continue
            if best_split is None or len(name0) > best_split[0]:
                best_split = (len(name0), f"{word[: len(word) - len(name0)]} {name}")
        if best_split is not None:
            splits.append((match.start(), match.end(), best_split[1]))
    for start, end, repaired in reversed(splits):
        text = text[:start] + repaired + text[end:]

    words = list(_NAME_WORD.finditer(text))
    # A word run already spelled like a known app is correct as it is, and no
    # wider window ("open Htop") may cover it and steal its words.
    exact_spans: set[tuple[int, int]] = set()
    protected: set[int] = set()
    for length in (4, 3, 2, 1):
        for start in range(len(words) - length + 1):
            joined = "".join(w.group(0).casefold() for w in words[start:start + length])
            if joined in exact_forms:
                exact_spans.add((start, start + length))
                protected.update(range(start, start + length))
    spans: list[tuple[int, int, str]] = []
    taken: list[int] = []
    for length in (4, 3, 2, 1):
        for start in range(len(words) - length + 1):
            if any(start < end for end in taken):
                continue
            window = set(range(start, start + length))
            if window & protected and (start, start + length) not in exact_spans:
                continue
            heard = [words[start + k] for k in range(length)]
            heard_words = [w.group(0) for w in heard]
            heard_joined = "".join(w.casefold() for w in heard_words)
            heard_key = phonetic_key(heard_joined)
            if len(heard_key) < 4:
                continue
            best: tuple[float, str] | None = None
            for name, parts, name_words, key in candidates:
                if abs(name_words - length) > 1:
                    continue
                if heard_joined == name.replace(" ", "").casefold():
                    best = None
                    break
                name_joined = name.replace(" ", "").casefold()
                if heard_joined != name_joined and (heard_joined in name_joined or name_joined in heard_joined):
                    continue  # "dolphin" is not "dolphinemu"
                if name.lower().startswith("devu") and any(h.lower().startswith("devo") for h in heard_words):
                    continue  # "Devon" is not "Devuan"
                if len(parts) == length:
                    ratios = [SequenceMatcher(None, phonetic_key(h), phonetic_key(p)).ratio()
                              for h, p in zip(heard_words, parts, strict=False)]
                    if min(ratios) < 0.6:
                        continue
                score = SequenceMatcher(None, heard_key, key).ratio()
                if length == 1 and len(name_joined) >= 7 and score < 0.90:
                    continue  # one ordinary word ("start") is not the whole of a long app name
                if score >= 0.85 and (best is None or score > best[0]):
                    best = (score, name)
            if best is not None:
                spans.append((heard[0].start(), heard[-1].end(), best[1]))
                taken.append(start + length - 1)
    for start, end, name in reversed(spans):
        text = text[:start] + name + text[end:]
    return text


def _host(command: list[str]) -> list[str]:
    return ["flatpak-spawn", "--host", "--directory=/", *command] if IN_FLATPAK else command


def list_apps() -> list[DesktopApp]:
    """The programs that are installed right now."""
    found = run_on_host(["sh", "-c", _LIST_SCRIPT], timeout=15)
    if not found.stdout:  # grep's exit code only tells that one of the folders does not exist
        raise OSError(found.stderr.strip() or "no programs found")
    files: dict[str, list[str]] = {}
    for line in found.stdout.splitlines():
        path, _, text = line.partition("\0")
        files.setdefault(path, []).append(text)
    return desktop_apps(files)


def launch(app: DesktopApp, files: Sequence[str] = ()) -> bool:
    if actions_simulated():
        log.info("simulated action: would launch %s", app.name)
        return True
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, path comes from the host's own menu
            _host(["gio", "launch", app.path, *files]),
            stdin=subprocess.DEVNULL,
            # Never a pipe: the launched program inherits these, so reading them
            # would block until that program itself closes.
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("could not launch %s: %s", app.name, exc)
        return False
    if result.returncode != 0:
        log.warning("could not launch %s: gio launch exited with %s", app.name, result.returncode)
        return False
    return True
