from __future__ import annotations

import logging
import os
import re
import subprocess

from voxa import simulation
from voxa.agent.filematch import (
    STANDARD_NAMES,
    best_match,
    count_noun,
    folder_key,
    resolve_folder,
    size_bytes,
    speakable,
    spoken_list,
)
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult

log = logging.getLogger(__name__)

# The longest a step may take (crhy/voxa#161): one host command, and looking up a folder
# runs two of them.
HOST_COMMAND_TIMEOUT = 20.0
FOLDER_LOOKUP_SECONDS = 2 * HOST_COMMAND_TIMEOUT
LIST_FOLDER_SECONDS = HOST_COMMAND_TIMEOUT

# The longest each tool's steps may take, added up from those.
TWO_FOLDERS_WORK = 2 * FOLDER_LOOKUP_SECONDS + 2 * HOST_COMMAND_TIMEOUT
FOLDER_COMMAND_WORK = FOLDER_LOOKUP_SECONDS + HOST_COMMAND_TIMEOUT
FOLDER_LIST_WORK = FOLDER_LOOKUP_SECONDS + LIST_FOLDER_SECONDS
LOOKUP_MATCH_COMMAND_WORK = FOLDER_LOOKUP_SECONDS + LIST_FOLDER_SECONDS + HOST_COMMAND_TIMEOUT
FIND_WORK = FOLDER_LOOKUP_SECONDS + 2 * HOST_COMMAND_TIMEOUT
EMPTY_TRASH_WORK = HOST_COMMAND_TIMEOUT
UNDO_WORK = HOST_COMMAND_TIMEOUT
OPEN_FILE_WORK = 3 * (FOLDER_LOOKUP_SECONDS + LIST_FOLDER_SECONDS) + HOST_COMMAND_TIMEOUT
OPEN_FOLDER_WORK = FOLDER_LOOKUP_SECONDS + 6 * HOST_COMMAND_TIMEOUT

LAST_UNDO: tuple[str, list[list[str]]] | None = None
# vfix6: files Voxa opened with "gio open", most recent last, so a nameless
# "read the document" can find the document she just opened.
OPENED_FILES: list[str] = []


def remember_opened(path: str) -> None:
    """Remember a file Voxa opened; the last few are kept for "read the document"."""
    path = path.strip()
    if not path or path in OPENED_FILES:
        return
    OPENED_FILES.append(path)
    del OPENED_FILES[:-8]


def _run(command: list[str], stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command)
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, stdin=stdin, timeout=HOST_COMMAND_TIMEOUT, check=check)


def _folder(spoken: str) -> str | None:
    key = folder_key(spoken)
    if key is None:
        return None
    home = _run(["sh", "-c", "echo $HOME"]).stdout.strip()
    if key == "":
        return home
    reported = _run(["xdg-user-dir", key], check=False).stdout.strip()
    return resolve_folder(key, home, reported)


def _names(folder: str) -> list[str]:
    out = _run(["ls", "-1A", folder])
    return [line for line in out.stdout.splitlines() if not line.startswith(".")]


def _error_text(error: Exception) -> str:
    stderr = getattr(error, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    if isinstance(stderr, str) and stderr.strip():
        return stderr.strip().splitlines()[0]
    return str(error).strip().splitlines()[0] if str(error).strip() else "unknown error"


def copy_file(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        source = _folder(args["source"])
        destination = _folder(args["destination"])
        if source is None:
            return ToolResult.failure(f"I do not know the folder {args['source']}.")
        if destination is None:
            return ToolResult.failure(f"I do not know the folder {args['destination']}.")
        match = best_match(args["name"], _names(source))
        if match is None:
            return ToolResult.failure(f"I could not find {args['name']} in {args['source']}.")
        _run(["gio", "copy", os.path.join(source, match), destination + "/"])
        LAST_UNDO = (f"Removed the copy of {match}.", [["gio", "trash", os.path.join(destination, match)]])
        return ToolResult.success(f"Copied {match} to {args['destination']}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def move_file(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        source = _folder(args["source"])
        destination = _folder(args["destination"])
        if source is None:
            return ToolResult.failure(f"I do not know the folder {args['source']}.")
        if destination is None:
            return ToolResult.failure(f"I do not know the folder {args['destination']}.")
        match = best_match(args["name"], _names(source))
        if match is None:
            return ToolResult.failure(f"I could not find {args['name']} in {args['source']}.")
        _run(["gio", "move", os.path.join(source, match), destination + "/"])
        LAST_UNDO = (
            f"Moved {match} back to {args['source']}.",
            [["gio", "move", os.path.join(destination, match), source + "/"]],
        )
        return ToolResult.success(f"Moved {match} to {args['destination']}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def trash_file(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        source = _folder(args["folder"])
        if source is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        match = best_match(args["name"], _names(source))
        if match is None:
            return ToolResult.failure(f"I could not find {args['name']} in {args['folder']}.")
        _run(["gio", "trash", os.path.join(source, match)])
        LAST_UNDO = (f"Put {match} back.", [["gio", "trash", "--restore", "trash:///" + match]])
        return ToolResult.success(f"Moved {match} to the trash.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def empty_trash(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        _run(["gio", "trash", "--empty"])
        LAST_UNDO = None
        return ToolResult.success("The trash is empty.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def find_file(args: dict[str, str]) -> ToolResult:
    try:
        home = _folder("home")
        if home is None:
            return ToolResult.failure("I cannot reach your home folder.")
        words = args["name"].split()
        pattern = "*" + "*".join(words) + "*"
        out = _run(
            [
                "timeout",
                "15",
                "find",
                home,
                "-xdev",
                "(",
                "-name",
                ".*",
                "-o",
                "-name",
                "node_modules",
                "-o",
                "-name",
                "__pycache__",
                ")",
                "-prune",
                "-o",
                "-iname",
                pattern,
                "-print",
            ],
            check=False,
        )
        all_lines = out.stdout.splitlines()
        if not all_lines:
            if out.returncode == 124:
                return ToolResult.failure("I ran out of time looking. Try naming a folder.")
            return ToolResult.failure(f"I could not find a file called {args['name']}.")
        top = set(STANDARD_NAMES.values())

        def rank(path: str) -> tuple[int, int]:
            parent = os.path.dirname(path)
            is_top = os.path.basename(parent) in top or parent.rstrip("/") == home.rstrip("/")
            return (0 if is_top else 1, path.count("/"))

        lines = sorted(all_lines, key=rank)[:20]
        if len(lines) == 1:
            _run(["gio", "open", os.path.dirname(lines[0])], check=False)
        total = len(all_lines)
        if total > 3:
            entries = [f"{os.path.basename(p)} in {os.path.basename(os.path.dirname(p))}" for p in lines[:3]]
            return ToolResult.success(f"I found {total}. The closest are {spoken_list(entries, 3)}.")
        entries = [f"{os.path.basename(p)} in {os.path.basename(os.path.dirname(p))}" for p in lines]
        return ToolResult.success(f"I found {total}: {spoken_list(entries)}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


_GREP_HIT = re.compile(r"(.*?):(\d+):(.*)")
# A matched line is spoken, not read: a long line in a text file is cut rather than recited.
_MAX_SPOKEN_LINE = 120


def _grep_hits(stdout: str) -> list[tuple[str, int, str]]:
    """Parse grep's file:line:text output into (path, line number, the line itself)."""
    hits: list[tuple[str, int, str]] = []
    for line in stdout.splitlines():
        match = _GREP_HIT.match(line)
        if match is None:
            continue
        name, number, text = match.groups()
        text = " ".join(text.split())
        if not text:
            continue
        if len(text) > _MAX_SPOKEN_LINE:
            text = text[:_MAX_SPOKEN_LINE].rstrip() + "\u2026"
        hits.append((name, int(number), text))
    return hits


def search_file_contents(args: dict[str, str]) -> ToolResult:
    try:
        words = " ".join(args.get("text", "").split())
        if not words:
            return ToolResult.failure("Tell me the words to look for.")
        spoken = args.get("folder") or "documents"
        key = folder_key(spoken)
        if key is None:
            spoken, key = "documents", "DOCUMENTS"
        path = _folder(spoken)
        if not path:
            return ToolResult.failure("I cannot reach your home folder.")
        out = _run(
            [
                "timeout",
                "15",
                "grep",
                "-rIn",
                "-i",
                "--exclude-dir=.*",
                "--exclude-dir=node_modules",
                "--exclude-dir=__pycache__",
                "-m",
                "3",
                "--",
                words,
                path,
            ],
            check=False,
        )
        hits = _grep_hits(out.stdout)
        label = STANDARD_NAMES.get(key) or "your home folder"
        if not hits:
            if out.returncode == 124:
                return ToolResult.failure("I ran out of time looking. Try naming a folder.")
            return ToolResult.failure(f"No file in {label} says {words}.")
        top = set(STANDARD_NAMES.values())

        def rank(hit: tuple[str, int, str]) -> tuple[int, int]:
            parent = os.path.dirname(hit[0])
            is_top = os.path.basename(parent) in top or parent.rstrip("/") == path.rstrip("/")
            return (0 if is_top else 1, hit[0].count("/"))

        hits.sort(key=rank)
        detail = "\n".join(f"{name}:{number}" for name, number, _ in hits)
        entries = [f"{os.path.basename(name)}: \u201c{text}\u201d" for name, _, text in hits]
        files = len(dict.fromkeys(name for name, _, _ in hits))
        if files == 1:
            return ToolResult.success(f"One file in {label} says {words}: {entries[0]}.", detail=detail)
        speech = f"I found {count_noun(files, 'file')} in {label} that say {words}: {spoken_list(entries, 3)}."
        return ToolResult.success(speech, detail=detail)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def open_file(args: dict[str, str]) -> ToolResult:
    try:
        name = args["name"]
        folder = args["folder"]
        if folder:
            path = _folder(folder)
            if path is None:
                return ToolResult.failure(f"I do not know the folder {folder}.")
            match = best_match(name, _names(path))
            if match is None:
                return ToolResult.failure(f"I could not find {name} in {folder}.")
            target = os.path.join(path, match)
            _run(["gio", "open", target])
            remember_opened(target)
            return ToolResult.success(f"Opening {match}.")
        for spoken in ("desktop", "documents", "downloads"):
            path = _folder(spoken)
            if path is None:
                continue
            match = best_match(name, _names(path))
            if match is not None:
                target = os.path.join(path, match)
                _run(["gio", "open", target])
                remember_opened(target)
                return ToolResult.success(f"Opening {match}.")
        return ToolResult.failure(
            f"I could not find a file called {name} on the Desktop, in Documents or in Downloads."
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def open_folder(args: dict[str, str]) -> ToolResult:
    try:
        path = _folder(args["folder"])
        if path is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        # "gio open" hands a folder to whichever program claims folders, which can be a code
        # editor; a folder belongs in the file manager.
        opened = False
        for manager in ("caja", "nemo", "nautilus", "thunar", "pcmanfm"):
            if _run(["sh", "-c", f"command -v {manager}"], check=False).returncode == 0:
                _run(["sh", "-c", f'setsid {manager} "$1" >/dev/null 2>&1 &', "sh", path], check=False)
                opened = True
                break
        if not opened:
            _run(["gio", "open", path])
        return ToolResult.success(f"Opening {args['folder']}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def list_folder(args: dict[str, str]) -> ToolResult:
    try:
        path = _folder(args["folder"])
        if path is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        names = _names(path)
        if not names:
            return ToolResult.success(f"{os.path.basename(path)} is empty.")
        spoken = speakable(names, 5)
        if not spoken:
            return ToolResult.success(f"{count_noun(len(names), 'item')} in {args['folder']}.")
        return ToolResult.success(
            f"{count_noun(len(names), 'item')} in {args['folder']}, including {spoken_list(spoken, 5)}."
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def rename_file(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        path = _folder(args["folder"])
        if path is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        match = best_match(args["name"], _names(path))
        if match is None:
            return ToolResult.failure(f"I could not find {args['name']} in {args['folder']}.")
        old_path = os.path.join(path, match)
        new_file_name = args["new_name"].strip()
        if not os.path.splitext(new_file_name)[1]:
            new_file_name += os.path.splitext(match)[1]
        _run(["gio", "rename", old_path, new_file_name])
        LAST_UNDO = (f"Renamed it back to {match}.", [["gio", "rename", os.path.join(path, new_file_name), match]])
        return ToolResult.success(f"Renamed {match} to {new_file_name}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def make_folder(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    try:
        path = _folder(args["folder"])
        if path is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        new_name = args["name"].strip().title()
        target = os.path.join(path, new_name)
        if not simulation.actions_simulated() and _run(["test", "-d", target], check=False).returncode == 0:
            return ToolResult.success(f"You already have a folder called {new_name} in {args['folder']}.")
        _run(["mkdir", "--", target])
        LAST_UNDO = (f"Removed the folder {new_name}.", [["rmdir", "--", target]])
        return ToolResult.success(f"Created the folder {new_name} in {args['folder']}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure("I couldn't make that folder.", detail=_error_text(error))


def find_large_files(args: dict[str, str]) -> ToolResult:
    try:
        home = _folder("home")
        if home is None:
            return ToolResult.failure("I cannot reach your home folder.")
        limit = size_bytes(args["amount"], args["unit"])
        out = _run(
            [
                "timeout",
                "15",
                "find",
                home,
                "-xdev",
                "(",
                "-name",
                ".*",
                "-o",
                "-name",
                "node_modules",
                "-o",
                "-name",
                "__pycache__",
                ")",
                "-prune",
                "-o",
                "-type",
                "f",
                "-size",
                f"+{limit}c",
                "-printf",
                "%s\\t%p\\n",
            ],
            check=False,
        )
        lines = out.stdout.splitlines()[:20]
        if not lines:
            if out.returncode == 124:
                return ToolResult.failure("I ran out of time looking. Try naming a folder.")
            return ToolResult.failure("No files are bigger than that.")
        entries: list[tuple[int, str]] = []
        for line in lines:
            size_text, _, path = line.partition("\t")
            try:
                size = int(size_text)
            except ValueError:
                continue
            entries.append((size, path))
        if not entries:
            return ToolResult.failure("No files are bigger than that.")
        entries.sort(key=lambda pair: pair[0], reverse=True)
        unit = "gigabytes" if args["unit"].lower().startswith("g") else "megabytes"
        detail = "\n".join(os.path.basename(path) for _, path in entries)
        if len(entries) == 1:
            speech = f"I found one file bigger than {args['amount']} {unit}: {os.path.basename(entries[0][1])}."
        else:
            biggest = os.path.basename(entries[0][1])
            speech = f"I found {count_noun(len(entries), 'file')} bigger than {args['amount']} {unit}. The biggest is {biggest}."
        return ToolResult.success(speech, detail=detail)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def undo_file_action(args: dict[str, str]) -> ToolResult:
    global LAST_UNDO
    if LAST_UNDO is None:
        if args.get("otherwise") == "key":
            # A bare "undo that" with no file action behind it means the ordinary undo of the focused program.
            from voxa.agent.tools.typing import _press_key_handler

            return _press_key_handler({"key": "undo"})
        return ToolResult.failure("There is no file action to undo.")
    sentence, commands = LAST_UNDO
    LAST_UNDO = None
    try:
        for command in commands:
            _run(command)
        return ToolResult.success(sentence)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def sort_folder_preview(args: dict[str, str]) -> ToolResult:
    try:
        path = _folder(args["folder"])
        if path is None:
            return ToolResult.failure(f"I do not know the folder {args['folder']}.")
        out = _run(["ls", "-1p", path], check=False)
        entries = [line for line in out.stdout.splitlines() if line and not line.endswith("/")]
        label = os.path.basename(path)
        if not entries:
            return ToolResult.success(f"{label} is empty.")
        kinds = {
            "document": {"pdf", "doc", "docx", "odt", "txt", "md"},
            "picture": {"png", "jpg", "jpeg", "gif", "webp"},
            "video": {"mp4", "mkv", "webm", "mov"},
            "music file": {"mp3", "flac", "ogg", "wav"},
            "archive": {"zip", "tar", "gz", "7z"},
        }
        counts = {kind: 0 for kind in kinds}
        other = 0
        for name in entries:
            dot = name.rfind(".")
            ext = name[dot + 1 :].lower() if dot > 0 else ""
            for kind, exts in kinds.items():
                if ext in exts:
                    counts[kind] += 1
                    break
            else:
                other += 1
        parts = [count_noun(counts[kind], kind) for kind in kinds if counts[kind]]
        if other:
            parts.append(count_noun(other, "other"))
        total = len(entries)
        if not parts:
            return ToolResult.success(f"{label} has {count_noun(total, 'file')}.")
        if len(parts) == 1:
            breakdown = parts[0]
        else:
            breakdown = ", ".join(parts[:-1]) + " and " + parts[-1]
        return ToolResult.success(f"{label} has {count_noun(total, 'file')}: {breakdown}.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return ToolResult.failure(f"That did not work: {_error_text(error)}")


def file_manage_tools() -> list[Tool]:
    return [
        work_tool(
            name="copy_file",
            description="Copy a file from one folder to another.",
            parameters={
                "name": "the file to copy",
                "source": "the folder to copy from",
                "destination": "the folder to copy to",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=copy_file,
            required=("name", "source", "destination"),
            work_seconds=TWO_FOLDERS_WORK,
        ),
        work_tool(
            name="move_file",
            description="Move a file from one folder to another.",
            parameters={
                "name": "the file to move",
                "source": "the folder to move from",
                "destination": "the folder to move to",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=move_file,
            required=("name", "source", "destination"),
            work_seconds=TWO_FOLDERS_WORK,
        ),
        work_tool(
            name="trash_file",
            description="Move a file to the trash.",
            parameters={"name": "the file to trash", "folder": "the folder it is in"},
            risk=RiskLevel.REVERSIBLE,
            handler=trash_file,
            required=("name", "folder"),
            work_seconds=LOOKUP_MATCH_COMMAND_WORK,
        ),
        work_tool(
            name="empty_trash",
            description="Empty the trash for good.",
            parameters={},
            risk=RiskLevel.SENSITIVE,
            handler=empty_trash,
            required=(),
            work_seconds=EMPTY_TRASH_WORK,
        ),
        work_tool(
            name="find_file",
            description="Find a file by name anywhere in the home folder.",
            parameters={"name": "the file name to look for"},
            risk=RiskLevel.REVERSIBLE,
            handler=find_file,
            required=("name",),
            work_seconds=FIND_WORK,
        ),
        work_tool(
            name="search_file_contents",
            description="Find files by the words inside them.",
            parameters={"text": "the words to look for", "folder": "which standard folder to search"},
            risk=RiskLevel.READ_ONLY,
            handler=search_file_contents,
            required=("text",),
            work_seconds=FOLDER_COMMAND_WORK,
        ),
        work_tool(
            name="find_large_files",
            description="Find files bigger than a given size in the home folder.",
            parameters={"amount": "the size amount", "unit": "the size unit, megabytes or gigabytes"},
            risk=RiskLevel.REVERSIBLE,
            handler=find_large_files,
            required=("amount", "unit"),
            work_seconds=FOLDER_COMMAND_WORK,
        ),
        work_tool(
            name="open_file",
            description="Open a file by name.",
            parameters={"name": "the file to open", "folder": "the folder it is in"},
            risk=RiskLevel.REVERSIBLE,
            handler=open_file,
            required=("name", "folder"),
            work_seconds=OPEN_FILE_WORK,
        ),
        work_tool(
            name="open_folder",
            description="Open a folder.",
            parameters={"folder": "the folder to open"},
            risk=RiskLevel.REVERSIBLE,
            handler=open_folder,
            required=("folder",),
            work_seconds=OPEN_FOLDER_WORK,
        ),
        work_tool(
            name="list_folder",
            description="List the items in a folder.",
            parameters={"folder": "the folder to list"},
            risk=RiskLevel.REVERSIBLE,
            handler=list_folder,
            required=("folder",),
            work_seconds=FOLDER_LIST_WORK,
        ),
        work_tool(
            name="sort_folder_preview",
            description="Preview how a folder's files sort by kind, without moving anything.",
            parameters={"folder": "the folder to preview"},
            risk=RiskLevel.READ_ONLY,
            handler=sort_folder_preview,
            required=("folder",),
            work_seconds=FOLDER_COMMAND_WORK,
        ),
        work_tool(
            name="rename_file",
            description="Rename a file in a folder.",
            parameters={
                "name": "the file to rename",
                "new_name": "the new name for the file",
                "folder": "the folder the file is in",
            },
            risk=RiskLevel.REVERSIBLE,
            handler=rename_file,
            required=("name", "new_name", "folder"),
            work_seconds=LOOKUP_MATCH_COMMAND_WORK,
        ),
        work_tool(
            name="make_folder",
            description="Create a new folder inside a folder.",
            parameters={"name": "the name of the new folder", "folder": "the folder to create it in"},
            risk=RiskLevel.REVERSIBLE,
            handler=make_folder,
            required=("name", "folder"),
            work_seconds=LOOKUP_MATCH_COMMAND_WORK,
        ),
        work_tool(
            name="undo_file_action",
            description="Undo the last file action that was done.",
            parameters={"otherwise": "what to do when there is no file action: key = the ordinary undo"},
            risk=RiskLevel.REVERSIBLE,
            handler=undo_file_action,
            required=(),
            work_seconds=UNDO_WORK,
        ),
    ]
