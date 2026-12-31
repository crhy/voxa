"""A receipt photo or scan into the spending ledger: "log this receipt".

The image is read on the host by tesseract, the text reader that ships with the desktop;
no OCR package is imported, so nothing has to be installed for this to work. The ledger
itself is the one `voxa/agent/expenses.py` keeps, so a receipt and a spoken expense land
side by side and a wrong one is removed the same way ("undo the last expense").

Receipts that arrive **from email** are filed the same way: the ``receipts_from_email``
tool scans the inbox read-only and adds each receipt amount to this ledger (#56 / #62).
"""

from __future__ import annotations

import logging
import os
import subprocess
from datetime import date

from voxa import simulation
from voxa.agent import mailread
from voxa.agent.expenses import add, category_for
from voxa.agent.filematch import best_match
from voxa.agent.host import run as run_on_host
from voxa.agent.policy import RiskLevel
from voxa.agent.receipts import parse_receipt, receipt_date, receipt_what, spoken_receipt
from voxa.agent.receiptsmail import RECEIPT_TAG, file_receipts, spoken_filed, spoken_none
from voxa.agent.registry import Tool, work_tool
from voxa.agent.result import ToolResult
from voxa.agent.tools import filemanage
from voxa.agent.tools.expenses import (
    FOLDER_LOOKUP_SECONDS,
    REACH_ERROR,
    READ_WORK_SECONDS,
    READ_WRITE_WORK_SECONDS,
    WRITE_WORK_SECONDS,
    _read,
    _write,
)

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
SEARCH_FOLDERS = ("downloads", "documents", "pictures", "desktop")
OCR_TIMEOUT_SECONDS = 20

# Reading a receipt walks the folders a receipt is kept in (two host commands each, then
# the newest picture), then reads the picture, checks the reader and writes the ledger.
RECEIPT_SEARCH_WORK_SECONDS = len(SEARCH_FOLDERS) * (FOLDER_LOOKUP_SECONDS + OCR_TIMEOUT_SECONDS)
RECEIPT_LOG_WORK_SECONDS = RECEIPT_SEARCH_WORK_SECONDS + 3 * OCR_TIMEOUT_SECONDS + READ_WORK_SECONDS + WRITE_WORK_SECONDS

NO_RECEIPT = "I could not find that receipt. Say its name, or the folder it is in."
NOT_AN_IMAGE = "That is not a picture I can read. A receipt photo or a scan is."
NO_READER = "No text reader is installed here, so I cannot read a receipt off a picture."
UNREADABLE = "I can't read a total on that receipt."
SIMULATED_FILE = "Receipt filing from your inbox is simulated: no expenses were added."


def _mail_settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _mail_configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def _run(command: list[str], stdin: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    if simulation.actions_simulated():
        log.info("simulated action: would run %s", command[:2])
        return subprocess.CompletedProcess(command, 0, "", "")
    return run_on_host(command, stdin=stdin, timeout=OCR_TIMEOUT_SECONDS, check=check)


def _ocr_available() -> bool:
    """Whether the host has a text reader at all; the probe the screenshot tool uses."""
    try:
        probe = _run(["sh", "-c", 'command -v "$1"', "sh", "tesseract"], check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _ocr(path: str) -> str:
    """The words read out of the image, empty when the reader finds none.

    Swapped for a fake in tests; the real binary is only reached where it is installed.
    """
    if simulation.actions_simulated():
        log.info("simulated action: would run tesseract on %s", path)
        return ""
    try:
        done = _run(["tesseract", path, "-"], check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout


def _is_image(path: str) -> bool:
    return path.lower().endswith(IMAGE_SUFFIXES)


def _exists(path: str) -> bool:
    try:
        return _run(["test", "-f", path], check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _newest_image(folder: str) -> str:
    """The newest picture in a folder: what "this receipt" points at with nothing named."""
    if not folder:
        return ""
    try:
        out = _run(["ls", "-1t", "--", folder], check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    for name in out.stdout.splitlines():
        if name.startswith("."):
            continue
        if _is_image(name):
            return os.path.join(folder, name)
    return ""


def _resolve(spoken: str) -> str | None:
    """The receipt file a spoken phrase points at, or None when it points at nothing.

    An absolute or ~ path is used as it stands; a folder word ("my downloads") picks the
    newest picture in that folder; anything else is matched as a file name in the folders
    a receipt is usually kept in.
    """
    name = (spoken or "").strip()
    if not name:
        for spoken_folder in SEARCH_FOLDERS:
            found = _newest_image(filemanage._folder(spoken_folder) or "")
            if found:
                return found
        return None
    if name.startswith(("/", "~")):
        return os.path.expanduser(name)
    folder = filemanage._folder(name)
    if folder is not None:
        return _newest_image(folder) or None
    for spoken_folder in SEARCH_FOLDERS:
        directory = filemanage._folder(spoken_folder)
        if directory is None:
            continue
        try:
            names = filemanage._names(directory)
        except (OSError, subprocess.SubprocessError):
            continue
        match = best_match(name, names)
        if match is not None:
            return os.path.join(directory, match)
    return None


def _receipt_log_handler(args: dict[str, str]) -> ToolResult:
    path = _resolve(args.get("path", ""))
    if path is None:
        return ToolResult.failure(NO_RECEIPT)
    if not _is_image(path):
        return ToolResult.failure(NOT_AN_IMAGE)
    if not _exists(path):
        return ToolResult.failure(NO_RECEIPT)
    if not _ocr_available():
        return ToolResult.failure(NO_READER)
    text = _ocr(path)
    amount, _merchant, _items = parse_receipt(text)
    if amount is None:
        # Nothing is written: a receipt whose total cannot be read must not guess one.
        return ToolResult.failure(UNREADABLE)
    what = receipt_what(text)
    category = category_for(what)
    day = receipt_date(text, date.today())
    try:
        content = _read()
        _write(add(content, day, amount, what))
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    # The file is named out loud: "this receipt" can point at anything, and a wrong entry
    # is then easy to hear and to undo.
    return ToolResult.success(f"{spoken_receipt(amount, day, category)} From {os.path.basename(path)}.", detail=path)


def _receipts_from_email_handler(args: dict[str, str]) -> ToolResult:
    settings = _mail_settings()
    if not _mail_configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if simulation.actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_FILE)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        filed = file_receipts(client, settings.contacts)
    finally:
        mailread.close(client)
    if not filed.filings:
        return ToolResult.success(spoken_none(), detail=f"0 receipts filed, {filed.skipped} skipped")
    try:
        content = _read()
        for filing in filed.filings:
            content = add(content, filing.day, filing.amount, filing.what, tag=RECEIPT_TAG)
        _write(content)
    except (OSError, subprocess.SubprocessError):
        return ToolResult.failure(REACH_ERROR)
    return ToolResult.success(
        spoken_filed(filed.count, filed.total),
        detail=f"filed {filed.count}, {filed.skipped} skipped",
    )


def receipt_tools() -> list[Tool]:
    return [
        work_tool(
            name="receipt_log",
            description=(
                "Read a receipt photo or scan with local text recognition and add the amount "
                "it shows to the spending ledger, in the category it belongs to."
            ),
            parameters={"path": "which receipt, e.g. the scan in my downloads"},
            risk=RiskLevel.REVERSIBLE,
            handler=_receipt_log_handler,
            work_seconds=RECEIPT_LOG_WORK_SECONDS,
        ),
        work_tool(
            name="receipts_from_email",
            description=(
                "Scan the inbox for receipt emails and add each amount to the spending ledger, "
                "tagged so the batch can be undone."
            ),
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=_receipts_from_email_handler,
            work_seconds=READ_WRITE_WORK_SECONDS,
        ),
    ]
