"""Finding receipts, tickets and tracking numbers in the inbox by voice (#56).

Level-0 READ_ONLY, like the mailread tools: nothing is sent, deleted, moved or
marked, and the only connection that can be made is the user's own IMAP account
over TLS. With ``VOXA_SIMULATE_ACTIONS`` on, or with no mail account configured,
nothing connects at all.
"""

from __future__ import annotations

import logging

from voxa.agent import mailfind, mailread
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger("voxa.agent.tools.mailfind")

SIMULATED_FIND = "Mail searching is simulated: no receipt, ticket or tracking number was fetched."

DEFAULT_KIND = "receipt"


def _settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def mail_find(args: dict[str, str]) -> ToolResult:
    settings = _settings()
    if not _configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_FIND)
    kind = (args.get("kind") or "").casefold() or DEFAULT_KIND
    if kind not in mailfind.KINDS:
        kind = DEFAULT_KIND
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        rows, total = mailfind.find(client, kind, args.get("who", ""))
        if not total:
            return ToolResult.success(mailfind.spoken_none(kind), detail=f"0 {kind} matches")
        speech = " ".join(mailfind.spoken_row(kind, row) for row in rows)
        if total > len(rows):
            speech = f"{speech} {mailfind.spoken_too_many(kind, total, len(rows))}"
        return ToolResult.success(speech, detail=f"{total} {kind} matches")
    finally:
        mailread.close(client)


def mailfind_tools() -> list[Tool]:
    return [
        Tool(
            name="mail_find",
            description=(
                "Find receipts, tickets and tracking numbers in the inbox and speak "
                "the amounts, confirmation codes and tracking numbers."
            ),
            parameters={
                "kind": "receipt, ticket or tracking; defaults to receipt",
                "who": "an optional sender's name or a word from the subject",
            },
            risk=RiskLevel.READ_ONLY,
            handler=mail_find,
        ),
    ]