"""Sorting the unread inbox by voice (#56 remainder): the triage digest.

Level-0 READ_ONLY, like the other mail tools: nothing is sent, deleted, moved or
marked, and the only connection that can be made is the user's own IMAP account
over TLS. Triage is header-only - the digest carries counts, categories and
subject-level top items, never message bodies. With ``VOXA_SIMULATE_ACTIONS`` on,
or with no mail account configured, nothing connects at all. Voxa has no
guardrails: no confirm prompts, no refusals.
"""

from __future__ import annotations

import logging

from voxa.agent import mailread, mailtriage
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger("voxa.agent.tools.mailtriage")

SIMULATED_TRIAGE = "Mail triage is simulated: your unread mail is not being opened."


def _settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def mail_triage(args: dict[str, str]) -> ToolResult:
    settings = _settings()
    if not _configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_TRIAGE)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        inbox = mailread.unread(client)
        if inbox is None:
            return ToolResult.failure(mailread.UNREADABLE)
        if inbox.count == 0:
            return ToolResult.success(mailread.spoken_none(), detail="0 unread")
        digest = mailtriage.triage(inbox, settings.contacts)
        speech = mailtriage.spoken_digest(digest)
        return ToolResult.success(speech, detail=f"{digest.unread} unread in the last {inbox.days:g} days")
    finally:
        mailread.close(client)


def mailtriage_tools() -> list[Tool]:
    return [
        Tool(
            name="mail_triage",
            description=(
                "Sort the unread inbox into who needs a reply, receipts and tickets, "
                "newsletters and other mail, and speak the digest."
            ),
            parameters={},
            risk=RiskLevel.READ_ONLY,
            handler=mail_triage,
        ),
    ]