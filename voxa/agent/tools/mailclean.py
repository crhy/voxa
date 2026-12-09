"""Bulk email clean-up by voice (#56 remainder): newsletter candidates archived
in bulk, unsubscribe links reported ready.

Archiving is one STORE of the ``\\Archive`` keyword flag per message on the
account's existing connection (imaplib exposes ``store`` and no ``move``,
measured 2026-12-09): nothing is deleted, sent, moved or marked seen, and the
flag is reversible. Unsubscribe links are extracted verbatim and counted; no
link is ever followed, so no HTTP traffic is made. With
``VOXA_SIMULATE_ACTIONS`` on, or with no mail account configured, nothing
connects at all. Voxa has no guardrails: no confirm prompts, no refusals.
"""

from __future__ import annotations

import logging

from voxa.agent import mailclean, mailread
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.result import ToolResult
from voxa.simulation import actions_simulated

log = logging.getLogger("voxa.agent.tools.mailclean")

SIMULATED_CLEAN = "Mail clean-up is simulated: no newsletters were archived."


def _settings():
    from voxa.config import ConfigStore

    return ConfigStore().load()


def _configured(settings) -> bool:
    return bool(settings.mail_host and settings.mail_user and settings.mail_password)


def mail_clean(args: dict[str, str]) -> ToolResult:
    settings = _settings()
    if not _configured(settings):
        return ToolResult.failure(mailread.NOT_CONFIGURED)
    if actions_simulated() and mailread.client_factory is None:
        return ToolResult.success(SIMULATED_CLEAN)
    client = mailread.connect(settings)
    if client is None:
        return ToolResult.failure(mailread.UNREADABLE)
    try:
        cleanup = mailclean.clean(client, settings.contacts)
        if not cleanup.archived:
            return ToolResult.success(mailclean.spoken_none(), detail="0 newsletters archived")
        speech = mailclean.spoken_clean(len(cleanup.archived), len(cleanup.links))
        return ToolResult.success(
            speech,
            detail=(
                f"archived {len(cleanup.archived)}, "
                f"{len(cleanup.links)} links ready, {cleanup.failed} failed"
            ),
        )
    finally:
        mailread.close(client)


def mailclean_tools() -> list[Tool]:
    return [
        Tool(
            name="mail_clean",
            description=(
                "Archive newsletter emails in bulk and report the unsubscribe "
                "links that are ready."
            ),
            parameters={},
            risk=RiskLevel.REVERSIBLE,
            handler=mail_clean,
        ),
    ]