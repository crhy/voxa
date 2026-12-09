"""Draft emails with the local model and hand them to the user's mail client.

Voxa never sends mail: it has no account and no credentials, and sending is a
Level-2 external action (see .voxa-spec/issue7-master-roadmap.md section 5). The
model writes the text, and `compose` opens the user's default mail client with
the draft already filled in, unsent, so the user reads it and sends it themselves.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass

from .simulation import actions_simulated

log = logging.getLogger(__name__)

IN_FLATPAK = os.path.exists("/.flatpak-info")

_EMAIL = re.compile(
    r"^\s*(?:please\s+)?(?:draft|write|compose|send|create|make|email|mail)?\s*"
    r"(?:me\s+)?(?:an|the|a)?\s*email"
    r"(?:\s+to\s+(?P<to>[^,.!?]+?))?"
    r"(?:\s+(?:about|regarding|saying|telling\s+(?:them|him|her))\s+(?P<topic>.+?))?"
    r"\s*[.!?]*\s*$",
    re.I,
)

_EXTRA_COMMAND = re.compile(
    r"\b(?:then|after|and|also)\s+(?:open|launch|close|send|create|write|make|draft|compose|email|document|firefox|browser|app|program|file)\b",
    re.I,
)

DRAFT_SYSTEM_PROMPT = """You draft emails for the user, who reviews and sends them personally — you never send email
yourself, only draft it. Given a short request, write one clear, complete, ready-to-send email.
Reply with exactly this format and nothing else, no commentary before or after:
Subject: <subject line>
Body:
<the full email body, in complete sentences, signed off appropriately>"""


@dataclass(frozen=True, slots=True)
class EmailRequest:
    to: str
    topic: str


def parse_email_command(prompt: str) -> EmailRequest | None:
    """The recipient and topic from "draft an email to X about Y", or None."""
    if _EXTRA_COMMAND.search(prompt):
        return None
    match = _EMAIL.match(prompt)
    if match is None:
        return None
    recipient = (match.group("to") or "").strip()
    recipient = re.sub(r"\s+(?:right\s+now|now|quickly)$", "", recipient, flags=re.I).strip()
    return EmailRequest(recipient, (match.group("topic") or "").strip())


def build_prompt(request: EmailRequest) -> str:
    if not request.to and not request.topic:
        return "Draft a short, generic email."
    parts = []
    if request.to:
        parts.append(f"to {request.to}")
    if request.topic:
        parts.append(f"about {request.topic}")
    return f"Draft an email {' '.join(parts)}."


_REPLY = re.compile(
    r"^\s*(?:please\s+)?(?:reply\s+to|respond\s+to|write\s+back\s+to|get\s+back\s+to|answer)\s+"
    r"(?:my\s+)?(?P<who>[^,.!?]+?)"
    r"(?:['’]s\s+(?:e-?mail|message|note|letter))?"
    r"(?:\s+(?:about|regarding|concerning)\s+(?P<topic>.+?))?"
    r"\s*[.!?]*\s*$",
    re.I,
)

_RE_SUBJECT = re.compile(r"^\s*re\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ReplyRequest:
    who: str
    topic: str


def parse_reply_command(prompt: str) -> ReplyRequest | None:
    """The person and topic from "reply to X", "answer X's email" or "get back to X
    about Y", or None. Drafting stays with parse_email_command: only reply phrasings
    match here."""
    if _EXTRA_COMMAND.search(prompt):
        return None
    match = _REPLY.match(prompt)
    if match is None:
        return None
    who = (match.group("who") or "").strip()
    who = re.sub(r"\s+(?:right\s+now|now|quickly)$", "", who, flags=re.I).strip()
    return ReplyRequest(who, (match.group("topic") or "").strip())


def reply_subject(subject: str) -> str:
    """The subject for a reply: the parent's leading Re: taken off and one Re: put
    back, so "Re: Re:" never doubles; "" when the parent has no subject."""
    core = (subject or "").strip()
    while (stripped := _RE_SUBJECT.sub("", core, count=1).strip()) != core:
        core = stripped
    return f"Re: {core}" if core else ""


def parse_draft(text: str) -> tuple[str, str]:
    """Split the model's reply into (subject, body), falling back to the raw text."""
    lines = text.strip().splitlines()
    for index, line in enumerate(lines):
        if line.strip().casefold().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            body = "\n".join(lines[index + 1 :]).strip()
            if body.casefold().startswith("body:"):
                body = body[5:].strip()
            return subject, body
    return "", text.strip()


def _host(command: list[str]) -> list[str]:
    return ["flatpak-spawn", "--host", "--directory=/", *command] if IN_FLATPAK else command


def compose(to: str, subject: str, body: str) -> None:
    """Open the user's default mail client with an unsent draft prefilled."""
    if actions_simulated():
        log.info("simulated action: would compose mail to %s", to or "the mail client")
        return
    command = ["xdg-email"]
    if subject:
        command += ["--subject", subject]
    if body:
        command += ["--body", body]
    if to:
        command.append(to)
    subprocess.Popen(  # noqa: S603 - fixed argv, the recipient comes from the user's own words
        _host(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
