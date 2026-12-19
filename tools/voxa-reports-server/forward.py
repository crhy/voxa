#!/usr/bin/env python3
"""Forward a plain-text summary of ONE collected Voxa problem report - off by default.

Called by poll.sh for each NEW report. Reads tools/voxa-reports-server/config.json:
with both channels null (the shipped state) this does nothing and the collector
server stays quiet. Set "email" to an address (delivered through a local SMTP
agent on localhost:25) or "webhook" to an HTTPS URL (POSTed as {"text": <summary>})
to be notified. The summary is the plain-text report.txt the collector already
wrote next to the zip - never the encrypted blob, never anything the reporter did
not opt into. A forwarding failure prints one line and exits non-zero; poll.sh
treats it as best-effort so collection itself is never broken by a dead notifier.
"""

from __future__ import annotations

import argparse
import json
import smtplib
import sys
import urllib.request
from email.message import EmailMessage
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config.json"


def load_config() -> dict:
    try:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def summary_text(report_dir: Path) -> str:
    plain = report_dir / "report.txt"
    if plain.exists():
        return plain.read_text(encoding="utf-8", errors="replace").strip()
    return f"Voxa problem report {report_dir.name}"


def send_email(to_addr: str, summary: str) -> None:
    message = EmailMessage()
    message["Subject"] = f"Voxa problem report {summary.splitlines()[0][:80]}" if summary else "Voxa problem report"
    message["From"] = "voxa-reports@localhost"
    message["To"] = to_addr
    message.set_content(summary)
    with smtplib.SMTP("localhost", timeout=30) as smtp:
        smtp.send_message(message)


def send_webhook(url: str, summary: str) -> None:
    request = urllib.request.Request(
        url,
        data=json.dumps({"text": summary}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response.read()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report-dir", required=True, help="a collected ~/voxa-reports/<code>/ folder")
    args = parser.parse_args(argv)
    report_dir = Path(args.report_dir)
    config = load_config()
    email_to = config.get("email")
    webhook = config.get("webhook")
    if not email_to and not webhook:
        return 0  # forwarding is off by default: collecting the report is the whole job
    summary = summary_text(report_dir)
    failures = 0
    if email_to:
        try:
            send_email(str(email_to), summary)
        except Exception as exc:  # noqa: BLE001 - a dead notifier must not sink the run
            print(f"e-mail forwarding failed for {report_dir.name}: {exc}", file=sys.stderr)
            failures += 1
    if webhook:
        try:
            send_webhook(str(webhook), summary)
        except Exception as exc:  # noqa: BLE001
            print(f"webhook forwarding failed for {report_dir.name}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())