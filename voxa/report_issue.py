"""Build the public report preview and submit that snapshot via the Voxa website."""

from __future__ import annotations

import http.client
import json
import re

from . import simulation

_MAX_BYTES = 59872  # Leave space for the archive status appended by the dialog.
_ISSUE = re.compile(r"https://github\.com/crhy/voxa/issues/[1-9][0-9]*", re.I)


def public_body(code: str, files: dict[str, bytes], transcripts: bool) -> str:
    """Exclude free-form logs and tool arguments, which can repeat private speech."""
    sections = [f"Report code: {code}"]
    for name in ("report.txt", "system.json", "performance.json"):
        sections.extend([f"--- {name} ---", files[name].decode("utf-8", "replace")])
    lines = []
    fields = ["time", "route", "tool", "ok", "ms", "timings"]
    if transcripts:
        fields.extend(["heard", "speech"])
    for line in files.get("logs/actions.jsonl", b"").splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(event, dict):
            lines.append(json.dumps({k: event[k] for k in fields if k in event}, ensure_ascii=False))
    if lines:
        sections.extend(["--- Recent actions (newest first) ---", *reversed(lines)])
    # Indented Markdown keeps log text, including fences, inside a literal block.
    text = "".join("    " + line + "\n" for line in "\n".join(sections).replace("\0", "�").splitlines())
    raw = text.encode()
    if len(raw) > _MAX_BYTES:
        return raw[:_MAX_BYTES - 100].decode("utf-8", "ignore") + "\n    [Public preview trimmed for GitHub]\n"
    return text


def create_issue(code: str, body: str) -> dict:
    if simulation.actions_simulated():
        return {"success": False, "message": "Simulation is on. No issue was posted."}
    payload = json.dumps({"code": code, "body": body}, ensure_ascii=False).encode("utf-8")
    uncertain = f"Check GitHub for {code} before retrying. Voxa could not confirm publication."
    # Use a fixed HTTPS origin. Never forward a report across a redirect.
    connection = http.client.HTTPSConnection("voxaai.me", timeout=30)
    try:
        connection.request("POST", "/api/reports", body=payload, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status == 429:
            return {"success": False, "message": "Too many reports. Wait a minute and try again."}
        if response.status in (404, 405, 503):
            return {"success": False, "message": "Report delivery is unavailable. Save the report locally and try later."}
        if response.status == 201:
            data = json.loads(response.read(2048))
            url = data.get("url") if isinstance(data, dict) else None
            if isinstance(url, str) and _ISSUE.fullmatch(url):
                return {"success": True, "message": f"Published {url}", "url": url}
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        connection.close()
    return {"success": False, "message": uncertain}
