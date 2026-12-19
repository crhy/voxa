"""Encrypt a report zip and deliver it over Nostr: Blossom blobs + ONE NIP-17 DM.

The delivery half of the "Report a problem" flow (voxa/report.py builds the zip).
No account, no login, no server of ours: the ciphertext goes to public Blossom
blob servers and a single NIP-17/NIP-44 encrypted direct message carrying the
report code, the blob URLs and the blob key goes to the maintainers' npub over
public relays. Every report uses a FRESH throwaway Nostr keypair, so reports
cannot be linked to each other or to the machine.

Nothing here is imported at app start-up: nostr_sdk and pycryptodome are
lazy, and when either is missing (or no maintainer recipient is provisioned
yet) ``send_availability`` says so in plain words and the dialog keeps Send
disabled - the local preview and Save path never needs any of this.

The transports are parameters with live defaults, so the tests drive the real
encryption and message shapes against an in-process fake relay and a local
fake Blossom server without ever touching the network.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "MIN_BLOBS_ACCEPTED",
    "MIN_RELAYS_ACCEPTED",
    "NO_RECIPIENTS_MESSAGE",
    "decrypt_report_zip",
    "encrypt_report_zip",
    "fresh_nostr_keys",
    "load_recipients",
    "load_server_config",
    "publish_report_dm",
    "send_availability",
    "send_report",
    "upload_to_blossom",
]

#: The data files shipped inside the app (voxa/data/), read at send time.
SERVERS_FILE = Path(__file__).parent / "data" / "report_servers.json"
RECIPIENTS_FILE = Path(__file__).parent / "data" / "report_recipients.json"

#: The task's success thresholds: at least this many relays accepted the DM and
#: at least this many Blossom servers took the blob.
MIN_RELAYS_ACCEPTED = 2
MIN_BLOBS_ACCEPTED = 1

#: Shown when no maintainer recipient is provisioned yet (the shipped default):
#: Send stays disabled with this exact explanation until a real npub is added.
NO_RECIPIENTS_MESSAGE = (
    "No Voxa maintainer recipient is provisioned yet, so reports can still be "
    "previewed and saved but not sent. Nothing was lost - the report zip is on "
    "this machine and can be sent once a recipient is configured."
)

#: How long the relay connections get to settle before the DM is sent, so a
#: slow WebSocket handshake does not silently drop the one message.
_RELAY_SETTLE_SECONDS = 0.5


def load_server_config() -> dict[str, list[str]]:
    """The public relays and Blossom servers reports go to (voxa/data/report_servers.json).

    A missing or malformed file reads as empty rather than raising: with no
    servers configured ``send_availability`` reports that plainly.
    """
    try:
        data = json.loads(SERVERS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"relays": [], "blossom": []}
    relays = [str(item) for item in data.get("relays", []) if str(item).startswith(("ws://", "wss://"))]
    blossom = [str(item) for item in data.get("blossom", []) if str(item).startswith(("http://", "https://"))]
    return {"relays": relays, "blossom": blossom}


def load_recipients() -> list[str]:
    """The maintainers' npubs a report DM is encrypted to (voxa/data/report_recipients.json).

    Empty until a real maintainer key is provisioned - the shipped state - and
    tests pass their own throwaway keys, never a shipped test key.
    """
    try:
        data = json.loads(RECIPIENTS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [str(item) for item in data.get("recipients", []) if str(item).startswith("npub1")]


def send_availability(recipients: Sequence[str] | None = None) -> tuple[bool, str]:
    """Whether Send can work right now, and the plain reason when it is not.

    The dialog disables Send on ``False`` and shows ``reason`` verbatim; the
    local preview and Save paths never consult this.
    """
    chosen = list(recipients) if recipients is not None else load_recipients()
    if not chosen:
        return False, NO_RECIPIENTS_MESSAGE
    try:
        import nostr_sdk  # noqa: F401
        from Crypto.Cipher import AES  # noqa: F401
    except ImportError as exc:
        return False, f"The report delivery libraries are not installed ({exc.name}); reports can be previewed and saved but not sent yet."
    config = load_server_config()
    if not config["relays"] or not config["blossom"]:
        return False, "No relays or Blossom servers are configured (voxa/data/report_servers.json); reports can be previewed and saved but not sent yet."
    return True, ""


def fresh_nostr_keys() -> Any:
    """A brand-new throwaway Nostr keypair: anonymous, and unlinkable between reports."""
    import nostr_sdk as ns

    return ns.Keys.generate()


def encrypt_report_zip(zip_bytes: bytes) -> tuple[bytes, bytes]:
    """AES-256-GCM encrypt the report zip under a fresh random 32-byte key.

    Returns ``(ciphertext, blob_key)`` where the ciphertext carries its own
    12-byte nonce as a prefix and the 16-byte GCM tag as a suffix, and
    ``blob_key`` is the hex of the symmetric key the DM will carry. Only the
    maintainers - who get the key inside the NIP-44-encrypted DM - can read it.
    """
    from Crypto.Cipher import AES

    blob_key = os.urandom(32)
    nonce = os.urandom(12)
    cipher = AES.new(blob_key, AES.MODE_GCM, nonce=nonce)
    body, tag = cipher.encrypt_and_digest(zip_bytes)
    return nonce + body + tag, blob_key.hex().encode("ascii")


def decrypt_report_zip(ciphertext: bytes, blob_key: bytes | str) -> bytes:
    """The inverse of ``encrypt_report_zip``; raises ValueError when it does not fit."""
    from Crypto.Cipher import AES

    if len(ciphertext) < 28:
        raise ValueError("ciphertext is too short to carry a nonce and a GCM tag")
    key = bytes.fromhex(blob_key.decode("ascii") if isinstance(blob_key, bytes) else blob_key)
    cipher = AES.new(key, AES.MODE_GCM, nonce=ciphertext[:12])
    return cipher.decrypt_and_verify(ciphertext[12:-16], ciphertext[-16:])


def _blossom_auth_header(sha256hex: str, keys: Any) -> str:
    """The BUD-11 ``Authorization: Nostr <token>`` header for one upload.

    The token is a kind-24242 event (t=upload, an expiration, and the blob's
    sha256 in the ``x`` tag) signed by the throwaway key, base64url-encoded -
    Blossom servers that require auth can verify it without any account.
    """
    import nostr_sdk as ns

    event = (
        ns.EventBuilder(ns.Kind(24242), "Upload Blob")
        .tags(
            [
                ns.Tag.custom("t", ["upload"]),
                ns.Tag.expiration(ns.Timestamp.from_secs(int(time.time()) + 600)),
                ns.Tag.custom("x", [sha256hex]),
            ]
        )
        .finalize(keys)
    )
    raw = json.loads(event.as_json())
    token = base64.urlsafe_b64encode(json.dumps(raw, separators=(",", ":")).encode()).decode("ascii").rstrip("=")
    return f"Nostr {token}"


def upload_to_blossom(server: str, ciphertext: bytes, sha256hex: str, keys: Any) -> dict[str, Any]:
    """PUT the encrypted blob to one Blossom server (BUD-02) and return its descriptor.

    Raises whatever urllib raises when the server refuses: the caller counts
    successes, so one dead server never sinks the report.
    """
    request = urllib.request.Request(
        server.rstrip("/") + "/upload",
        data=ciphertext,
        method="PUT",
        headers={
            "Content-Type": "application/octet-stream",
            "Authorization": _blossom_auth_header(sha256hex, keys),
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


async def _publish_dm_async(relays: Sequence[str], recipients: Sequence[str], content: str, keys: Any) -> int:
    """Send ONE NIP-17 DM to every recipient over the given relays; how many accepted."""
    import nostr_sdk as ns

    client = ns.ClientBuilder().build()
    for url in relays:
        await client.add_relay(ns.RelayUrl.parse(url))
    await client.connect()
    await asyncio.sleep(_RELAY_SETTLE_SECONDS)
    accepted = 0
    try:
        for npub in recipients:
            event = ns.nip17_make_private_msg(keys, ns.PublicKey.parse(npub), content)
            outcome = await client.send_event(event)
            accepted += len(outcome.success)
    finally:
        await client.shutdown()
    return accepted


def publish_report_dm(relays: Sequence[str], recipients: Sequence[str], content: str, keys: Any) -> int:
    """The synchronous face of ``_publish_dm_async``: relays that accepted the DM."""
    return asyncio.run(_publish_dm_async(relays, recipients, content, keys))


def send_report(
    zip_bytes: bytes,
    *,
    code: str,
    description: str,
    recipients: Sequence[str] | None = None,
    relays: Sequence[str] | None = None,
    blossom_servers: Sequence[str] | None = None,
    upload: Callable[[str, bytes, str, Any], dict[str, Any]] | None = None,
    publish: Callable[[Sequence[str], Sequence[str], str, Any], int] | None = None,
) -> dict[str, Any]:
    """Encrypt ``zip_bytes`` and deliver one report; the dialog shows the result.

    The zip is encrypted under a fresh throwaway key, the ciphertext goes to the
    configured Blossom servers, and ONE NIP-17 DM to the maintainers carries the
    report code, a short summary, the blob URLs and sha256s, and the blob key.
    Success means the task's thresholds: at least ``MIN_RELAYS_ACCEPTED`` relays
    and ``MIN_BLOBS_ACCEPTED`` blob servers accepted. The ``upload``/``publish``
    parameters default to the live transports and exist for the tests' fakes.
    """
    chosen = list(recipients) if recipients is not None else load_recipients()
    config = load_server_config()
    relay_list = list(relays) if relays is not None else config["relays"]
    blob_list = list(blossom_servers) if blossom_servers is not None else config["blossom"]
    result: dict[str, Any] = {
        "success": False,
        "code": code,
        "relays_accepted": 0,
        "blobs_accepted": 0,
        "blob_urls": [],
        "message": "",
    }
    if not chosen:
        result["message"] = NO_RECIPIENTS_MESSAGE
        return result
    ciphertext, blob_key = encrypt_report_zip(zip_bytes)
    sha256hex = hashlib.sha256(ciphertext).hexdigest()
    keys = fresh_nostr_keys()
    uploader = upload if upload is not None else upload_to_blossom
    publisher = publish if publish is not None else publish_report_dm
    blobs: list[dict[str, str]] = []
    for server in blob_list:
        try:
            descriptor = uploader(server, ciphertext, sha256hex, keys)
        except Exception:  # noqa: BLE001 - one dead server must not sink the report
            continue
        url = str(descriptor.get("url", ""))
        if not url:
            continue
        blobs.append({"url": url, "sha256": str(descriptor.get("sha256", sha256hex))})
    result["blobs_accepted"] = len(blobs)
    result["blob_urls"] = [blob["url"] for blob in blobs]
    if blobs and relay_list:
        content = json.dumps(
            {"code": code, "summary": description.strip(), "blobs": blobs, "blob_key": blob_key.decode("ascii")},
            separators=(",", ":"),
        )
        try:
            result["relays_accepted"] = publisher(relay_list, chosen, content, keys)
        except Exception:  # noqa: BLE001 - a relay outage is a failure message, not a crash
            result["relays_accepted"] = 0
    result["success"] = result["relays_accepted"] >= MIN_RELAYS_ACCEPTED and result["blobs_accepted"] >= MIN_BLOBS_ACCEPTED
    if result["success"]:
        result["message"] = f"Sent - thank you. Mention this code if you write to us: {code}"
    else:
        result["message"] = (
            f"The report could not be sent ({result['blobs_accepted']} blob server(s) and "
            f"{result['relays_accepted']} relay(s) accepted it; at least {MIN_BLOBS_ACCEPTED} and "
            f"{MIN_RELAYS_ACCEPTED} are needed). The report is saved on this machine - "
            "use Save report to keep the zip."
        )
    return result