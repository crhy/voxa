#!/usr/bin/env python3
"""Collect the encrypted problem reports sent to the Voxa maintainers (task vrep1).

The app sends each report as ONE NIP-17/NIP-44 direct message to the maintainers'
npub (voxa/data/report_recipients.json), with the report zip as an encrypted blob
on public Blossom servers. This tool is the maintainer side: it reads the
maintainer nsec from ~/.config/voxa-reports/key (a 0600 file, never in the repo),
fetches the DMs from the public relays, downloads each blob, verifies its sha256,
decrypts it with the blob key the DM carries, and saves every report to
~/voxa-reports/<code>/.

It is idempotent - a report code already collected is skipped - and --since only
looks at DMs newer than a point in time. It belongs on the separate always-on
collector server (tools/voxa-reports-server/), never on a developer workstation:
rhY, 2026-12 ("put it on a different server, not BigBoy").

Usage: voxa-reports.py [--key PATH] [--out DIR] [--since DATE] [--relays URL ...]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nostr_sdk as ns

from voxa import reportsend

#: The relays to poll when --relays is not given: the ones the app ships.
DEFAULT_RELAYS = reportsend.load_server_config()["relays"]


def read_key(path: Path) -> ns.Keys:
    """The maintainer key from its 0600 file; the nsec never goes anywhere else."""
    nsec = path.read_text(encoding="utf-8").strip()
    if not nsec.startswith("nsec1"):
        raise SystemExit(f"{path} does not hold an nsec1... key")
    return ns.Keys.parse(nsec)


async def _fetch_async(keys: ns.Keys, relays: list[str], since: ns.Timestamp | None) -> list:
    client = ns.ClientBuilder().build()
    for url in relays:
        await client.add_relay(ns.RelayUrl.parse(url))
    await client.connect()
    await asyncio.sleep(0.5)
    filt = ns.Filter().kinds([ns.Kind(1059)]).pubkeys([keys.public_key()])
    if since is not None:
        filt = filt.since(since)
    events = await client.fetch_events(ns.ReqTarget.auto([filt]))
    await client.shutdown()
    return list(events)


def fetch_dms(keys: ns.Keys, relays: list[str], since: ns.Timestamp | None = None) -> list:
    """The gift-wrapped DMs waiting for the maintainer key on the given relays."""
    return asyncio.run(_fetch_async(keys, relays, since))


def unwrap_dm(keys: ns.Keys, event: ns.Event) -> dict:
    """One DM's plaintext: {code, summary, blobs, blob_key}.

    NIP-44 is unwrapped twice by hand - gift wrap, then seal, then rumor -
    because nostr_sdk 0.45's UnwrappedGift.from_gift_wrap fails on the version
    field the SDK itself writes (verified against a live relay round trip).
    """
    seal = json.loads(ns.nip44_decrypt(keys.secret_key(), event.author(), event.content()))
    rumor_plain = ns.nip44_decrypt(keys.secret_key(), ns.PublicKey.parse(seal["pubkey"]), seal["content"])
    rumor = json.loads(rumor_plain)
    return json.loads(rumor["content"])


def collect_report(content: dict, out_root: Path) -> Path | None:
    """Download, verify and decrypt one report into <out_root>/<code>/; None when
    already collected or every blob failed. Idempotent: an existing report.zip
    for the code means the report is already here."""
    code = str(content.get("code", "")).strip()
    if not code:
        return None
    folder = out_root / code
    zip_path = folder / "report.zip"
    if zip_path.exists():
        return None
    for blob in content.get("blobs", []):
        url = str(blob.get("url", ""))
        if not url:
            continue
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                ciphertext = response.read()
        except Exception:  # noqa: BLE001 - a dead mirror: try the next one
            continue
        if hashlib.sha256(ciphertext).hexdigest() != str(blob.get("sha256", "")):
            continue  # corrupt or swapped: never decrypt something unverified
        try:
            plaintext = reportsend.decrypt_report_zip(ciphertext, str(content.get("blob_key", "")))
        except Exception:  # noqa: BLE001 - a wrong key or a truncated blob
            continue
        folder.mkdir(parents=True, exist_ok=True)
        zip_path.write_bytes(plaintext)
        (folder / "report.txt").write_text(
            f"Voxa problem report {code}\n\n{content.get('summary', '')}\n", encoding="utf-8"
        )
        return folder
    return None


def parse_since(text: str) -> ns.Timestamp:
    """--since accepts an ISO date or datetime; anything else is the user's error."""
    moment = datetime.fromisoformat(text)
    return ns.Timestamp.from_secs(int(moment.timestamp()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--key", default="~/.config/voxa-reports/key", help="the maintainer nsec file (0600)")
    parser.add_argument("--out", default="~/voxa-reports", help="where collected reports are saved")
    parser.add_argument("--since", default=None, help="only DMs newer than this ISO date/datetime")
    parser.add_argument("--relays", nargs="*", default=None, help="relays to poll (default: the shipped ones)")
    args = parser.parse_args(argv)
    key_path = Path(args.key).expanduser()
    if not key_path.exists():
        print(f"No maintainer key at {key_path}; nothing to collect with.", file=sys.stderr)
        return 2
    keys = read_key(key_path)
    relays = args.relays or DEFAULT_RELAYS
    if not relays:
        print("No relays to poll (--relays or voxa/data/report_servers.json).", file=sys.stderr)
        return 2
    since = parse_since(args.since) if args.since else None
    events = fetch_dms(keys, relays, since)
    out_root = Path(args.out).expanduser()
    collected = 0
    for event in events:
        try:
            content = unwrap_dm(keys, event)
        except Exception:  # noqa: BLE001 - one malformed DM must not stop the run
            continue
        folder = collect_report(content, out_root)
        if folder is not None:
            collected += 1
            print(f"collected {content.get('code', '?')} -> {folder}")
    print(f"{collected} new report(s), {len(events)} DM(s) seen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())