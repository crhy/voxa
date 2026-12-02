#!/usr/bin/env python3
"""Prove the vd02b swarm path end to end (crhy/voxa#117): fetch the Spaced 0.8b
release torrent and its file over the real BitTorrent swarm with the host's
aria2c, verify the published sha256, then delete the model. Run from the checkout:

    /usr/bin/python3 tools/p2p_smoke.py

The .torrent, the model and the aria2c cache all land in .build/p2p-test/ and
vanish at the end; nothing keeps the ~650 MB file.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voxa import p2p, smallbrain


def main() -> int:
    checkout = Path(__file__).resolve().parent.parent
    dest = checkout / ".build" / "p2p-test"
    model = smallbrain.SPACED_BRAIN
    stats: dict = {}
    started = time.monotonic()
    path = p2p.fetch(
        model.torrent_url,
        dest,
        model.sha256,
        lambda done, total: None,
        threading.Event(),
        stats=stats,
    )
    seconds = time.monotonic() - started
    try:
        size_mb = path.stat().st_size / 1e6
        print(
            f"p2p ok: {size_mb:.1f} MB in {seconds:.1f} s, peers={stats.get('peers', 0)}, "
            f"webseed={str(bool(stats.get('webseed'))).lower()}, sha256 ok"
        )
        return 0
    finally:
        path.unlink(missing_ok=True)
        (dest / p2p.CACHE_DIRNAME).mkdir(parents=True, exist_ok=True)
        # drop the whole test directory including the cached .torrent
        for child in sorted(dest.rglob("*"), key=lambda p: len(str(p)), reverse=True):
            if child.is_file():
                child.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
