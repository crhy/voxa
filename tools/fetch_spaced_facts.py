#!/usr/bin/env python3
"""Prove the fact-base pin in voxa/factsdb.py is real (task vd03b).

Fetch the v12.26 release's spaced-facts-12.26.db into a directory, recompute its
sha256 from the bytes on disk (independent of voxa.smallbrain.download's own
check) and compare it to the pinned digest. The file is deleted afterwards unless
--keep is given, so the checkout never keeps a second release asset around.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voxa import factsdb

BLOCK = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def download_to(dest_dir: Path, timeout: int = 120) -> Path:
    model = factsdb.SPACED_FACTS_DB
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / model.filename
    with urllib.request.urlopen(model.url, timeout=timeout) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(BLOCK)
            if not chunk:
                break
            handle.write(chunk)
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest_dir", nargs="?", default=".build/facts_dl")
    parser.add_argument("--keep", action="store_true", help="leave the downloaded file in place")
    parser.add_argument("--url-only", action="store_true", help="print the URL and exit without downloading")
    args = parser.parse_args(argv)

    model = factsdb.SPACED_FACTS_DB
    if args.url_only:
        print(model.url)
        return 0

    dest = download_to(Path(args.dest_dir))
    size = dest.stat().st_size
    digest = sha256_file(dest)
    if size != model.bytes:
        print(f"SIZE MISMATCH want={model.bytes} got={size}")
        dest.unlink(missing_ok=True)
        return 1
    if digest != model.sha256:
        print(f"SHA MISMATCH want={model.sha256} got={digest}")
        dest.unlink(missing_ok=True)
        return 1
    if not args.keep:
        dest.unlink()
    print(f"OK {model.filename} bytes={size} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
