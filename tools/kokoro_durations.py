#!/usr/bin/env python3
"""Make the Kokoro graph report the phoneme lengths it speaks with.

    python3 tools/kokoro_durations.py model.onnx

The released graph computes them (/encoder/Cast_output_0) and keeps them to itself. This
appends one Identity node and one graph output called "duration", the name kokoro-onnx looks
for. Protobuf merges a repeated message, so appending is enough: nothing in the file is
rewritten and the audio is the same, sample for sample. Standard library only, because the
Flatpak build runs it. Running it twice is refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

SOURCE = b"/encoder/Cast_output_0"


def _field(number: int, data: bytes) -> bytes:
    size, length = len(data), bytearray()
    while True:
        length.append((size & 127) | (128 if size > 127 else 0))
        size >>= 7
        if not size:
            return bytes([number << 3 | 2]) + bytes(length) + data


def patch() -> bytes:
    """A ModelProto holding only the extra node and output."""
    node = _field(1, SOURCE) + _field(2, b"duration") + _field(3, b"voxa_duration") + _field(4, b"Identity")
    output = _field(1, b"duration") + _field(2, _field(1, b"\x08\x07"))  # tensor(int64)
    return _field(7, _field(1, node) + _field(12, output))


def main(argv: list[str]) -> int:
    path = Path(argv[1])
    data = path.read_bytes()
    if SOURCE not in data:
        print(f"{path} is not the Kokoro graph this knows", file=sys.stderr)
        return 1
    if data.endswith(patch()):
        print(f"{path} reports its durations already", file=sys.stderr)
        return 1
    with path.open("ab") as model:
        model.write(patch())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
