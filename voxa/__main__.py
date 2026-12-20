from __future__ import annotations

import sys

from .application import VoxaApplication
from .crashlog import enable_crash_log


def main() -> int:
    # Issue #188: a crash must leave a traceback, not just a core - and the log
    # has to be live before the first native library loads.
    enable_crash_log()
    return VoxaApplication().run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
