"""Voxa application package."""

import os
import sys

# NumPy 2 madvise()s its big temporaries to huge pages; khugepaged on this machine
# stalls on compaction (compact_fail 111k of 137k stalls, measured 2026-11-25) while
# the local model pins tens of GB, and DTLN per-block work burned 20x kernel time to
# user time - the same work that runs while Voxa is LIVE. Opt out before any voxa
# module imports numpy (this package __init__ runs first, by Python import order).
# Not under pytest: the suite MEASURES DTLN block latency (test_dtln_stage.py), and on
# this machine huge pages win there - measured 2026-12-10: opt-out p99 > 8.0 ms and the
# suite 682 s; opt-in p99 3.7 ms and the suite 538 s. Every live path (voxa.py, the
# flatpak app, VoxaTest) imports this package outside pytest, so live keeps the opt-out.
if "pytest" not in sys.modules:
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

APP_ID = "io.github.crhy.voxa"
APP_NAME = "Voxa"
APP_VERSION = "0.1.13-rc1"  # the one place the version is written; see tools/release_check.py
__version__ = APP_VERSION
