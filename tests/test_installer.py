"""#132: Voxa must never start a privileged ``pkexec sh`` root shell.

This scans every Python source in ``voxa/`` for a literal command whose
arguments begin ``pkexec`` then ``sh`` (or a string spelling it), because a
downloaded script must not be handed to an elevated shell at all.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pkexec_sh_sites() -> list[str]:
    hits: list[str] = []
    for path in (ROOT / "voxa").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.List):
                for first, second in zip(node.elts, node.elts[1:], strict=False):
                    if (
                        isinstance(first, ast.Constant)
                        and isinstance(second, ast.Constant)
                        and first.value == "pkexec"
                        and second.value == "sh"
                    ):
                        hits.append(str(path))
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"\bpkexec\s+sh\b", node.value):
                    hits.append(str(path))
    return hits


def test_no_voxa_code_starts_pkexec_sh() -> None:
    assert _pkexec_sh_sites() == []
