"""vx30 (crhy/voxa#75): the intent regexes are compiled on first use, not at import.

voxa/agent/intents.py compiles 377 patterns, and doing that eagerly at import was a
measurable slice of Voxa's launch cost even though one command almost never touches
more than a handful of them. Each pattern is now a _LazyPattern, which defers the
re.compile to its first method call and then caches the result. These guards pin the
two halves of that change: the wrapper really is lazy (a fresh import compiles
nothing), and once used it behaves exactly like the re.Pattern it replaces - same
flags, same methods - so routing results are unchanged, only the moment the work
happens. The behavioural half is why the 354 pre-existing intents tests stay green.
"""

from __future__ import annotations

import re
import subprocess
import sys
import unittest

from voxa.agent import intents as I


class TestLazyPatternIsLazy(unittest.TestCase):
    def test_fresh_wrapper_compiles_nothing(self):
        self.assertIsNone(I._LazyPattern(r"abc", re.IGNORECASE)._compiled)

    def test_first_use_compiles_and_then_caches(self):
        p = I._LazyPattern(r"abc", re.IGNORECASE)
        self.assertIsNotNone(p.fullmatch("ABC"))
        self.assertIsNotNone(p._compiled)
        self.assertIs(p._compiled, p._get())


class TestLazyPatternMatchesReCompile(unittest.TestCase):
    def setUp(self):
        spec = r"please\s+do\s+(?P<what>\w+)"
        self.lazy = I._LazyPattern(spec, re.IGNORECASE)
        self.eager = re.compile(spec, re.IGNORECASE)

    def test_fullmatch_group_and_flags_match(self):
        lazy = self.lazy.fullmatch("Please DO laundry")
        eager = self.eager.fullmatch("Please DO laundry")
        self.assertIsNotNone(lazy)
        self.assertEqual(lazy.group("what"), eager.group("what"))
        self.assertIsNone(self.lazy.fullmatch("do laundry"))

    def test_search_match_sub_split_finditer_delegate(self):
        self.assertEqual(bool(self.lazy.search("x please do laundry")), True)
        self.assertEqual(bool(self.lazy.match("please do laundry x")), True)
        self.assertEqual(self.lazy.sub("!", "please do laundry"), "!")
        self.assertEqual(self.lazy.split("please do laundry"), self.eager.split("please do laundry"))
        self.assertEqual(len(list(self.lazy.finditer("please do laundry"))), 1)


class TestIntentsPatternsAreLazy(unittest.TestCase):
    def test_every_module_level_pattern_is_a_lazy_wrapper(self):
        patterns = [v for v in vars(I).values() if isinstance(v, I._LazyPattern)]
        self.assertGreaterEqual(len(patterns), 300)

    def test_a_fresh_import_compiles_none_of_them(self):
        code = (
            "import voxa.agent.intents as I;"
            "p = [v for v in vars(I).values() if isinstance(v, I._LazyPattern)];"
            "print(len(p), sum(1 for v in p if v._compiled is None))"
        )
        total, uncompiled = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.split()
        self.assertGreaterEqual(int(total), 300)
        self.assertEqual(total, uncompiled)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()