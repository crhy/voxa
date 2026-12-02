"""Never-tested coaching helpers in voxa/agent/suggest.py.

tests/test_agent_suggest.py (17 tests, green at this tip) drives the public
``suggest``/``SuggestionState`` only and never names these ten helpers:
_direct_browser, _direct_gmail, _direct_youtube, _parse_time, _signature,
_describe, _shortcut, _direct, _routine and _phrasing had ZERO word-boundary
references in tests/ at this tip (every ``git grep -cw <name> -- tests`` empty).
suggest.py is pure coaching: no GTK, no audio, no network, no model - not the
hearing pipeline, so the voxa#72 / h-series ownership rule does not apply.

Observed behaviour is the contract: every assert below is re-probed at this tip
and pinned as-is, including the measured quirks - the curly-quote coaching
strings, _parse_time falling back to None on non-ISO/non-str values, _describe
only capitalising the first letter, _shortcut catching the SHORT_FORMS KeyError
for a missing {name}, _direct's gap being a strict ``< 60`` (exactly 60 is None),
_routine scanning length 3 before 2, and _phrasing counting hearing.normalize's
case-preserving key so mixed-case variants never reach three. These are not new
expectations.
"""

from __future__ import annotations

import unittest
from datetime import datetime

from voxa.agent import suggest as S


def _iso(seconds: float) -> str:
    from datetime import timezone

    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(timespec="seconds")


# --- _direct_browser / _direct_gmail / _direct_youtube ----------------------


class TestLongWaysBuilders(unittest.TestCase):
    def test_direct_browser_opens_the_target(self):
        first = {"tool": "open_app", "args": {"name": "Brave"}}
        second = {"tool": "open_site", "args": {"name": "example.com"}}
        self.assertEqual(
            S._direct_browser(first, second),
            "You can skip opening the browser: just say “open example.com”.",
        )

    def test_direct_browser_name_is_casefolded(self):
        first = {"tool": "open_app", "args": {"name": "Browser"}}
        second = {"tool": "open_site", "args": {"name": "x.com"}}
        self.assertEqual(
            S._direct_browser(first, second),
            "You can skip opening the browser: just say “open x.com”.",
        )

    def test_direct_browser_url_passes_through(self):
        first = {"tool": "open_app", "args": {"name": "Brave"}}
        second = {"tool": "open_site", "args": {"url": "news.ycombinator.com"}}
        self.assertEqual(
            S._direct_browser(first, second),
            "You can skip opening the browser: just say “open news.ycombinator.com”.",
        )

    def test_direct_browser_non_browser_app_is_none(self):
        first = {"tool": "open_app", "args": {"name": "gimp"}}
        second = {"tool": "open_site", "args": {"name": "example.com"}}
        self.assertIsNone(S._direct_browser(first, second))

    def test_direct_browser_empty_target_is_none(self):
        first = {"tool": "open_app", "args": {"name": "Brave"}}
        self.assertIsNone(S._direct_browser(first, {"tool": "open_site", "args": {}}))

    def test_direct_gmail_matches_only_gmail(self):
        self.assertEqual(
            S._direct_gmail(
                {"tool": "open_site", "args": {"name": "GMail"}},
                {"tool": "compose_gmail", "args": {}},
            ),
            "You can say “compose an email” and I'll go straight there.",
        )

    def test_direct_gmail_other_site_is_none(self):
        first = {"tool": "open_site", "args": {"name": "github"}}
        self.assertIsNone(
            S._direct_gmail(first, {"tool": "compose_gmail", "args": {}})
        )

    def test_direct_youtube_needs_query(self):
        self.assertEqual(
            S._direct_youtube(
                {"tool": "open_site", "args": {"name": "youtube"}},
                {"tool": "play_youtube", "args": {"query": "jazz"}},
            ),
            "You can just say “play jazz”.",
        )

    def test_direct_youtube_empty_query_is_none(self):
        first = {"tool": "open_site", "args": {"name": "youtube"}}
        self.assertIsNone(
            S._direct_youtube(first, {"tool": "play_youtube", "args": {}})
        )

    def test_direct_youtube_other_site_is_none(self):
        first = {"tool": "open_site", "args": {"name": "github"}}
        self.assertIsNone(
            S._direct_youtube(first, {"tool": "play_youtube", "args": {"query": "jazz"}})
        )


# --- _parse_time ------------------------------------------------------------


class TestParseTime(unittest.TestCase):
    def test_iso_maps_to_local_epoch_via_same_expression(self):
        value = "2026-11-30T12:00:00"
        self.assertEqual(
            S._parse_time(value), datetime.fromisoformat(value).timestamp()
        )

    def test_non_iso_string_is_none(self):
        self.assertIsNone(S._parse_time("nope"))

    def test_non_string_is_none(self):
        self.assertIsNone(S._parse_time(5))
        self.assertIsNone(S._parse_time(None))


# --- _signature -------------------------------------------------------------


class TestSignature(unittest.TestCase):
    def test_args_are_sorted_into_a_tuple(self):
        self.assertEqual(
            S._signature({"tool": "x", "args": {"b": 2, "a": 1}}),
            ("x", (("a", 1), ("b", 2))),
        )

    def test_missing_args_is_empty_tuple(self):
        self.assertEqual(S._signature({"tool": "x"}), ("x", ()))

    def test_empty_args_is_empty_tuple(self):
        self.assertEqual(S._signature({"tool": "x", "args": {}}), ("x", ()))


# --- _describe --------------------------------------------------------------


class TestDescribe(unittest.TestCase):
    def test_compose_gmail_is_special_cased(self):
        self.assertEqual(S._describe("compose_gmail", {}), "compose an email")

    def test_only_first_letter_is_capitalized(self):
        self.assertEqual(S._describe("open_site", {"name": "example.com"}), "open Example.com")
        self.assertEqual(S._describe("play_youtube", {"query": "jazz"}), "play Jazz")

    def test_web_search_verb(self):
        self.assertEqual(
            S._describe("web_search", {"query": "a b"}), "search the web for A b"
        )

    def test_no_name_returns_verb_only(self):
        self.assertEqual(S._describe("switch_to", {}), "switch to")

    def test_unknown_tool_becomes_underscore_to_space(self):
        self.assertEqual(S._describe("some_tool", {}), "some tool")

    def test_name_then_query_then_url_order(self):
        self.assertEqual(
            S._describe("open_site", {"name": "n", "query": "q", "url": "u"}), "open N"
        )
        self.assertEqual(S._describe("open_site", {"query": "q", "url": "u"}), "open Q")
        self.assertEqual(S._describe("open_site", {"url": "u"}), "open U")


# --- _shortcut --------------------------------------------------------------


class TestShortcut(unittest.TestCase):
    def test_single_step_plan_builds_shortcut(self):
        records = [
            {
                "route": "plan",
                "ok": True,
                "tool": "play_youtube",
                "args": {"query": "jazz"},
                "heard": "play jazz",
                "time": _iso(1000),
            }
        ]
        result = S._shortcut(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "shortcut:play_youtube")
        self.assertEqual(result.kind, "shortcut")
        self.assertIsNone(result.action)
        self.assertEqual(
            result.text,
            "Next time you can just say “play jazz” and I'll do it instantly.",
        )

    def test_same_heard_previous_step_is_none(self):
        base = {
            "route": "plan",
            "ok": True,
            "tool": "play_youtube",
            "args": {"query": "jazz"},
            "heard": "play jazz",
        }
        records = [dict(base, time=_iso(1000)), dict(base, time=_iso(1001))]
        self.assertIsNone(S._shortcut(records))

    def test_routed_but_unshortable_tool_is_none(self):
        # battery_level is in ROUTED_TOOLS but not SHORT_FORMS.
        records = [
            {
                "route": "plan",
                "ok": True,
                "tool": "battery_level",
                "args": {},
                "heard": "battery",
                "time": _iso(1000),
            }
        ]
        self.assertIsNone(S._shortcut(records))

    def test_missing_short_form_arg_keyerror_is_caught(self):
        # open_app is in SHORT_FORMS ('open {name}') but the record has no name.
        records = [
            {
                "route": "plan",
                "ok": True,
                "tool": "open_app",
                "args": {},
                "heard": "open",
                "time": _iso(1000),
            }
        ]
        self.assertIsNone(S._shortcut(records))

    def test_non_plan_route_is_none(self):
        records = [
            {
                "route": "tool",
                "ok": True,
                "tool": "play_youtube",
                "args": {"query": "jazz"},
                "heard": "play jazz",
                "time": _iso(1000),
            }
        ]
        self.assertIsNone(S._shortcut(records))

    def test_ok_not_true_is_none(self):
        records = [
            {
                "route": "plan",
                "ok": False,
                "tool": "play_youtube",
                "args": {"query": "jazz"},
                "heard": "play jazz",
                "time": _iso(1000),
            }
        ]
        self.assertIsNone(S._shortcut(records))


# --- _direct ----------------------------------------------------------------


class TestDirect(unittest.TestCase):
    def _tool(self, tool, args, seconds):
        return {"route": "tool", "ok": True, "tool": tool, "args": args, "time": _iso(seconds)}

    def test_open_app_then_open_site(self):
        records = [
            self._tool("open_app", {"name": "brave"}, 1000),
            self._tool("open_site", {"name": "example.com"}, 1001),
        ]
        result = S._direct(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "direct:open_app>open_site")
        self.assertEqual(
            result.text,
            "You can skip opening the browser: just say “open example.com”.",
        )

    def test_open_site_gmail_then_compose_gmail(self):
        records = [
            self._tool("open_site", {"name": "gmail"}, 1000),
            self._tool("compose_gmail", {}, 1001),
        ]
        result = S._direct(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "direct:open_site>compose_gmail")

    def test_open_site_youtube_then_play_youtube(self):
        records = [
            self._tool("open_site", {"name": "youtube"}, 1000),
            self._tool("play_youtube", {"query": "jazz"}, 1001),
        ]
        result = S._direct(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "direct:open_site>play_youtube")

    def test_web_search_site_start(self):
        records = [
            self._tool("open_app", {"name": "brave"}, 1000),
            self._tool("web_search", {"query": "github repo"}, 1001),
        ]
        result = S._direct(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "direct:web_search:github")
        self.assertEqual(
            result.text, "I can open that directly: say “open github”."
        )

    def test_web_search_non_site_query_is_none(self):
        records = [
            self._tool("open_app", {"name": "brave"}, 1000),
            self._tool("web_search", {"query": "floob"}, 1001),
        ]
        self.assertIsNone(S._direct(records))

    def test_gap_exactly_60_is_none(self):
        first = datetime.fromisoformat("2026-11-30T12:00:00").isoformat()
        second = datetime.fromisoformat("2026-11-30T12:01:00").isoformat()
        records = [
            {"route": "tool", "ok": True, "tool": "open_app", "args": {"name": "brave"}, "time": first},
            {"route": "tool", "ok": True, "tool": "open_site", "args": {"name": "example.com"}, "time": second},
        ]
        self.assertIsNone(S._direct(records))

    def test_route_not_tool_is_none(self):
        records = [
            {"route": "plan", "ok": True, "tool": "open_app", "args": {"name": "brave"}, "time": _iso(1000)},
            self._tool("open_site", {"name": "example.com"}, 1001),
        ]
        self.assertIsNone(S._direct(records))

    def test_ok_not_true_is_none(self):
        records = [
            {"route": "tool", "ok": False, "tool": "open_app", "args": {"name": "brave"}, "time": _iso(1000)},
            self._tool("open_site", {"name": "example.com"}, 1001),
        ]
        self.assertIsNone(S._direct(records))

    def test_fewer_than_two_records_is_none(self):
        self.assertIsNone(S._direct([self._tool("open_app", {"name": "brave"}, 1000)]))


# --- _routine ---------------------------------------------------------------


class TestRoutine(unittest.TestCase):
    def _occurrence(self, steps, base, gap=0):
        out = []
        for offset, (tool, args) in enumerate(steps):
            out.append(
                {
                    "route": "tool",
                    "ok": True,
                    "tool": tool,
                    "args": args,
                    "time": _iso(base + offset * gap),
                }
            )
        return out

    def test_two_step_repeats_pass(self):
        records = []
        for k in range(3):
            records += self._occurrence(
                [("open_site", {"name": "gmail"}), ("compose_gmail", {})],
                1000 + k * 120,
                gap=30,
            )
        result = S._routine(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "routine:open_site>compose_gmail")
        self.assertEqual(
            result.text,
            "You often do open Gmail then compose an email. Want me to make that one command?",
        )
        self.assertEqual(
            result.action,
            {
                "create_routine": [
                    {"tool": "open_site", "args": {"name": "gmail"}},
                    {"tool": "compose_gmail", "args": {}},
                ],
                "name": "open Gmail then compose an email",
            },
        )

    def test_gaps_of_130_fail(self):
        records = []
        for k in range(3):
            records += self._occurrence(
                [("open_site", {"name": "gmail"}), ("compose_gmail", {})],
                1000 + k * 130,
                gap=30,
            )
        self.assertIsNone(S._routine(records))

    def test_only_two_occurrences_fail(self):
        records = []
        for k in range(2):
            records += self._occurrence(
                [("open_site", {"name": "gmail"}), ("compose_gmail", {})],
                1000 + k * 120,
                gap=30,
            )
        self.assertIsNone(S._routine(records))

    def test_three_step_repeat(self):
        steps = [
            ("open_app", {"name": "brave"}),
            ("open_site", {"name": "x.com"}),
            ("switch_to", {"name": "x.com"}),
        ]
        records = []
        for k in range(3):
            records += self._occurrence(steps, 1000 + k * 100, gap=10)
        result = S._routine(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "routine:open_app>open_site>switch_to")
        self.assertEqual(
            result.text,
            "You often do open Brave then open X.com then switch to X.com. Want me to make that one command?",
        )

    def test_length_three_scanned_before_two(self):
        # A repeating A,B,C also contains repeating A,B pairs; the length-3
        # window is found first so the key has three components.
        steps = [
            ("open_site", {"name": "a"}),
            ("open_site", {"name": "b"}),
            ("open_site", {"name": "c"}),
        ]
        records = []
        for k in range(3):
            records += self._occurrence(steps, 1000 + k * 100, gap=10)
        result = S._routine(records)
        self.assertIsNotNone(result)
        self.assertEqual(
            result.key, "routine:open_site>open_site>open_site"
        )

    def test_no_repeating_window_is_none(self):
        records = self._occurrence(
            [("open_site", {"name": "gmail"}), ("compose_gmail", {})], 1000, gap=30
        )
        self.assertIsNone(S._routine(records))


# --- _phrasing --------------------------------------------------------------


class TestPhrasing(unittest.TestCase):
    def _model(self, heard, seconds):
        return {"route": "model", "heard": heard, "time": _iso(seconds)}

    def test_three_model_repeats_of_a_command(self):
        records = [self._model("open the floob", 1000 + k) for k in range(3)]
        result = S._phrasing(records)
        self.assertIsNotNone(result)
        self.assertEqual(result.key, "phrasing:open the floob")
        self.assertEqual(result.kind, "phrasing")
        self.assertIsNone(result.action)
        self.assertEqual(
            result.text,
            "I keep not understanding “open the floob”. "
            "Tell me what you'd like it to do and I'll remember it.",
        )

    def test_two_repeats_is_none(self):
        records = [self._model("open the floob", 1000 + k) for k in range(2)]
        self.assertIsNone(S._phrasing(records))

    def test_normalize_keeps_case_so_variants_are_different_keys(self):
        # hearing.normalize(' Open the floob! ') -> 'Open the floob' (keeps
        # case, strips '!'), so the capitalised variant never reaches 3.
        records = [
            self._model(" Open the floob! ", 1000),
            self._model("open the floob", 1001),
            self._model("open the floob", 1002),
        ]
        self.assertIsNone(S._phrasing(records))

    def test_not_a_command_is_none(self):
        records = [self._model("hello there", 1000 + k) for k in range(3)]
        self.assertIsNone(S._phrasing(records))

    def test_non_model_route_is_ignored(self):
        records = [
            {"route": "tool", "heard": "open the floob", "time": _iso(1000 + k)}
            for k in range(3)
        ]
        self.assertIsNone(S._phrasing(records))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
