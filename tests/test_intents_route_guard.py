"""Never-tested routing and spoken-normalisation helpers in voxa/agent/intents.py.

tests/test_agent_intents.py (302 tests, green at this tip) drives the public
handlers only and never names these six ROUTER helpers: _canonical_time,
_date_name, _list_word, _dictation_request, _prepare and _route_command had
ZERO word-boundary references in tests/ at this tip (every `git grep -cw <name>
-- tests` empty). They are pure parsing over utterance strings - no GTK, no
audio, no network, no model - so this is a plain offline guard, not a hearing
pipeline (the voxa#72 / h-series ownership rule does not apply).

Observed behaviour is the contract: every assert below is re-probed at this tip
and pinned as-is, including the measured quirks - _list_word's "my list" ->
"list" (the trailing strip needs whitespace before "list"), _canonical_time's
whitespace-collapse fallback when parse_time does not understand a phrase, and
_prepare leaving "um," untouched because "um" is not in its _LEADING table.
These are not new expectations.
"""

from __future__ import annotations

import unittest

from voxa.agent import intents as I


# --- _date_name ---------------------------------------------------------------


class TestDateName(unittest.TestCase):
    def test_strips_leading_possessive_and_article(self):
        self.assertEqual(I._date_name("my mom"), "mom")
        self.assertEqual(I._date_name("the kids"), "kids")

    def test_strips_leading_remember_then_article(self):
        self.assertEqual(I._date_name("remember my mom"), "mom")

    def test_strips_dont_forget_that_then_article(self):
        self.assertEqual(I._date_name("don't forget that the kids"), "kids")

    def test_strips_note_that_then_article(self):
        self.assertEqual(I._date_name("note that mom"), "mom")

    def test_case_insensitive(self):
        self.assertEqual(I._date_name("Remember THE kids"), "kids")

    def test_bare_word_untouched(self):
        self.assertEqual(I._date_name("x"), "x")

    def test_empty_stays_empty(self):
        # None never reaches it: the code does `phrase or ''`.
        self.assertEqual(I._date_name(""), "")


# --- _list_word ---------------------------------------------------------------


class TestListWord(unittest.TestCase):
    def test_strips_leading_possessive_and_trailing_list(self):
        self.assertEqual(I._list_word("my shopping list"), "shopping")

    def test_strips_leading_article_and_trailing_list(self):
        self.assertEqual(I._list_word("the to-do list"), "to-do")

    def test_bare_name_untouched(self):
        self.assertEqual(I._list_word("shopping"), "shopping")

    def test_none_becomes_empty(self):
        self.assertEqual(I._list_word(None), "")

    def test_my_list_leaves_bare_list_quirk(self):
        # Measured quirk: the trailing strip needs whitespace before "list", so
        # "my list" only loses the leading "my" and keeps "list".
        self.assertEqual(I._list_word("my list"), "list")

    def test_case_insensitive_strips(self):
        self.assertEqual(I._list_word("MY Shopping LIST"), "Shopping")


# --- _canonical_time ----------------------------------------------------------


class TestCanonicalTime(unittest.TestCase):
    def test_understood_times_lower_to_spoken_form(self):
        self.assertEqual(I._canonical_time("9am"), "9 am")
        self.assertEqual(I._canonical_time("3:30pm"), "3:30 pm")
        self.assertEqual(I._canonical_time("7"), "7 am")

    def test_named_times_pass_through(self):
        self.assertEqual(I._canonical_time("noon"), "noon")
        self.assertEqual(I._canonical_time("midnight"), "midnight")
        self.assertEqual(I._canonical_time("3 pm"), "3 pm")

    def test_unparseable_falls_back_to_whitespace_collapse(self):
        self.assertEqual(I._canonical_time("nine o clock"), "nine o clock")

    def test_fallback_collapses_whitespace_runs(self):
        self.assertEqual(I._canonical_time("nine   o    clock"), "nine o clock")


# --- _prepare -----------------------------------------------------------------


class TestPrepare(unittest.TestCase):
    def test_strips_leading_filler_then_trailing_punct_then_trailing_filler(self):
        # "okay" is a leading filler, "please." a trailing filler + punctuation.
        self.assertEqual(I._prepare("okay, the report, please."), "the report")

    def test_um_is_not_a_leading_filler(self):
        # _LEADING has no "um": only the trailing "." is trimmed.
        self.assertEqual(I._prepare("um, the Report ."), "um, the Report")

    def test_inner_spacing_preserved(self):
        self.assertEqual(I._prepare("  a  b  "), "a  b")

    def test_repeated_leading_fillers_stripped(self):
        # _LEADING matches repeatedly: "please" then "can you".
        self.assertEqual(I._prepare("please can you the thing, thanks"), "the thing")

    def test_repeated_trailing_fillers_stripped(self):
        # _TRAILING matches repeatedly: "for me" then "please".
        self.assertEqual(I._prepare("the thing please for me"), "the thing")

    def test_all_filler_collapses_to_empty(self):
        self.assertEqual(I._prepare("hey, hi ok"), "")


# --- _dictation_request -------------------------------------------------------


class TestDictationRequest(unittest.TestCase):
    def test_exact_start_modes_return_true_no_target(self):
        for text in ("dictate", "start dictating", "start typing",
                     "dictation mode", "take a dictation"):
            self.assertEqual(I._dictation_request(text), (True, None))

    def test_into_the_separator_takes_a_target(self):
        self.assertEqual(I._dictation_request("start dictating into the notes"),
                         (True, "notes"))

    def test_into_separator_without_the(self):
        self.assertEqual(I._dictation_request("dictate into notes"),
                         (True, "notes"))

    def test_in_the_separator_takes_a_target(self):
        self.assertEqual(I._dictation_request("take a dictation in the text editor"),
                         (True, "text editor"))

    def test_in_separator_without_the(self):
        self.assertEqual(I._dictation_request("dictate in notes"),
                         (True, "notes"))

    def test_target_runs_through_clean_spoken_app_name(self):
        # clean_spoken_app_name drops the trailing "app".
        self.assertEqual(I._dictation_request("dictate into the text editor app"),
                         (True, "text editor"))

    def test_start_typing_the_email_is_not_a_mode_switch(self):
        # Deliberately narrow: an editing request, not a dictation mode.
        self.assertEqual(I._dictation_request("start typing the email"),
                         (False, None))

    def test_unrelated_text_is_false(self):
        self.assertEqual(I._dictation_request("convert the report into pdf"),
                         (False, None))


# --- _route_command -----------------------------------------------------------


class TestRouteCommand(unittest.TestCase):
    def test_convert_into_builds_convert_file(self):
        r = I._route_command("convert the report into pdf")
        self.assertEqual(r.tool, "convert_file")
        self.assertEqual(r.args, {"name": "report", "format": "pdf", "folder": ""})

    def test_convert_into_with_folder_captures_folder(self):
        r = I._route_command("convert the report into pdf file in documents folder")
        self.assertEqual(r.tool, "convert_file")
        self.assertEqual(r.args, {"name": "report", "format": "pdf", "folder": "documents"})

    def test_save_as_builds_convert_file(self):
        r = I._route_command("save the notes as pdf")
        self.assertEqual(r.tool, "convert_file")
        self.assertEqual(r.args, {"name": "notes", "format": "pdf", "folder": ""})

    def test_make_a_format_of_builds_convert_file(self):
        r = I._route_command("make a pdf of the report")
        self.assertEqual(r.tool, "convert_file")
        self.assertEqual(r.args, {"name": "report", "format": "pdf", "folder": ""})

    def test_transcribe_builds_transcribe_file(self):
        r = I._route_command("transcribe the meeting recording")
        self.assertEqual(r.tool, "transcribe_file")
        self.assertEqual(r.args, {"name": "meeting recording", "folder": ""})

    def test_focus_start_session_captures_duration_and_what(self):
        r = I._route_command("start a focus session for 25 minutes on coding")
        self.assertEqual(r.tool, "focus_start")
        self.assertEqual(r.args, {"duration": "25 minutes", "what": "coding"})

    def test_focus_need_captures_duration_only(self):
        r = I._route_command("i need to focus for 20 minutes")
        self.assertEqual(r.tool, "focus_start")
        self.assertEqual(r.args, {"duration": "20 minutes", "what": ""})

    def test_pomodoro_builds_empty_focus_start(self):
        r = I._route_command("start a pomodoro")
        self.assertEqual(r.tool, "focus_start")
        self.assertEqual(r.args, {"duration": "", "what": ""})

    def test_list_read_shopping(self):
        r = I._route_command("what is on my shopping list")
        self.assertEqual(r.tool, "list_read")
        self.assertEqual(r.args, {"list": "shopping"})

    def test_list_read_to_do(self):
        r = I._route_command("read me my to-do list")
        self.assertEqual(r.tool, "list_read")
        self.assertEqual(r.args, {"list": "to-do"})

    def test_take_picture_has_no_args(self):
        r = I._route_command("take a picture of me")
        self.assertEqual(r.tool, "take_picture")
        self.assertEqual(r.args, {})

    def test_browse_captures_url(self):
        r = I._route_command("browse to example.com")
        self.assertEqual(r.tool, "browse")
        self.assertEqual(r.args, {"url": "example.com"})

    def test_non_matching_returns_none(self):
        self.assertIsNone(I._route_command("stop focusing"))

    def test_empty_returns_none(self):
        self.assertIsNone(I._route_command(""))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
