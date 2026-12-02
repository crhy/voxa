"""Never-tested pure name/task helpers of voxa/agent/devstatus.py stay pinned (f613).

Guards only _norm_name, _basename and _task_sentence: stdlib-only helpers, no git,
no subprocess, no network, no device. parse_git_status / spoken_git / parse_task_line
are already covered by tests/test_devstatus.py.
"""

from __future__ import annotations

import pytest

from voxa.agent.devstatus import _basename, _norm_name, _task_sentence


def test_norm_name_lowercases_hyphens_and_strips_the_project() -> None:
    assert _norm_name("EdisonProject") == "edisonproject"
    assert _norm_name("the EdisonProject") == "edisonproject"
    assert _norm_name("The Foo project") == "foo"
    assert _norm_name("the  Bar-Baz  project") == "bar baz"
    assert _norm_name("FOO-PROJECT") == "foo"
    assert _norm_name("  The X project  ") == "x"
    assert _norm_name("Élan Project") == "élan"
    assert _norm_name("") == ""


def test_norm_name_whitespace_collapse_beats_the_prefix_strip() -> None:
    # Whitespace is collapsed before the "the " prefix is stripped, so the bare
    # word "the " keeps it ("the"), while "project" forms stay as measured.
    assert _norm_name("the ") == "the"
    assert _norm_name("project") == "project"
    assert _norm_name("the project") == "project"


def test_norm_name_requires_a_str() -> None:
    with pytest.raises(AttributeError) as exc:
        _norm_name(None)
    assert "'NoneType' object has no attribute 'lower'" in str(exc.value)


def test_basename_takes_the_last_posix_part() -> None:
    assert _basename("/home/me/voxa") == "voxa"
    assert _basename("voxa/") == "voxa"
    assert _basename("/a/b/c/") == "c"
    assert _basename("a//") == "a"
    assert _basename("./x/") == "x"


def test_basename_empty_for_root_slashes_and_empty() -> None:
    assert _basename("/") == ""
    assert _basename("") == ""
    assert _basename("///") == ""


def test_basename_leaves_windows_backslashes_untouched() -> None:
    assert _basename("C:\\x") == "C:\\x"


def test_task_sentence_reports_passed_and_failed_last_task() -> None:
    assert _task_sentence("12:00:00 abc OK") == " Its last task, abc, passed."
    assert _task_sentence("12:00:00 abc OK trailing") == " Its last task, abc, passed."
    assert _task_sentence("12:00:00 abc did not pass") == " Its last task, abc, did not pass."


def test_task_sentence_uses_last_word_of_the_start_group() -> None:
    assert _task_sentence("START taskA") == " It is working on taskA."


def test_task_sentence_empty_for_unparsed_and_missing_lines() -> None:
    # A leading "\S+" like a timestamp breaks the START match entirely.
    assert _task_sentence("12:00:00 START radio -> x") == ""
    assert _task_sentence("garbage line") == ""
    assert _task_sentence("  ") == ""
    assert _task_sentence(None) == ""
