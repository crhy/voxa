"""Never-tested pure name/task helpers of voxa.agent.devstatus guarded exactly."""

from __future__ import annotations

import pytest

from voxa.agent.devstatus import _basename, _norm_name, _task_sentence


def test_norm_name_lowercase_dash_collapse() -> None:
    assert _norm_name("EdisonProject") == "edisonproject"
    assert _norm_name("the EdisonProject") == "edisonproject"
    assert _norm_name("the  Bar-Baz  project") == "bar baz"
    assert _norm_name("  The X project  ") == "x"
    assert _norm_name("") == ""


def test_norm_name_the_and_project_strips() -> None:
    assert _norm_name("The Foo project") == "foo"
    assert _norm_name("FOO-PROJECT") == "foo"
    # whitespace collapse runs before the "the " strip, so the prefix survives
    assert _norm_name("the ") == "the"
    assert _norm_name("project") == "project"
    assert _norm_name("the project") == "project"


def test_norm_name_unicode_and_none() -> None:
    assert _norm_name("Élan Project") == "élan"
    with pytest.raises(AttributeError):
        _norm_name(None)  # type: ignore[arg-type]


def test_basename_rstrip_split() -> None:
    assert _basename("/home/me/voxa") == "voxa"
    assert _basename("voxa/") == "voxa"
    assert _basename("/a/b/c/") == "c"
    assert _basename("/") == ""
    assert _basename("") == ""
    assert _basename("///") == ""
    assert _basename("a//") == "a"
    assert _basename("./x/") == "x"


def test_basename_posix_only() -> None:
    assert _basename("C:\\x") == "C:\\x"


def test_task_sentence_passed_and_failed() -> None:
    assert _task_sentence("12:00:00 abc OK") == " Its last task, abc, passed."
    assert _task_sentence("12:00:00 abc OK trailing") == " Its last task, abc, passed."
    assert _task_sentence("12:00:00 abc did not pass") == " Its last task, abc, did not pass."


def test_task_sentence_working_and_breaks() -> None:
    assert _task_sentence("START taskA") == " It is working on taskA."
    # the leading \S+ in the OK/fail patterns breaks a START line with a timestamp
    assert _task_sentence("12:00:00 START radio -> x") == ""


def test_task_sentence_empty_inputs() -> None:
    assert _task_sentence("garbage line") == ""
    assert _task_sentence("  ") == ""
    assert _task_sentence(None) == ""
