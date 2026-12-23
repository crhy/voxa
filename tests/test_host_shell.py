"""One shell on the host stays open for all commands (#226). Here it is an ordinary shell of this computer."""

from __future__ import annotations

import re
import subprocess
import threading
import time
from pathlib import Path

import pytest

from voxa.agent import host
from voxa.agent.hostshell import HostShell


@pytest.fixture
def shell():
    shell = HostShell(["sh"])
    yield shell
    shell.close()


def run(shell, *command, stdin=None, timeout=5.0):
    return shell.run(list(command), stdin, timeout)


def test_it_gives_what_a_new_process_would_give(shell, tmp_path) -> None:
    name = tmp_path / "it's a \"name\" $HOME `id` * ; echo no"
    name.write_text("one\ntwo")
    for command in (["cat", str(name)], ["printf", "a\\r\\nb\\n\\n"], ["sh", "-c", "echo out; echo wrong >&2; exit 3"], ["true"], ["cat", "/no/such/file"],
                    ["echo", "", "two words", "line\nbreak"], ["sh", "-c", 'printf %s "$1"', "sh", "\u00e4 \u4f60"], ["head", "-c", "300000", "/dev/zero"]):
        real = subprocess.run(command, capture_output=True, text=True, check=False)
        mine = run(shell, *command)
        assert (mine.returncode, mine.stdout, mine.stderr) == (real.returncode, real.stdout, real.stderr), command


@pytest.mark.parametrize("text", ["", "one line", "two\nlines\n", "it's $HOME `id` \\n %s \u00e4\n\n", "x" * 400_000])
def test_text_for_the_program_arrives_as_it_is(shell, text) -> None:
    assert run(shell, "cat", stdin=text).stdout == text
    assert run(shell, "true", stdin=text).returncode == 0  # nobody read it
    assert run(shell, "echo", "next").stdout == "next\n"


def test_a_program_that_does_not_exist_and_a_name_that_the_shell_knows(shell) -> None:
    assert run(shell, "no-such-program-here").returncode == 127
    assert run(shell, "exit").returncode == 127  # not the shell's own word
    assert run(shell, "echo", "still here").stdout == "still here\n"


def test_too_slow_a_program_is_given_up_and_the_next_one_works(shell) -> None:
    began = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run(shell, "sleep", "5", timeout=0.2)
    assert time.monotonic() - began < 2
    assert run(shell, "echo", "next").stdout == "next\n"


def test_a_command_that_was_started_is_never_started_twice(shell, tmp_path) -> None:
    log = tmp_path / "log"
    with pytest.raises(subprocess.SubprocessError):  # it ends the shell itself, after it did its work
        run(shell, "sh", "-c", f"echo x >> {log}; kill -9 $PPID")
    assert log.read_text() == "x\n"
    assert run(shell, "echo", "next").stdout == "next\n"


@pytest.mark.parametrize("dying", ["exec <&-; sleep 0.2", "exec <&-; echo last words; sleep 0.2", "sleep 0.2"])
def test_a_shell_that_ended_before_it_came_to_the_command_leaves_it_to_the_old_way(dying) -> None:
    dead = HostShell(["sh", "-c", dying])
    assert dead.run(["echo", "hi"], None, 5) is None
    dead.close()


def test_what_a_child_left_behind_says_later_is_not_the_next_answer(shell) -> None:
    assert run(shell, "sh", "-c", "(sleep 0.2; echo late; echo late >&2) & echo now").stdout == "now\n"
    time.sleep(0.5)
    after = run(shell, "sh", "-c", "echo next; echo wrong >&2")
    assert (after.stdout, after.stderr) == ("next\n", "wrong\n")


def test_no_command_leaves_a_child_that_talks_into_the_shell() -> None:
    """Such a child would speak into the answer of the command after it, and the old way waited until it ended."""
    for path in Path("voxa").rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"""[^&>]&["']\s*[,\])]""", line) and re.search(r"""["']-c["']""", line):
                assert re.search(r">\s*/dev/null 2>&1 &", line), f"{path}:{number}"


def test_a_second_command_at_the_same_time_goes_the_old_way(shell) -> None:
    slow = threading.Thread(target=run, args=(shell, "sleep", "0.4"))
    slow.start()
    time.sleep(0.1)
    assert run(shell, "echo", "x") is None
    slow.join()
    assert run(shell, "echo", "x").stdout == "x\n"


def test_a_zero_byte_is_left_to_the_old_way(shell) -> None:
    assert run(shell, "echo", "a\0b") is None and run(shell, "cat", stdin="a\0b") is None


def test_run_uses_it_only_inside_flatpak_and_falls_back(monkeypatch, shell) -> None:
    monkeypatch.setattr(host, "_shell", shell)
    monkeypatch.setattr(host, "IN_FLATPAK", False)
    assert host.run(["echo", "a"]).stdout == "a\n" and shell._proc is None
    monkeypatch.setattr(host, "IN_FLATPAK", True)
    assert host.run(["echo", "a"]).stdout == "a\n" and shell._proc is not None
    assert host.run(["cat"], stdin="b").stdout == "b"
    with pytest.raises(subprocess.CalledProcessError) as failed:
        host.run(["sh", "-c", "echo why >&2; exit 4"], check=True)
    assert (failed.value.returncode, failed.value.stderr) == (4, "why\n")
    monkeypatch.setattr(host, "_shell", HostShell(["no-such-program-here"]))
    asked = []
    monkeypatch.setattr(host.subprocess, "run", lambda argv, **kwargs: (asked.append(argv), subprocess.CompletedProcess(argv, 0, "", ""))[1])
    assert host.run(["echo", "a"]).returncode == 0
    assert asked == [["flatpak-spawn", "--host", "--directory=/", "echo", "a"]]


def test_after_reading_ahead_her_first_sentence_waits_for_no_rule() -> None:
    from voxa.agent import intents

    def waiting() -> set[str]:
        return {name for name, rule in vars(intents).items() if isinstance(rule, intents._LazyPattern) and rule._compiled is None}

    intents.read_ahead()
    before = waiting()
    intents.route_spoken("what a lovely evening it is")
    assert waiting() == before
