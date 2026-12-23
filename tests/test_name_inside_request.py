"""Her name inside a request belongs to the request (#214)."""

import pytest

from voxa.conversation import strip_addressed_wake


@pytest.mark.parametrize(("wake", "heard", "request_text"), [
    ("voxa", "Voxa, search for Voxa reviews", "search for Voxa reviews"),
    ("voxa", "Voxa, open voxa.org", "open voxa.org"),
    ("voxa", "Voxa, is this Voxa?", "is this Voxa"),
    ("voxa", "Voxa, tell me about Voxa. What can it do?", "tell me about Voxa. What can it do"),
    ("computer", "Computer, restart my computer", "restart my computer"),
    ("computer", "Computer, why is my computer slow?", "why is my computer slow"),
    # Addressed again: the request starts there.
    ("voxa", "Voxa can do so many things. Voxa, list them.", "list them"),
    ("voxa", "Voxa, Voxa, open Pluma", "open Pluma"),
    ("voxa", "Hey Voxa. Hey Voxa, stop", "stop"),
    ("voxa", "Voxa? Voxa?", ""),
    # Not said to her.
    ("voxa", "I did a lot of work on Voxa.", None),
])
def test_the_request_is_what_follows_her_name(wake, heard, request_text) -> None:
    assert strip_addressed_wake(heard, wake) == request_text
