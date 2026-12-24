"""Form fill knows the phone field (f639; the #63/#41 remainder: profile fields inside forms).

The phone number Voxa keeps in the settings profile, or remembers as a fact,
now fills a form's Phone field; every other field behaves exactly as before.
Offline only: FakeSession and monkeypatched memory, contacts and location -
no browser, no network, no mic, no keyring.
"""

from __future__ import annotations

import pytest

from voxa.agent.tools import forms
from voxa.agent.tools import profile as profile_store
from voxa.agent.tools.forms import field_key, fill_form, form_fields, profile_values

OUTLINE = [
    {"n": 1, "kind": "field", "text": "Your name", "placeholder": "", "href": ""},
    {"n": 2, "kind": "field", "text": "Street address", "placeholder": "", "href": ""},
    {"n": 3, "kind": "field", "text": "Email", "placeholder": "", "href": ""},
    {"n": 4, "kind": "field", "text": "Phone", "placeholder": "", "href": ""},
    {"n": 5, "kind": "button", "text": "Submit", "placeholder": "", "href": ""},
]


class FakeSession:
    """Records what the form tools ask for; no browser, no network, no sound."""

    def __init__(self, outline=None, takes=None):
        self._outline = list(outline if outline is not None else OUTLINE)
        self._takes = takes
        self.typed: list[tuple[str, str, bool]] = []
        self.clicked: list[str] = []

    def outline(self, limit=60):
        return list(self._outline)

    def type_into(self, field, value, submit=False):
        self.typed.append((field, value, submit))
        if self._takes is not None and field not in self._takes:
            return False
        return True

    def click(self, text, settle_ms=600):
        self.clicked.append(text)
        return text


@pytest.fixture
def jane(monkeypatch):
    """A profile that knows a name, an email and a phone number from memory."""
    monkeypatch.setattr(
        forms,
        "_read_memory",
        lambda: (
            "- 2026-01-05 | My name is Jane Doe\n"
            "- 2026-01-06 | My email is jane.doe@example.com\n"
            "- 2026-01-05 | My phone number is 503 555 0100\n"
        ),
    )
    monkeypatch.setattr(forms.contact_store, "get_contacts", lambda: {"jane doe": "jane.doe@example.com"})
    monkeypatch.setattr(forms, "_home_location", lambda: "Portland, Oregon")
    return {
        "name": "Jane Doe",
        "address": "Portland, Oregon",
        "email": "jane.doe@example.com",
        "phone": "503 555 0100",
    }


def test_field_key_maps_the_phone_labels():
    for label in ("Phone", "Phone number", "Cell phone", "Mobile", "Telephone", "Landline"):
        assert field_key(label) == "phone", label


def test_field_key_keeps_the_other_keys():
    assert field_key("File name") == ""
    assert field_key("Filename") == ""
    assert field_key("Domain name") == ""
    assert field_key("Email") == "email"
    assert field_key("Your name") == "name"
    assert field_key("Street address") == "address"


def test_profile_values_come_from_facts_contacts_location_and_phone(jane):
    assert profile_values() == jane


def test_profile_values_phone_is_empty_when_nothing_is_known(monkeypatch):
    monkeypatch.setattr(forms, "_read_memory", lambda: "")
    monkeypatch.setattr(forms.contact_store, "get_contacts", None)
    monkeypatch.setattr(forms, "_home_location", lambda: "")
    values = profile_values()
    assert values["phone"] == ""
    assert set(values) == {"name", "address", "email", "phone"}


@pytest.mark.parametrize(
    "line",
    [
        "My phone number is 503 555 0100",
        "My phone is 503 555 0100",
        "My cell phone is 503 555 0100",
        "My mobile phone is 503 555 0100",
        "My home phone is 503 555 0100",
        "My telephone is 503 555 0100",
        "My landline is 503 555 0100",
    ],
)
def test_profile_values_phone_matches_the_voice_word_set(monkeypatch, line):
    monkeypatch.setattr(forms, "_read_memory", lambda: f"- 2026-01-05 | {line}")
    monkeypatch.setattr(forms.contact_store, "get_contacts", None)
    monkeypatch.setattr(forms, "_home_location", lambda: "")
    assert profile_values()["phone"] == "503 555 0100"


def test_the_saved_profile_wins_per_field_over_memory(monkeypatch):
    saved = {"name": "Jane Roe", "home_address": "7 high street", "phone_number": "503 555 0199"}
    monkeypatch.setattr(profile_store, "get_profile", lambda field: saved.get(field, ""))
    monkeypatch.setattr(
        forms,
        "_read_memory",
        lambda: (
            "- 2026-01-05 | My name is Jane Doe\n"
            "- 2026-01-06 | My email is jane.doe@example.com\n"
            "- 2026-01-05 | My phone number is 503 555 0100\n"
        ),
    )
    monkeypatch.setattr(forms.contact_store, "get_contacts", lambda: {"jane doe": "jane.doe@example.com"})
    monkeypatch.setattr(forms, "_home_location", lambda: "Portland, Oregon")
    assert profile_values() == {
        "name": "Jane Roe",
        "address": "7 high street",
        "email": "jane.doe@example.com",
        "phone": "503 555 0199",
    }


def test_an_empty_saved_field_falls_back_to_memory(monkeypatch):
    saved = {"name": "", "home_address": "", "phone_number": ""}
    monkeypatch.setattr(profile_store, "get_profile", lambda field: saved.get(field, ""))
    monkeypatch.setattr(
        forms,
        "_read_memory",
        lambda: "- 2026-01-05 | My name is Jane Doe\n- 2026-01-05 | My phone number is 503 555 0100",
    )
    monkeypatch.setattr(forms.contact_store, "get_contacts", None)
    monkeypatch.setattr(forms, "_home_location", lambda: "Portland, Oregon")
    assert profile_values() == {
        "name": "Jane Doe",
        "address": "Portland, Oregon",
        "email": "",
        "phone": "503 555 0100",
    }


def test_fill_form_types_the_phone_field_when_the_value_is_known(jane):
    session = FakeSession()
    outcome = fill_form(session, jane, form_fields(OUTLINE))
    assert session.typed == [
        ("Your name", "Jane Doe", False),
        ("Street address", "Portland, Oregon", False),
        ("Email", "jane.doe@example.com", False),
        ("Phone", "503 555 0100", False),
    ]
    assert outcome["filled"] == ["Your name", "Street address", "Email", "Phone"]
    assert outcome["unknown"] == []
    assert outcome["failed"] == []


def test_fill_form_lists_phone_under_unknown_when_it_is_not_known(monkeypatch):
    monkeypatch.setattr(forms, "_read_memory", lambda: "")
    monkeypatch.setattr(forms.contact_store, "get_contacts", None)
    monkeypatch.setattr(forms, "_home_location", lambda: "")
    session = FakeSession()
    outcome = fill_form(session, profile_values(), form_fields(OUTLINE))
    assert outcome["unknown"] == ["Your name", "Street address", "Email", "Phone"]
    assert outcome["filled"] == []
    assert session.typed == []


def test_fill_form_never_submits_the_phone(jane):
    session = FakeSession()
    fill_form(session, profile_values(), form_fields(OUTLINE))
    assert [submit for _field, _value, submit in session.typed] == [False] * 4
    assert session.clicked == []


def test_a_cancellation_is_not_a_cell_phone():
    from voxa.agent.tools.forms import field_key

    assert field_key("Cancellation reason") == ""
    assert field_key("Cell") == field_key("Mobile number") == field_key("Your telephone") == "phone"
