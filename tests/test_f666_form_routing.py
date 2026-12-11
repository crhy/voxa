from voxa.agent.intents import ROUTED_TOOLS, route
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import default_registry


def test_form_phrases_route_to_the_form_tools():
    cases = [
        ("read the form", "form_read", None),
        ("what fields does the form have", "form_read", None),
        ("list the form fields", "form_read", None),
        ("fill the form", "form_fill", None),
        ("fill in this form", "form_fill", None),
        ("submit the form", "form_submit", ""),
        ("send the form", "form_submit", ""),
        ("yes, submit the form", "form_submit", "yes"),
        ("yes, send the form", "form_submit", "yes"),
    ]
    for phrase, tool, confirm in cases:
        r = route(phrase)
        assert r is not None and r.tool == tool, f"{phrase!r} -> {r}"
        if confirm is not None:
            assert r.args["confirm"] == confirm, f"{phrase!r} -> {r}"


def test_email_file_type_and_button_phrases_keep_their_tools():
    cases = [
        ("send the email", "send_gmail"),
        ("save the file", "file_dialog"),
        ("type hello", "type_text"),
        ("press the submit button", "click_on"),
    ]
    for phrase, expected in cases:
        r = route(phrase)
        assert r is not None and r.tool == expected, f"{phrase!r} -> {r}"


def test_filling_a_named_field_stays_unrouted():
    assert route("fill the name field with john") is None


def test_form_tools_are_registered_routed_and_risked():
    registry = default_registry()
    names = registry.names()
    for name in ("form_read", "form_fill", "form_submit"):
        assert name in names, f"{name} is not registered"
        assert name in ROUTED_TOOLS, f"{name} is not in ROUTED_TOOLS"
    assert int(registry.get("form_read").risk) == int(RiskLevel.READ_ONLY)
    assert int(registry.get("form_fill").risk) == int(RiskLevel.REVERSIBLE)
    assert int(registry.get("form_submit").risk) == int(RiskLevel.EXTERNAL_WRITE)