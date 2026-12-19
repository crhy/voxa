from voxa.agent.intents import ROUTED_TOOLS, route
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import default_registry


def test_named_field_fill_phrases_route_to_the_field_tools():
    cases = [
        ("fill in the name field with rhY", "fill_field", {"field": "name", "value": "rhY"}),
        ("fill the name field with rhY", "fill_field", {"field": "name", "value": "rhY"}),
        ("fill out the address field with 12 Main St", "fill_field", {"field": "address", "value": "12 Main St"}),
        ("set the email field to rhY@example.com", "fill_field", {"field": "email", "value": "rhY@example.com"}),
        ("fill in the email field with rhY@example.com", "fill_field", {"field": "email", "value": "rhY@example.com"}),
    ]
    for phrase, tool, args in cases:
        r = route(phrase)
        assert r is not None and r.tool == tool, f"{phrase!r} -> {r}"
        assert r.args == args, f"{phrase!r} -> {r}"


def test_named_field_submit_phrases_reach_fill_and_submit_first():
    # The submit route is checked before the general field route and before compound
    # detection, so "and submit" is the action and never swallowed into the field name.
    cases = [
        ("fill and submit the name field with rhY", "fill_and_submit", {"field": "name", "value": "rhY"}),
        ("fill the name field and submit rhY", "fill_and_submit", {"field": "name", "value": "rhY"}),
        ("fill and submit the email field with rhY@example.com", "fill_and_submit", {"field": "email", "value": "rhY@example.com"}),
    ]
    for phrase, tool, args in cases:
        r = route(phrase)
        assert r is not None and r.tool == tool, f"{phrase!r} -> {r}"
        assert r.args == args, f"{phrase!r} -> {r}"


def test_malformed_field_fill_phrases_stay_unrouted():
    # A named-field command without a value (or without a field name) routes nowhere:
    # the fill tools require both field and value.
    for phrase in (
        "fill the name field with",
        "set the email field to",
        "fill the name field",
        "fill field with rhY",
    ):
        assert route(phrase) is None, f"{phrase!r} routed unexpectedly"


def test_field_fill_tools_are_registered_routed_and_risked():
    registry = default_registry()
    names = registry.names()
    for name in ("fill_field", "fill_and_submit"):
        assert name in names, f"{name} is not registered"
        assert name in ROUTED_TOOLS, f"{name} is not in ROUTED_TOOLS"
        assert int(registry.get(name).risk) == int(RiskLevel.REVERSIBLE)


def test_form_and_neighbouring_phrases_keep_their_current_main_routes():
    cases = [
        ("fill the form", "form_fill", {}),
        ("fill in this form", "form_fill", {}),
        ("read the form", "form_read", {}),
        ("submit the form", "form_submit", {"confirm": ""}),
        ("yes, submit the form", "form_submit", {"confirm": "yes"}),
        ("fill and submit the form", None, None),
        ("type rhY into the name field", "type_text", {"text": "rhY into the name field"}),
        ("read the page", "read_page", {}),
        ("go back", "go_back", {}),
        ("search the web for cat cafes", "web_search", {"query": "cat cafes"}),
        ("download the iso", "download_iso", {"arch": "amd64"}),
    ]
    for phrase, tool, args in cases:
        r = route(phrase)
        if tool is None:
            assert r is None, f"{phrase!r} -> {r}"
            continue
        assert r is not None and r.tool == tool, f"{phrase!r} -> {r}"
        assert r.args == args, f"{phrase!r} -> {r}"