from voxa.agent.intents import ROUTED_TOOLS, route
from voxa.agent.tools import default_registry


def test_find_my_tracking_and_ticket_phrases_route_to_mail_find():
    cases = [
        ("find my tracking number", "tracking", None),
        ("find my parcel", "tracking", None),
        ("find my flight confirmation", "ticket", None),
        ("find my hotel booking from Expedia", "ticket", "expedia"),
    ]
    for phrase, kind, who in cases:
        r = route(phrase)
        assert r is not None and r.tool == "mail_find", f"{phrase!r} -> {r}"
        assert r.args["kind"] == kind, f"{phrase!r} -> {r}"
        spoken_who = (r.args.get("who") or "").lower()
        if who is None:
            assert not spoken_who, f"{phrase!r} -> {r}"
        else:
            assert who in spoken_who, f"{phrase!r} -> {r}"


def test_track_and_mail_phrases_keep_their_tools():
    cases = [
        ("track my package 12345", "track_package"),
        ("where is my order", "order_status"),
        ("summarise my latest email", "summarize_email"),
        ("read me the email from Sam", "mail_read"),
    ]
    for phrase, expected in cases:
        r = route(phrase)
        assert r is not None and r.tool == expected, f"{phrase!r} -> {r}"


def test_find_my_receipt_stays_unrouted():
    assert route("find my receipt") is None


def test_mail_find_is_registered_and_routed():
    registry = default_registry()
    assert "mail_find" in registry.names()
    assert int(registry.get("mail_find").risk) == 0
    assert "mail_find" in ROUTED_TOOLS