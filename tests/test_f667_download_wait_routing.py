from voxa.agent.intents import ROUTED_TOOLS, route
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import default_registry


def test_download_phrases_route_to_download_file():
    cases = [
        ("download the file report.pdf", "report.pdf"),
        ("download the invoice", "invoice"),
        ("download that link", "link"),
        ("download the document", "document"),
    ]
    for phrase, link in cases:
        r = route(phrase)
        assert r is not None and r.tool == "download_file", f"{phrase!r} -> {r}"
        assert link in r.args["link"], f"{phrase!r} -> {r}"


def test_wait_phrases_route_to_wait_for():
    cases = [
        ("wait until the page shows done", "done"),
        ("wait until the page shows order confirmed", "order confirmed"),
    ]
    for phrase, text in cases:
        r = route(phrase)
        assert r is not None and r.tool == "wait_for", f"{phrase!r} -> {r}"
        assert text in r.args["text"], f"{phrase!r} -> {r}"


def test_download_and_send_keep_their_tools():
    cases = [
        ("download the iso", "download_iso"),
        ("save the file", "file_dialog"),
        ("send the email", "send_gmail"),
    ]
    for phrase, expected in cases:
        r = route(phrase)
        assert r is not None and r.tool == expected, f"{phrase!r} -> {r}"


def test_wait_for_page_to_load_stays_unrouted():
    assert route("wait for the page to load") is None


def test_download_file_and_wait_for_are_registered_and_routed():
    registry = default_registry()
    names = set(registry.names())
    assert "download_file" in names
    assert "wait_for" in names
    assert registry.get("download_file").risk == RiskLevel.EXTERNAL_WRITE
    assert registry.get("wait_for").risk == RiskLevel.REVERSIBLE
    assert "download_file" in ROUTED_TOOLS
    assert "wait_for" in ROUTED_TOOLS