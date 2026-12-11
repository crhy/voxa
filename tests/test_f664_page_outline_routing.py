from voxa.agent.intents import ROUTED_TOOLS, ToolCall, route
from voxa.agent.tools import default_registry


def test_page_outline_utterances_route():
    cases = [
        "outline this page",
        "outline the page",
        "list what's on this page",
        "list the buttons on this page",
    ]
    for phrase in cases:
        result = route(phrase)
        assert result == ToolCall("page_outline", {}), f"{phrase!r} -> {result}"


def test_browser_keeps_still_route_unchanged():
    keeps = [
        ("read the page", ToolCall("read_page", {})),
        ("summarize this page", ToolCall("summarize_site", {"url": ""})),
        ("go back", ToolCall("go_back", {})),
        ("search the web for cat cafes", ToolCall("web_search", {"query": "cat cafes"})),
    ]
    for phrase, expected in keeps:
        result = route(phrase)
        assert result == expected, f"{phrase!r} -> {result}"


def test_page_outline_is_registered_and_routed():
    names = set(default_registry().names())
    assert "page_outline" in names
    assert "page_outline" in ROUTED_TOOLS