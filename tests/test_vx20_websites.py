"""vx20: opening websites by voice, and "summarize this website".

Pure router + tool tests (no GTK, no network): every spoken case from rhY's
barge.log/actions.jsonl is reproduced here as a fake, fixed, and pinned.
"""

from __future__ import annotations

from voxa.agent import intents
from voxa.agent.intents import ToolCall, route
from voxa.agent.tools import browser as browser_tools

# ---------------------------------------------------------------------------
# Whisper glues "open" onto the address it heard.
# ---------------------------------------------------------------------------


def test_glued_open_domain_opens_instead_of_chatting():
    assert route("openspacedlinux.com") == ToolCall("open_url", {"url": "spacedlinux.com"})
    assert route("Voxa openspacedlinux.com") == ToolCall("open_url", {"url": "spacedlinux.com"})
    assert route("Voxa opensupermox.me.") == ToolCall("open_url", {"url": "supermox.me"})
    assert route("opensupermox.me.") == ToolCall("open_url", {"url": "supermox.me"})


def test_spaces_between_open_and_domain_still_work():
    assert route("Open ThorntonTech.com.") == ToolCall("open_url", {"url": "ThorntonTech.com"})
    assert route("open supermox.me") == ToolCall("open_url", {"url": "supermox.me"})


def test_spoken_address_words_open_the_site_never_the_chat():
    # "Voxa, open, spaced, linux.com." and "Voxa open rhye music.com" opened before;
    # they still open, now through open_site so the domain can be recognised.
    assert route("Voxa, open, spaced, linux.com.") == ToolCall("open_site", {"name": "spaced linux com"})
    assert route("Voxa open rhye music.com") == ToolCall("open_site", {"name": "rhye music com"})
    assert route("open rhye music com") == ToolCall("open_site", {"name": "rhye music com"})


def test_open_the_app_and_go_to_me_tv_is_not_a_site():
    assert route("open the app and go to me tv") is None


# ---------------------------------------------------------------------------
# The spoken site name maps to a real domain that resolves or was just named.
# ---------------------------------------------------------------------------


def test_spoken_domain_prefers_a_domain_that_resolves(monkeypatch):
    monkeypatch.setattr(browser_tools, "RECENT_DOMAINS", [])

    def resolves(domain: str) -> bool:
        return domain == "rhymusic.com"

    monkeypatch.setattr(browser_tools, "domain_resolves", resolves)
    assert browser_tools.spoken_site_domain(["rhye", "music"], "com") == "rhymusic.com"


def test_spoken_domain_matches_a_domain_in_history(monkeypatch):
    monkeypatch.setattr(browser_tools, "RECENT_DOMAINS", ["rhymusic.com"])
    monkeypatch.setattr(browser_tools, "domain_resolves", lambda domain: False)
    assert browser_tools.spoken_site_domain(["rhye", "music"], "com") == "rhymusic.com"


def test_spoken_domain_falls_back_to_the_joined_address(monkeypatch):
    monkeypatch.setattr(browser_tools, "RECENT_DOMAINS", [])
    monkeypatch.setattr(browser_tools, "domain_resolves", lambda domain: False)
    assert browser_tools.spoken_site_domain(["rhye", "music"], "com") == "rhyemusic.com"


def test_open_site_opens_the_recognised_domain(monkeypatch):
    monkeypatch.setattr(browser_tools, "RECENT_DOMAINS", ["rhymusic.com"])
    monkeypatch.setattr(browser_tools, "domain_resolves", lambda domain: False)
    opened: list[tuple[str, str]] = []
    monkeypatch.setattr(
        browser_tools, "_open", lambda url, speech: opened.append((url, speech)) or "ok"
    )
    result = browser_tools.open_site({"name": "rhye music com"})
    assert opened == [("https://rhymusic.com", "Opening rhye music com.")]
    assert result == "ok"


def test_opened_sites_are_remembered(monkeypatch):
    monkeypatch.setattr(browser_tools, "RECENT_DOMAINS", [])
    browser_tools.remember_domain("https://rhymusic.com/about")
    assert browser_tools.RECENT_DOMAINS == ["rhymusic.com"]


# ---------------------------------------------------------------------------
# "Summarize this website" / "tell me about <site>": one fetch, one summary.
# ---------------------------------------------------------------------------


def test_summarize_the_website_routes_once_to_the_site_tool():
    assert route("summarize this website") == ToolCall("summarize_site", {"url": ""})
    assert route("tell me something about the website rhymusic.com") == ToolCall(
        "summarize_site", {"url": "rhymusic.com"}
    )
    assert route("tell me about the website rhymusic.com") == ToolCall(
        "summarize_site", {"url": "rhymusic.com"}
    )
    assert route("tell me about rhymusic.com") == ToolCall("summarize_site", {"url": "rhymusic.com"})


def test_other_summarize_requests_are_untouched():
    assert route("summarize that") == ToolCall("summarize_selection", {})
    assert route("summarize our conversation") == ToolCall("conversation_summary", {})
    assert route("tell me about my day") is None


def test_summarize_site_fetches_once_and_speaks_the_summary(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        browser_tools,
        "_default_fetch",
        lambda url: calls.append(url) or "<html><title>rhymusic.com at DuckDuckGo</title>rhymusic.com makes music.</html>",
    )
    monkeypatch.setattr(
        browser_tools, "ask_model",
        lambda messages: "It is the website of the music the user makes.",
    )
    result = browser_tools.summarize_site({"url": "rhymusic.com"})
    assert calls == ["https://rhymusic.com"]
    assert result.ok
    assert result.speech == "It is the website of the music the user makes."


def test_summarize_site_says_a_failed_fetch_once(monkeypatch):
    calls: list[str] = []

    def failing(url: str) -> str:
        calls.append(url)
        raise OSError("no route to host")

    monkeypatch.setattr(browser_tools, "_default_fetch", failing)
    monkeypatch.setattr(browser_tools, "ask_model", lambda messages: "unused")
    result = browser_tools.summarize_site({"url": "rhymusic.com"})
    assert not result.ok
    assert calls == ["https://rhymusic.com"]
    assert "couldn't reach" in result.speech


def test_summarize_this_website_uses_the_open_page(monkeypatch):
    monkeypatch.setattr(browser_tools, "_open_page_text", lambda: "A page about music.")
    monkeypatch.setattr(browser_tools, "ask_model", lambda messages: "It is about music.")
    result = browser_tools.summarize_site({"url": ""})
    assert result.ok and result.speech == "It is about music."


def test_summarize_this_website_without_an_open_page_asks_once(monkeypatch):
    monkeypatch.setattr(browser_tools, "_open_page_text", lambda: "")
    monkeypatch.setattr(browser_tools, "ask_model", lambda messages: "unused")
    result = browser_tools.summarize_site({"url": ""})
    assert not result.ok
    assert "Which website?" in result.speech


def test_summarize_site_is_routable_and_registered():
    assert "summarize_site" in intents.ROUTED_TOOLS
    from voxa.agent.tools import default_registry

    assert "summarize_site" in default_registry().names()
