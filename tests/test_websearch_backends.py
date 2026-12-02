from __future__ import annotations

import time
import urllib.error
from pathlib import Path

import pytest

from voxa import websearch

FIXTURES = Path(__file__).parent / "fixtures" / "websearch"
CLEAN_EMPTY = "<html><body><main></main></body></html>"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _routes(monkeypatch, bodies: dict[str, str | Exception]) -> list[str]:
    """Point websearch._fetch at saved pages (or exceptions) keyed by URL fragment."""
    monkeypatch.setattr(websearch, "_circuit_open", {})
    tried: list[str] = []

    def fake_fetch(request, timeout):
        tried.append(request.full_url)
        for needle, value in bodies.items():
            if needle in request.full_url:
                if isinstance(value, Exception):
                    raise value
                return value
        raise websearch.SearchFailure(f"no fixture for {request.full_url}")

    monkeypatch.setattr(websearch, "_fetch", fake_fetch)
    return tried


def test_anomaly_fixture_is_a_block_page_not_results() -> None:
    page = _fixture("ddg_anomaly.html")
    assert websearch.parse_results(page) == []
    assert websearch.is_blocked_page(page)


def test_ddg_html_results_fixture_parses() -> None:
    results = websearch.parse_results(_fixture("ddg_html_results.html"))
    assert results[0].title == "William Shakespeare - Wikipedia"
    assert results[0].url == "https://en.wikipedia.org/wiki/William_Shakespeare"
    assert "playwright" in results[0].snippet
    assert len(results) == 2


def test_ddg_lite_results_fixture_parses() -> None:
    results = websearch._parse_ddg_lite(_fixture("ddg_lite_results.html"))
    assert [r.title for r in results] == [
        "William Shakespeare - Wikipedia",
        "The Shakespeare authorship question",
    ]
    assert results[0].url == "https://en.wikipedia.org/wiki/William_Shakespeare"
    assert "playwright" in results[0].snippet


def test_brave_results_fixture_parses() -> None:
    results = websearch._parse_brave(_fixture("brave_results.html"))
    assert results[0].title == "William Shakespeare - Wikipedia"
    assert results[0].url == "https://en.wikipedia.org/wiki/William_Shakespeare"
    assert "playwright" in results[0].snippet
    assert len(results) == 2


def test_bing_results_fixture_parses_with_decoded_urls() -> None:
    results = websearch._parse_bing(_fixture("bing_results.html"))
    assert len(results) >= 2
    assert all(not r.url.startswith("https://www.bing.com/ck/") for r in results)
    assert all(r.title and r.snippet for r in results)
    assert "speedtest" in results[0].url.lower()


def test_ddg_anomaly_falls_back_to_lite(monkeypatch) -> None:
    _routes(monkeypatch, {"html.duckduckgo": _fixture("ddg_anomaly.html"), "lite.duckduckgo": _fixture("ddg_lite_results.html")})
    results, backend = websearch.search_with_backend("william shakespeare")
    assert backend == "duckduckgo-lite"
    assert results[0].title == "William Shakespeare - Wikipedia"


def test_brave_rate_limited_falls_through_to_bing(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "lite.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "search.brave": urllib.error.HTTPError("https://search.brave.com", 429, "Too Many", None, None),
            "bing.com": _fixture("bing_results.html"),
        },
    )
    results, backend = websearch.search_with_backend("speedtest")
    assert backend == "bing"
    assert "speedtest" in results[0].url.lower()


def test_wikipedia_backend_uses_opensearch_and_summary(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "lite.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "search.brave": websearch.SearchFailure("blocked/challenge page"),
            "bing.com": websearch.SearchFailure("blocked/challenge page"),
            "rest.php": _fixture("wikipedia_search.json"),
            "rest_v1/page/summary": _fixture("wikipedia_summary.json"),
        },
    )
    results, backend = websearch.search_with_backend("william shakespeare")
    assert backend == "wikipedia"
    assert results[0].title == "William Shakespeare"
    assert results[0].url == "https://en.wikipedia.org/wiki/William_Shakespeare"
    assert "Shakespeare" in results[0].snippet


def test_all_backends_failing_raises_not_found_nothing(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": _fixture("ddg_anomaly.html"),
            "lite.duckduckgo": _fixture("ddg_anomaly.html"),
            "search.brave": urllib.error.HTTPError("https://search.brave.com", 429, "Too Many", None, None),
            "bing.com": urllib.error.URLError("no network"),
            "rest.php": urllib.error.URLError("no network"),
        },
    )
    with pytest.raises(websearch.AllBackendsFailed):
        websearch.search("anything")
    fields = websearch.search_record_fields("anything", [], True)
    assert fields["detail"] == "web search failed"


def test_clean_empty_pages_record_found_nothing(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "duckduckgo": CLEAN_EMPTY,
            "search.brave": CLEAN_EMPTY,
            "bing.com": CLEAN_EMPTY,
            "rest.php": '{"pages": []}',
        },
    )
    results, backend = websearch.search_with_backend("xyzzy nothing query")
    assert results == [] and backend == ""
    assert websearch.search_record_fields("q", results, False)["detail"] == "web search found nothing"


def test_hanging_backends_are_skipped_on_later_searches(monkeypatch) -> None:
    monkeypatch.setattr(websearch, "_circuit_open", {})
    calls: list[str] = []

    def fake_fetch(request, timeout):
        url = request.full_url
        calls.append(url)
        if "duckduckgo" in url:
            raise TimeoutError("hang")
        if "rest.php" in url:
            return _fixture("wikipedia_search.json")
        if "rest_v1/page/summary" in url:
            return _fixture("wikipedia_summary.json")
        raise websearch.SearchFailure(f"unrouted {url}")

    monkeypatch.setattr(websearch, "_fetch", fake_fetch)
    results, backend = websearch.search_with_backend("william shakespeare")
    assert backend == "wikipedia" and results[0].title == "William Shakespeare"
    assert sum("duckduckgo" in url for url in calls) == 2
    calls.clear()
    websearch.search("william shakespeare")
    assert not [url for url in calls if "duckduckgo" in url]


def test_search_budget_stops_at_four_seconds(monkeypatch) -> None:
    def slow_fetch(request, timeout):
        time.sleep(timeout)
        raise TimeoutError("hang")

    monkeypatch.setattr(websearch, "_fetch", slow_fetch)
    started = time.monotonic()
    with pytest.raises(websearch.AllBackendsFailed):
        websearch.search("hang test")
    elapsed = time.monotonic() - started
    assert elapsed <= websearch.TOTAL_BUDGET_SECONDS + 0.5


def test_saved_block_pages_are_recognised_as_block_pages() -> None:
    for name in ("ddg_anomaly.html", "ddg_lite_anomaly.html", "brave_429.html", "mojeek_captcha.html", "startpage_challenge.html"):
        page = _fixture(name)
        assert websearch.parse_results(page) == []
        assert websearch.is_blocked_page(page), name


def test_ddg_html_post_fixture_has_real_results() -> None:
    results = websearch.parse_results(_fixture("ddg_post_results.html"))
    assert "Devuan" in results[0].title
    assert results[0].url == "https://www.spacedlinux.com/"


def test_bing_serp_fixture_decodes_ck_links_whose_base64_holds_padding() -> None:
    results = websearch._parse_bing(_fixture("bing_serp.html"))
    assert len(results) == 3
    assert all(not r.url.startswith("https://www.bing.com/ck/") for r in results)
    assert results[0].url == "https://en.wikipedia.org/wiki/Spaced"
    assert "youtube.com" in results[2].url
    assert "list=" in results[2].url


def test_ddg_html_uses_the_browser_user_agent_not_voxa(monkeypatch) -> None:
    seen: list[urllib.request.Request] = []

    def fake_fetch(request, timeout):
        seen.append(request)
        return _fixture("ddg_post_results.html")

    monkeypatch.setattr(websearch, "_fetch", fake_fetch)
    websearch._search_ddg_html("spaced linux", 3.0, time.monotonic() + 3.0)
    agent = seen[0].get_header("User-agent")
    assert agent.startswith("Mozilla/5.0") and "Voxa" not in agent


def test_rate_limited_brave_is_skipped_for_minutes(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "lite.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "search.brave": websearch.SearchFailure("HTTP 429"),
            "bing.com": websearch.SearchFailure("blocked/challenge page"),
        },
    )
    try:
        websearch.search_with_backend("speedtest")
    except websearch.AllBackendsFailed:
        pass
    assert websearch._circuit_open.get("brave", 0.0) > time.monotonic()


def test_direct_weather_answer_carries_a_temperature(monkeypatch) -> None:
    _routes(monkeypatch, {"wttr.in": _fixture("wttr_paris.json")})
    results, backend = websearch.search_with_backend("weather in Paris today")
    assert backend == "wttr.in"
    assert "Paris" in results[0].title
    assert "°C" in results[0].snippet and "°F" in results[0].snippet


def test_direct_crypto_price_carries_usd_number(monkeypatch) -> None:
    _routes(monkeypatch, {"coingecko.com": _fixture("coingecko_price.json")})
    results, backend = websearch.search_with_backend("what is the current valuation of Ethereum")
    assert backend == "coingecko"
    assert "Ethereum" in results[0].title
    assert "$1,711.15" in results[0].snippet


def test_direct_time_answer_uses_the_local_clock() -> None:
    results, backend = websearch.search_with_backend("what is today's date")
    assert backend == "clock"
    assert str(time.localtime().tm_year) in results[0].snippet


def test_relevance_needs_every_key_word_of_the_question() -> None:
    wrong = websearch.SearchResult("Linux", "https://en.wikipedia.org/wiki/Linux", "Linux is a family of open source operating systems.")
    right = websearch.SearchResult("Spaced Linux — Devuan Desktop", "https://www.spacedlinux.com/", "Spaced Linux is a polished desktop built on Devuan.")
    assert not websearch.is_relevant("what is Spaced Linux based on", wrong)
    assert websearch.is_relevant("what is Spaced Linux based on", right)
    mongol = websearch.SearchResult("Mongolia during World War II", "https://en.wikipedia.org/wiki/Mongolia_during_World_War_II", "Mongolia was the site of fighting in World War II.")
    assert websearch.is_relevant("how many Mongolians died in World War II", mongol)


def test_wikipedia_liquid_page_never_becomes_the_answer(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "lite.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "search.brave": websearch.SearchFailure("blocked/challenge page"),
            "bing.com": websearch.SearchFailure("blocked/challenge page"),
            "rest.php": '{"pages": [{"title": "Linux", "description": "operating system kernel"}]}',
            "w/api.php": websearch.SearchFailure("no"),
        },
    )
    results, backend = websearch.search_with_backend("what is Spaced Linux based on")
    assert results == [] and backend == ""


def test_how_many_never_becomes_the_word_many_in_the_query() -> None:
    assert websearch.search_query_for("how many Mongolians died in World War II") == "Mongolians died in World War II"
    assert "many" not in websearch._wiki_query("how many Mongolians died in World War II")
    assert websearch._wiki_query("how many Mongolians died in World War II").startswith("Mongolians")


def test_wikipedia_fulltext_finds_the_right_page_when_opensearch_is_off_topic(monkeypatch) -> None:
    _routes(
        monkeypatch,
        {
            "html.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "lite.duckduckgo": websearch.SearchFailure("blocked/challenge page"),
            "bing.com": websearch.SearchFailure("blocked/challenge page"),
            "search.brave": websearch.SearchFailure("blocked/challenge page"),
            "rest.php": '{"pages": [{"title": "World War II", "description": "Global conflict from 1939 to 1945"}]}',
            "w/api.php": _fixture("wikipedia_fulltext_mongolians.json"),
            "page/summary/World": '{"extract": "Global conflict from 1939 to 1945", "title": "World War II"}',
            "page/summary/Mongolia": _fixture("wikipedia_summary_mongolia.json"),
        },
    )
    results, backend = websearch.search_with_backend("how many Mongolians died in World War II")
    assert backend == "wikipedia-fulltext"
    assert results[0].title == "Mongolia in World War II"
    assert "Mongolian" in results[0].snippet
