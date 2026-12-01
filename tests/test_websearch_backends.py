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
