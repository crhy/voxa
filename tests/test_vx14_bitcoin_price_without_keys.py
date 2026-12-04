"""vx14: "what is the price of Bitcoin" answers with no exchange account and no key.

Every test runs against a fake HTTP server (``voxa.agent.exchange.fetch_json``
patched), so no test opens a socket. What the task has to prove: USD default,
a currency the user names (GBP), the inverse ("pound in bitcoin"), the 3 s
timeout on every ticker call, the first source down falling back to the
second, every source down saying so plainly, and routing the inverse phrases.
"""

from __future__ import annotations

import urllib.error
from contextlib import contextmanager
from unittest.mock import patch

from voxa.agent import exchange
from voxa.agent.intents import ToolCall, route
from voxa.agent.tools.exchange import bitcoin_price
from voxa.config import Settings

KRAKEN_USD = {"result": {"XBTUSD": {"b": ["98450.00000000 - Bitcoin / USD - Daily"]}}}
KRAKEN_GBP = {"result": {"XBTGBP": {"b": ["98450.00000000 - Bitcoin / GBP - Daily"]}}}
COINBASE_SPOT = {"data": {"amount": "98450.00000000", "base": "BTC", "symbol": "USD"}}

KRAKEN_USD_URL = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"
KRAKEN_GBP_URL = "https://api.kraken.com/0/public/Ticker?pair=XBTGBP"
COINBASE_USD_URL = "https://api.coinbase.com/v2/prices/BTC-USD/spot"


class FakeServer:
    """Answers each known path, and refuses everything else like a down source."""

    def __init__(self, payloads: dict[str, dict]) -> None:
        self.payloads = payloads
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, request: dict) -> dict:
        self.calls.append((url, request))
        for path, payload in self.payloads.items():
            if path in url:
                return payload
        raise urllib.error.URLError(f"no server for {url}")

    @property
    def urls(self) -> list[str]:
        return [url for url, _ in self.calls]


@contextmanager
def fake_server(payloads: dict[str, dict]):
    server = FakeServer(payloads)
    with patch("voxa.agent.exchange.fetch_json", server):
        yield server


@contextmanager
def unconfigured():
    """Patch the settings store so nothing is set up - the vx14 target user."""
    with patch("voxa.config.ConfigStore") as store:
        store.return_value.load.return_value = Settings()
        yield


@contextmanager
def configured(name: str):
    settings = Settings(exchange_name=name, exchange_key="", exchange_secret="")
    with patch("voxa.config.ConfigStore") as store:
        store.return_value.load.return_value = settings
        yield


# --- the price with no account at all ---

def test_price_without_any_exchange_account() -> None:
    with fake_server({"/0/public/Ticker?pair=XBTUSD": KRAKEN_USD}) as server, unconfigured():
        result = bitcoin_price({"currency": ""})
    assert result.ok
    assert result.speech == "Bitcoin is 98,450 US dollars right now, according to Kraken."
    assert result.detail == KRAKEN_USD_URL
    assert server.urls == [KRAKEN_USD_URL]
    assert "exchange isn't set up" not in result.speech


def test_every_ticker_call_carries_a_three_second_timeout() -> None:
    with fake_server({"/0/public/Ticker?pair=XBTUSD": KRAKEN_USD}) as server, unconfigured():
        assert bitcoin_price({}).ok
    assert [request["timeout"] for _, request in server.calls] == [3.0]


def test_a_named_currency_prices_bitcoin_in_that_currency() -> None:
    with fake_server({"/0/public/Ticker?pair=XBTGBP": KRAKEN_GBP}) as server, unconfigured():
        result = bitcoin_price({"currency": "GBP"})
    assert result.ok
    assert result.speech == "Bitcoin is 98,450 British pounds right now, according to Kraken."
    assert server.urls == [KRAKEN_GBP_URL]


# --- the inverse: what one unit of a currency is worth in bitcoin ---

def test_inverse_pound_in_bitcoin() -> None:
    with fake_server({"/0/public/Ticker?pair=XBTGBP": KRAKEN_GBP}), unconfigured():
        result = bitcoin_price({"currency": "GBP", "inverse": "yes"})
    assert result.ok
    # One twelfth of a pound per 98,450 GBP per bitcoin, in significant digits.
    assert result.speech == (
        "One British pound is 0.00001016 bitcoin right now, according to Kraken."
    )


def test_router_inverse_bitcoin_phrases() -> None:
    assert route("what is the price of the British pound in bitcoin") == ToolCall(
        "bitcoin_price", {"currency": "GBP", "inverse": "yes"}
    )
    assert route("how much is a euro in bitcoin") == ToolCall(
        "bitcoin_price", {"currency": "EUR", "inverse": "yes"}
    )
    assert route("what's the pound worth in bitcoin") == ToolCall(
        "bitcoin_price", {"currency": "GBP", "inverse": "yes"}
    )
    # The normal direction still wins over the inverse ("bitcoin in euros").
    assert route("how much is bitcoin in euros") == ToolCall(
        "bitcoin_price", {"currency": "EUR"}
    )


# --- fallbacks and failure ---

def test_first_source_down_falls_back_to_the_second() -> None:
    with fake_server({"/v2/prices/BTC-USD/spot": COINBASE_SPOT}) as server, unconfigured():
        result = bitcoin_price({})
    assert result.ok
    assert result.speech == "Bitcoin is 98,450 US dollars right now, according to Coinbase."
    assert server.urls == [KRAKEN_USD_URL, COINBASE_USD_URL]


def test_every_source_down_says_so_plainly() -> None:
    with fake_server({}) as server, unconfigured():
        result = bitcoin_price({})
    assert not result.ok
    assert result.speech == exchange.OFFLINE_PRICE
    assert "preferences" not in result.speech.casefold()
    assert len(server.urls) == 3  # kraken, coinbase and bitstamp all asked


def test_a_configured_exchange_still_leads_the_walk() -> None:
    with fake_server({"/v2/prices/BTC-USD/spot": COINBASE_SPOT}) as server, configured("coinbase"):
        result = bitcoin_price({})
    assert result.ok
    assert result.speech == "Bitcoin is 98,450 US dollars right now, according to Coinbase."
    assert server.urls == [COINBASE_USD_URL]
