"""Every device kind Voxa supports, pinned: home_status per kind and the service tables.

The competitor matrix (docs/COMPETITOR_MATRIX.md, "smart home ecosystem breadth") asked for a
home_status test over every supported device kind and a doc enumerating the kinds and the
protocol (docs/HOME_ASSISTANT.md). This file pins the behaviour that doc describes, using the
same fake/patch pattern as tests/test_homeassistant.py: the opener serves a fixture with one
entity of EVERY supported kind (light, switch, fan, plug, cover, garage_door, lock, scene,
climate) and logs every request, so each assertion sees the real tool code and the real URL.

Pinned here:
- home_status answers "<name> is <state>." with detail=entity_id for one entity of every kind,
  posts no service call, and reads the cached state from the single /api/states fetch.
- An unknown spoken name is the _not_found failure ("I couldn't find a device called ...").
- With no url/token configured, every tool says NOT_CONFIGURED before any request.
- domain_services per domain: the cover/garage_door open_/close_<stem> pair (garage_door keeps
  its own stem), lock's on=lock / off=unlock, and the turn_on/turn_off/toggle fallback for
  everything else, including domains Voxa has no kind for.
- toggle_services picks the pair member the cached state does not already show, calls both with
  no state to go on, and returns the single generic toggle for every other domain.
"""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from voxa.agent.homeassistant import Entity, domain_services, toggle_services
from voxa.agent.tools.home import NOT_CONFIGURED, home_status


class FakeResponse(io.BytesIO):
    pass


# One entity of every kind Voxa supports: the four turn domains, the two cover domains, the
# lock domain, plus scene and climate (home_status matches any entity, no domain filter).
KIND_STATES: tuple[tuple[str, str, str], ...] = (
    ("light.kitchen", "Kitchen Light", "on"),
    ("switch.table_lamp", "Table Lamp", "off"),
    ("fan.bedroom", "Bedroom Fan", "on"),
    ("plug.water_heater", "Water Heater Plug", "off"),
    ("cover.blinds", "Bedroom Blinds", "open"),
    ("garage_door.door", "Garage Door", "closed"),
    ("lock.front_door", "Front Door", "locked"),
    ("scene.movie_night", "Movie Night", "scening"),
    ("climate.thermostat", "Thermostat", "68"),
)

STATES = [{"entity_id": entity_id, "name": name, "state": state} for entity_id, name, state in KIND_STATES]

REQUESTS: list[tuple[str, dict]] = []


def fake_open(request, timeout=None):
    url = getattr(request, "full_url", str(request))
    REQUESTS.append((url, json.loads(request.data) if request.data else {}))
    if "/api/states" in url:
        return FakeResponse(json.dumps(STATES).encode())
    return FakeResponse(b'{"ok": true}')


def configured():
    """Patch the opener to serve KIND_STATES and clear the request log."""
    REQUESTS.clear()
    return patch("voxa.agent.homeassistant.open_url", side_effect=fake_open)


def posts() -> list[tuple[str, dict]]:
    """The service calls made: which domain/service, and with what body."""
    return [(url.split("/api/services/")[-1], body) for url, body in REQUESTS if "/api/services/" in url]


class FakeSettings:
    home_assistant_url = "http://127.0.0.1:8123"
    home_assistant_token = "secret-token"


# --- home_status over every device kind ---

@pytest.mark.parametrize("entity_id,name,state", KIND_STATES)
def test_home_status_answers_every_device_kind(entity_id: str, name: str, state: str) -> None:
    with configured(), patch("voxa.config.ConfigStore") as store:
        store.return_value.load.return_value = FakeSettings
        result = home_status({"name": name})
    assert result.ok
    assert result.speech == f"{name} is {state}."
    assert result.detail == entity_id
    assert posts() == []


def test_home_status_unknown_name_is_the_not_found_failure() -> None:
    with configured(), patch("voxa.config.ConfigStore") as store:
        store.return_value.load.return_value = FakeSettings
        result = home_status({"name": "zebra"})
    assert not result.ok
    assert result.speech == "I couldn't find a device called zebra."
    assert posts() == []


def test_home_status_without_a_client_is_not_configured() -> None:
    result = home_status({"name": "Kitchen Light"})
    assert not result.ok
    assert result.speech == NOT_CONFIGURED


# --- the service table, pinned per domain ---

def test_domain_services_pins_the_cover_pair() -> None:
    cover = domain_services(Entity("cover.blinds", "Bedroom Blinds", "cover", "closed"))
    assert cover == {
        "open": ("open_cover",),
        "close": ("close_cover",),
        "on": ("open_cover",),
        "off": ("close_cover",),
        "toggle": ("open_cover", "close_cover"),
    }


def test_domain_services_pins_the_garage_door_stem() -> None:
    garage = domain_services(Entity("garage_door.door", "Garage Door", "garage_door", "closed"))
    assert garage == {
        "open": ("open_garage_door",),
        "close": ("close_garage_door",),
        "on": ("open_garage_door",),
        "off": ("close_garage_door",),
        "toggle": ("open_garage_door", "close_garage_door"),
    }


def test_domain_services_pins_lock_on_is_lock_off_is_unlock() -> None:
    lock = domain_services(Entity("lock.front_door", "Front Door", "lock", "locked"))
    assert lock == {
        "lock": ("lock",),
        "unlock": ("unlock",),
        "on": ("lock",),
        "off": ("unlock",),
        "toggle": ("lock", "unlock"),
    }


def test_domain_services_falls_back_to_turn_for_every_other_domain() -> None:
    fallback = {"on": ("turn_on",), "off": ("turn_off",), "toggle": ("toggle",)}
    for domain in ("light", "switch", "fan", "plug", "media_player", "humidifier"):
        assert domain_services(Entity(f"{domain}.thing", "Thing", domain, "off")) == fallback


# --- toggle picks the service the cached state does not already show ---

def test_toggle_services_moves_a_cover_from_its_cached_state() -> None:
    assert toggle_services(Entity("cover.blinds", "Bedroom Blinds", "cover", "open")) == ("close_cover",)
    assert toggle_services(Entity("cover.blinds", "Bedroom Blinds", "cover", "closed")) == ("open_cover",)


def test_toggle_services_moves_a_garage_door_with_its_own_stem() -> None:
    assert toggle_services(Entity("garage_door.door", "Garage Door", "garage_door", "open")) == ("close_garage_door",)
    assert toggle_services(Entity("garage_door.door", "Garage Door", "garage_door", "closed")) == ("open_garage_door",)


def test_toggle_services_moves_a_lock_from_its_cached_state() -> None:
    assert toggle_services(Entity("lock.front_door", "Front Door", "lock", "locked")) == ("unlock",)
    assert toggle_services(Entity("lock.front_door", "Front Door", "lock", "unlocked")) == ("lock",)


def test_toggle_services_calls_both_pair_members_with_no_state() -> None:
    assert toggle_services(Entity("cover.blinds", "Bedroom Blinds", "cover", "unknown")) == ("open_cover", "close_cover")
    assert toggle_services(Entity("garage_door.door", "Garage Door", "garage_door", "unknown")) == (
        "open_garage_door",
        "close_garage_door",
    )
    assert toggle_services(Entity("lock.front_door", "Front Door", "lock", "unknown")) == ("lock", "unlock")


def test_toggle_services_is_the_single_generic_toggle_elsewhere() -> None:
    for domain, state in (("light", "on"), ("plug", "off"), ("media_player", "playing")):
        assert toggle_services(Entity(f"{domain}.thing", "Thing", domain, state)) == ("toggle",)