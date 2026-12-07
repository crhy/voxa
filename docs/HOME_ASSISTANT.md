# Home Assistant: device kinds and protocol

Voxa controls smart-home devices through **Home Assistant's own REST API**. This document
enumerates every device kind Voxa supports, the exact Home Assistant services each kind uses,
the wire protocol behind them, and the honest boundary of what is not supported. The tables here
are pinned by `tests/test_f618_home_device_kinds.py` (per-kind `home_status`, the service tables)
and `tests/test_homeassistant.py` (speech, protocol details, name matching).

## Vendor breadth: vendor support is Home Assistant integration support

Voxa never talks to a vendor directly. It speaks only Home Assistant's standard REST API: every
vendor device that has a Home Assistant integration appears as an entity in `GET /api/states`,
and every entity is controllable through the same `POST /api/services/<domain>/<service>` calls.
So the breadth of vendors Voxa supports equals the breadth of Home Assistant's integrations —
HomeKit bridges, Zigbee/Z-Wave hubs, Tasmota, MQTT, and whatever else the hub itself integrates —
with no per-vendor code in Voxa.

## Supported device kinds

The kind of a device is the domain part of its entity id (`light.kitchen` -> `light`). Each row
lists the tools that act on the kind and the exact Home Assistant service each action calls
(`domain_services` in `voxa/agent/homeassistant.py`, spoken verbs in `voxa/agent/tools/home.py`).

| Kind (domain) | Tool | Action | Home Assistant service | Spoken reply |
| --- | --- | --- | --- | --- |
| light | `home_turn` | on / off | `light/turn_on`, `light/turn_off` | "Turning … on/off." |
| light | `home_toggle` | toggle | `light/toggle` | "Toggling …." |
| light | `home_colour` | set colour | `light/turn_on` + `color_name` or `hs_color` | "Setting … to \<colour\>." |
| light | `home_set` | brightness | `light/set_brightness` + `brightness_pct` | "Setting … to N percent." |
| switch | `home_turn` | on / off | `switch/turn_on`, `switch/turn_off` | "Turning … on/off." |
| switch | `home_toggle` | toggle | `switch/toggle` | "Toggling …." |
| fan | `home_turn` | on / off | `fan/turn_on`, `fan/turn_off` | "Turning … on/off." |
| fan | `home_toggle` | toggle | `fan/toggle` | "Toggling …." |
| plug | `home_turn` | on / off | `plug/turn_on`, `plug/turn_off` | "Turning … on/off." |
| plug | `home_toggle` | toggle | `plug/toggle` | "Toggling …." |
| cover | `home_cover` | open / close | `cover/open_cover`, `cover/close_cover` | "Opening/Closing …." |
| cover | `home_cover` | toggle | the pair member its cached state does not already show | "Opening/Closing …." |
| cover | `home_turn` | on / off | `cover/open_cover` (on), `cover/close_cover` (off) | "Opening/Closing …." |
| cover | `home_toggle` | toggle | the pair member its cached state does not already show | "Opening/Closing …." |
| garage_door | `home_cover` | open / close | `garage_door/open_garage_door`, `garage_door/close_garage_door` | "Opening/Closing …." |
| garage_door | `home_cover` | toggle | the pair member its cached state does not already show | "Opening/Closing …." |
| garage_door | `home_turn` | on / off | `garage_door/open_garage_door` (on), `garage_door/close_garage_door` (off) | "Opening/Closing …." |
| garage_door | `home_toggle` | toggle | the pair member its cached state does not already show | "Opening/Closing …." |
| lock | `home_lock` | lock / unlock | `lock/lock`, `lock/unlock` | "Locking/Unlocking …." |
| lock | `home_lock` | toggle | the pair member its cached state does not already show | "Locking/Unlocking …." |
| lock | `home_turn` | on / off | `lock/lock` (on = locking), `lock/unlock` (off = unlocking) | "Locking/Unlocking …." |
| lock | `home_toggle` | toggle | the pair member its cached state does not already show | "Locking/Unlocking …." |
| scene | `home_scene` | run | `scene/turn_on` | "Running …." |
| climate | `home_set` | temperature | `climate/set_temperature` + `temperature` | "Setting … to \<value\>." |

Two kinds behave differently from the rest:

- **Covers and garage doors** have no single toggle service, so their toggle is the pair
  `open_cover`/`close_cover` (`open_garage_door`/`close_garage_door` for the `garage_door`
  domain — the stem follows the domain). `toggle_services` picks the one member the cached state
  does not already show; with no state to go on, both are called and the hub decides.
- **Locks** read "on" as locking and "off" as unlocking, so "turn the front door off" unlocks it.

Read-only, every kind:

- `home_status` answers any entity by name, whatever its domain: "\<name\> is \<state\>." with the
  entity id as the result detail. A missing state reads as "unknown".
- `home_devices` lists every entity Voxa can see, grouped by domain, capped at 12 spoken names.

## Protocol

Config lives in Preferences: the Home Assistant **URL** and a **long-lived access token**
(`home_assistant_url` / `home_assistant_token`). With either missing, every tool answers
"Home control isn't set up yet." before making a request. The client
(`voxa/agent/homeassistant.py`, `HomeAssistant(url, token, timeout=4.0)`) then speaks two REST
endpoints, both with an `Authorization: Bearer <token>` header:

- **Read** — `GET {base}/api/states`: the full state list, one dict per entity. Each entry becomes
  an `Entity(entity_id, name, domain, state)`; the domain is the part of the entity id before the
  first dot, a missing name falls back to the entity id, and a missing state reads as empty.
- **Write** — `POST {base}/api/services/<domain>/<service>`: JSON body `{"entity_id": …, …extra
  data}` (for example `brightness_pct`, `temperature`, `color_name`, `hs_color`).

Loopback URLs (`127.*`, `localhost`, `::1`) bypass any configured HTTP proxy, so a Home Assistant
on the same machine is never routed through one — the same proxy-free opener the Ollama client
uses. Every command fetches `/api/states` exactly once and reuses that list for the name match,
the nearest-match suggestions and the reply.

Spoken names are matched against entity names and ids: an exact friendly name or entity id wins,
then word containment ("living room" -> "Living Room Lamp"), then phonetic similarity of at least
0.82 ("kitchen lights" -> "Kitchen Light" / `light.kitchen`). A miss says what was not found and
names up to three devices that sound closest (similarity floor 0.5).

## The honest boundary

What Voxa does **not** do, from the code:

- `home_turn` only matches the turnable domains — `light`, `switch`, `fan`, `plug`, `cover`,
  `garage_door`, `lock`. A device in any other domain is not found by it.
- `home_cover` matches only `cover` and `garage_door`; `home_lock` only `lock`; `home_colour` only
  `light`; `home_set` only `light` (brightness) and `climate` (temperature); `home_scene` only
  `scene`.
- A device in a domain outside those lists is still visible: `home_status` and `home_devices` see
  it whatever its domain, and `home_toggle` acts on it through Home Assistant's generic
  `toggle`/`turn_on`/`turn_off` services (the fallback every other domain gets). Whether such a
  call works depends on the vendor's Home Assistant integration implementing that service —
  Voxa forwards it unchanged.