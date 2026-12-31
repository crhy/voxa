"""Turn other apps' sound down the moment she hears her name, and back up after (crhy/voxa#72 item 6).

"Voxa, stop the music" has to be heard over the music. The canceller removes
what the speakers play from what she hears, but the louder the music the more
it costs (#72 bench); turning the music down as soon as the quick wake model
confirms her name leaves the rest of the request, her reply and a follow-up in
the clear, the way a phone assistant does.

What it touches, and what it never touches:
- only the volume of each OTHER application's playback stream (``pactl
  set-sink-input-volume``), never the system / sink volume and never a mute;
- never her own streams (her voice, chimes): a stream whose process is hers, or
  whose application name or Flatpak app id is Voxa's, is left alone;
- the original per-channel volumes are written to a state file BEFORE anything
  is changed, and put back on ``restore``; after a crash the next start restores
  them (``restore_leftover``), but only on a stream still at the ducked level -
  a volume the user changed in the meantime is theirs and stays.

Everything goes through an injectable ``runner`` (the ``pactl`` helper from
``echo``), so tests never touch the real sound system.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from .echo import _pactl

log = logging.getLogger(__name__)

__all__ = ["DUCK_FRACTION", "Ducked", "MusicDucker", "parse_streams"]

# Other apps play at this share of their own volume while she listens and answers.
DUCK_FRACTION = 0.3

_OWN_NAMES = ("voxa",)


@dataclass(frozen=True, slots=True)
class Stream:
    index: str
    volumes: tuple[int, ...]  # raw per-channel values (65536 = 100 %)
    app: str
    own: bool


@dataclass(frozen=True, slots=True)
class Ducked:
    index: str
    original: tuple[int, ...]
    ducked: tuple[int, ...]
    app: str


def _is_own(props: dict, own_pid: int) -> bool:
    if str(props.get("application.process.id", "")) == str(own_pid):
        return True
    for key in ("application.name", "application.id", "pipewire.access.portal.app_id", "application.process.binary"):
        value = str(props.get(key, "")).lower()
        if any(name in value for name in _OWN_NAMES):
            return True
    return False


def parse_streams(listing: str, own_pid: int) -> list[Stream]:
    """Playback streams from ``pactl -f json list sink-inputs``; corked (paused) ones are skipped."""
    try:
        items = json.loads(listing or "[]")
    except json.JSONDecodeError:
        return []
    streams: list[Stream] = []
    for item in items if isinstance(items, list) else []:
        if item.get("corked"):
            continue
        volume = item.get("volume") or {}
        values = tuple(int(ch.get("value", 0)) for ch in volume.values() if isinstance(ch, dict))
        if not values:
            continue
        props = item.get("properties") or {}
        streams.append(
            Stream(
                index=str(item.get("index", "")),
                volumes=values,
                app=str(props.get("application.name", "")) or "an app",
                own=_is_own(props, own_pid),
            )
        )
    return [s for s in streams if s.index.isdigit()]


class MusicDucker:
    """Duck every other app's playback on the wake word; restore it after."""

    def __init__(
        self,
        state_path: Path,
        *,
        runner=subprocess.run,
        own_pid: int | None = None,
        fraction: float = DUCK_FRACTION,
    ) -> None:
        self._state_path = Path(state_path)
        self._runner = runner
        self._own_pid = os.getpid() if own_pid is None else own_pid
        self._fraction = max(0.0, min(1.0, fraction))
        self._lock = threading.Lock()
        self._ducked: list[Ducked] = []

    @property
    def active(self) -> bool:
        with self._lock:
            return bool(self._ducked)

    def _streams(self) -> list[Stream]:
        code, out = _pactl("-f", "json", "list", "sink-inputs", runner=self._runner)
        return parse_streams(out, self._own_pid) if code == 0 else []

    def _set(self, index: str, values: tuple[int, ...]) -> bool:
        code, _ = _pactl("set-sink-input-volume", index, *(str(v) for v in values), runner=self._runner)
        return code == 0

    def _save(self, ducked: list[Ducked]) -> None:
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    [{"index": d.index, "original": d.original, "ducked": d.ducked, "app": d.app} for d in ducked]
                ),
                encoding="utf-8",
            )
            os.replace(tmp, self._state_path)
        except OSError as exc:
            log.warning("music duck: cannot write %s: %s", self._state_path, exc)

    def _forget(self) -> None:
        try:
            self._state_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("music duck: cannot remove %s: %s", self._state_path, exc)

    def duck(self) -> int:
        """Turn other apps down to ``fraction`` of their volume. Returns how many streams were ducked.

        Idempotent while ducked: a second wake word inside the same exchange changes nothing.
        """
        with self._lock:
            if self._ducked:
                return 0
            plan = [
                Ducked(s.index, s.volumes, tuple(int(v * self._fraction) for v in s.volumes), s.app)
                for s in self._streams()
                if not s.own and any(s.volumes)
            ]
            if not plan:
                return 0
            # The originals are on disk before the first volume changes: a crash mid-way restores them.
            self._save(plan)
            done = [d for d in plan if self._set(d.index, d.ducked)]
            self._ducked = done
            if not done:
                self._forget()
            return len(done)

    def restore(self) -> int:
        """Put every ducked stream back, unless the user changed its volume meanwhile."""
        with self._lock:
            ducked, self._ducked = self._ducked, []
            if not ducked:
                return 0
            restored = self._restore_list(ducked)
            self._forget()
            return restored

    def _restore_list(self, ducked: list[Ducked]) -> int:
        now = {s.index: s.volumes for s in self._streams()}
        restored = 0
        for d in ducked:
            current = now.get(d.index)
            if current is None:
                continue  # the stream ended
            if current != d.ducked:
                continue  # the user set a volume of their own while she was talking: theirs stays
            if self._set(d.index, d.original):
                restored += 1
        return restored

    def restore_leftover(self) -> int:
        """At start: undo a duck an earlier run left behind (it crashed or was killed while ducked)."""
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0
        except (OSError, json.JSONDecodeError):
            self._forget()
            return 0
        ducked = [
            Ducked(
                str(e["index"]),
                tuple(int(v) for v in e["original"]),
                tuple(int(v) for v in e["ducked"]),
                str(e.get("app", "")),
            )
            for e in data
            if isinstance(e, dict) and "index" in e and "original" in e and "ducked" in e
        ]
        with self._lock:
            restored = self._restore_list(ducked)
            self._forget()
        return restored
