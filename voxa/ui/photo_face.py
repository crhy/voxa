"""Play a photoreal face pack (mouth frames + blink patches) in a GTK widget.

A face pack is a folder of JPEG mouth frames plus three eye-blink crops
(:mod:`voxa.ui.face_pack`).  Every frame of one pack shows the same portrait
with the head perfectly still, so a mouth frame can be swapped for another and
an eye patch pasted at ``eye_box`` with no alignment work.  This renderer draws
those frames as textures in one custom widget's snapshot (GPU-composited), with a
short cross-fade between mouth frames and a gentle head sway.
"""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from dataclasses import dataclass

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gsk", "4.0")
gi.require_version("Graphene", "1.0")
from gi.repository import Gdk, GLib, Graphene, Gsk, Gtk  # noqa: E402

from .avatars import default_avatar, get_avatar  # noqa: E402
from .face_motion import FaceMotion  # noqa: E402
from .face_pack import blink_patch, load_pack, mouth_target, pick_frame  # noqa: E402
from .phonemes import timeline, weights_at  # noqa: E402
from .state import AssistantState  # noqa: E402
from .visemes import blend, viseme_weights  # noqa: E402

MODES = ("live", "prerendered", "still")

MAX_OFFSET = 0.012
MAX_ROTATION = 1.2
CROSSFADE_MS = 60.0
CLIP_RADIUS = 18
MOTION_PERIOD = 300.0  # seconds after which the idle motion repeats; keeps FaceMotion cheap
OVERSCAN = 1.0  # no overscan: the frame is drawn exactly, as sharp as the still portrait
LIVE_TEXTURE_CACHE = 6  # sequential video only needs the current frame and a small rewind window
IDLE_TEXTURE_CACHE = 12  # the looped idle clip is replayed at its own rate, one frame ahead


def _now() -> float:
    return GLib.get_monotonic_time() / 1000000.0


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


@dataclass(frozen=True, slots=True)
class FaceFrame:
    base: str
    eye_patch: str | None
    eye_box: tuple[int, int, int, int]
    size: int
    offset: tuple[float, float]
    scale: float
    rotation: float


class FrameCache:
    """Decoded frames keyed by path, least-recently-used, pure Python apart from the loader."""

    def __init__(self, loader, capacity: int = 160):
        self._loader = loader
        self._capacity = max(1, int(capacity))
        self._items: OrderedDict[str, object] = OrderedDict()

    def get(self, path):
        key = str(path)
        items = self._items
        if key in items:
            items.move_to_end(key)
            return items[key]
        value = self._loader(path)
        items[key] = value
        while len(items) > self._capacity:
            items.popitem(last=False)
        return value

    def has(self, path) -> bool:
        return str(path) in self._items

    def clear(self) -> None:
        self._items.clear()


def compose(
    pack,
    mode: str,
    visemes: dict[str, float],
    blink: float,
    head: tuple[float, float, float],
    previous_index: int,
    portrait: str,
) -> tuple[FaceFrame, int]:
    """Decide what to draw this tick: a :class:`FaceFrame` plus the chosen mouth index."""
    # High/live frames are only available while the neural renderer is
    # processing speech.  Between utterances, keep showing the portrait that
    # seeds that renderer.  Falling back to the pre-rendered pack here can
    # display a different (and, after an asset refresh, stale) person.
    if mode in {"still", "live"} or pack is None:
        return (
            FaceFrame(
                base=str(portrait),
                eye_patch=None,
                eye_box=(0, 0, 0, 0),
                size=0,
                offset=(0.0, 0.0),
                scale=1.0,
                rotation=0.0,
            ),
            previous_index,
        )
    target = mouth_target(visemes, pack.rest)
    index = pick_frame(pack, target, previous_index)
    patch = blink_patch(pack, blink)
    # No whole-image motion: shifting a photo by fractions of a pixel makes it shimmer. The head stays still
    # (as in the clips the pack was cut from); blinks and the mouth carry the life. `head` is accepted so the
    # live renderer can use the same call.
    del head
    offset = (0.0, 0.0)
    rotation = 0.0
    return (
        FaceFrame(
            base=str(pack.directory / pack.mouth[index].file),
            eye_patch=(str(pack.directory / patch) if patch else None),
            eye_box=pack.eye_box,
            size=int(pack.size),
            offset=offset,
            scale=1.0,
            rotation=rotation,
        ),
        index,
    )


def fallback_mode(mode: str, speaking: bool) -> str:
    """Animate the matching face pack while live neural frames are unavailable."""
    return "prerendered" if mode == "live" and speaking else mode


class FaceCanvas(Gtk.Widget):
    """One square face: a base frame, the frame it is fading from, and an eye patch."""

    __gtype_name__ = "VoxaFaceCanvas"

    def __init__(self) -> None:
        super().__init__()
        self.base = None
        self.previous = None
        self.fade = 1.0
        self.patch = None
        self.eye_box = (0, 0, 0, 0)
        self.frame_size = 0
        self.offset = (0.0, 0.0)
        self.zoom = 1.0
        self.rotation = 0.0
        self.clip_radius = CLIP_RADIUS
        self.natural_size = 320
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_overflow(Gtk.Overflow.HIDDEN)

    def do_measure(self, orientation, for_size):
        return (min(120, self.natural_size), self.natural_size, -1, -1)

    def do_snapshot(self, snapshot) -> None:
        width, height = self.get_width(), self.get_height()
        if self.base is None or width <= 0 or height <= 0:
            return
        side = float(min(width, height))
        left, top = (width - side) / 2.0, (height - side) / 2.0
        clip = Gsk.RoundedRect()
        clip.init_from_rect(Graphene.Rect().init(left, top, side, side), self.clip_radius)
        snapshot.push_rounded_clip(clip)
        snapshot.save()
        centre = Graphene.Point().init(
            left + side / 2.0 + self.offset[0] * side, top + side / 2.0 + self.offset[1] * side
        )
        snapshot.translate(centre)
        snapshot.rotate(self.rotation)
        snapshot.scale(self.zoom * OVERSCAN, self.zoom * OVERSCAN)
        snapshot.translate(Graphene.Point().init(-side / 2.0, -side / 2.0))
        full = Graphene.Rect().init(0, 0, side, side)
        if self.previous is not None and self.fade < 1.0:
            snapshot.append_texture(self.previous, full)
            snapshot.push_opacity(self.fade)
            snapshot.append_texture(self.base, full)
            snapshot.pop()
        else:
            snapshot.append_texture(self.base, full)
        if self.patch is not None and self.frame_size:
            factor = side / self.frame_size
            x, y, w, h = self.eye_box
            snapshot.append_texture(
                self.patch, Graphene.Rect().init(x * factor, y * factor, w * factor, h * factor)
            )
        snapshot.restore()
        snapshot.pop()


class PhotoFaceRenderer:
    """Draws a face pack (or a still portrait) into a GTK widget."""

    def __init__(self, view=None):
        self._view = view
        self._mode = "prerendered"
        self._pack = None
        self._portrait = ""
        self._index = 0
        self._viseme: dict[str, float] = {}
        self._state = AssistantState.READY
        self._listening = False
        self._thinking = False
        self._speaking = False
        self._speaking_since: float | None = None
        self._raw_words: list[tuple[str, float, float]] = []
        self._word_timeline: list[tuple[float, float, str]] = []
        self._speech_clock = None
        self._audio_level = 0.0
        self._intensity = 0.0
        self._gaze = (0.0, 0.0)
        self._emotion = ""
        self._forced_viseme: dict[str, float] | None = None
        self._forced_blink: float | None = None
        self._face_motion = FaceMotion()
        self._cache = FrameCache(self._load_texture)
        self._tick_added = False
        self._last_redraw = 0.0
        self._fast_animation_until = 0.0
        self._crossfade_from: str | None = None
        self._crossfade_t0 = 0.0
        self._logged = False
        self._live_buffer = None
        self._live_textures: OrderedDict = OrderedDict()
        self._live_frame_key: str | None = None
        # Looped idle clip (protocol 6): replayed against the wall clock while silent, so an
        # idle High face keeps moving at zero GPU cost.  ``_idle_active`` marks the canvas as
        # showing an idle frame so the next live frame can crossfade out of it.
        self._idle_clip = None
        self._idle_textures: OrderedDict = OrderedDict()
        self._idle_frame_key: str | None = None
        self._idle_active = False
        self._idle_t0 = _now()

        self.widget = FaceCanvas()
        self.widget.add_css_class("voxa-photo-face")
        self._base_path: str | None = None
        self._drawn: tuple | None = None  # canvas state of the last redraw; unchanged ticks never redraw
        self._pending: deque = deque()
        self._motion_t0 = _now()
        self._ensure_render_tick()

    def _load_texture(self, path):
        return Gdk.Texture.new_from_filename(str(path))

    def _ensure_cached(self, path) -> bool:
        """True when the frame is decoded; otherwise put it at the front of the load queue."""
        if self._cache.has(path):
            return True
        if not self._pending or self._pending[0] != path:
            self._pending.appendleft(path)
        return False

    def _load_some(self, budget: float = 0.006) -> None:
        """Decode queued frames for a few milliseconds.

        Done from the tick itself, not from an idle callback: while a tick callback is installed the frame
        clock can keep the main loop busy enough that idle callbacks never get a turn.
        """
        deadline = _now() + budget
        while self._pending:
            path = self._pending.popleft()
            if not self._cache.has(path):
                try:
                    self._cache.get(path)
                except Exception as exc:  # a broken frame must not stop the others
                    if not self._logged:
                        self._logged = True
                        logging.warning("photo face frame %s failed: %s", path, exc)
            if _now() >= deadline:
                break

    def set_character(self, character_id: str | None) -> None:
        """Load the pack (may be None -> still portrait) and the portrait; reset the index."""
        avatar = get_avatar(character_id) if character_id else None
        if avatar is None:
            avatar = default_avatar()
        self._portrait = str(avatar.portrait_path)
        self._pack = (
            load_pack(character_id, portrait=avatar.portrait_path) if character_id else None
        )
        self._index = 0
        self._pending.clear()
        self._cache.clear()
        self._live_buffer = None
        self._live_textures.clear()
        self._live_frame_key = None
        self._idle_clip = None
        self._idle_textures.clear()
        self._idle_frame_key = None
        self._idle_active = False
        self._base_path = None
        self._queue_pack_frames()

    def _queue_pack_frames(self) -> None:
        """Queue pack textures only in the one mode that can display them."""
        if self._mode == "prerendered" and self._pack is not None:
            self._pending.extend(str(self._pack.directory / frame.file) for frame in self._pack.mouth)
            self._pending.extend(str(self._pack.directory / name) for name in self._pack.blink)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES or mode == self._mode:
            return
        self._mode = mode
        # A few lightweight callers construct the renderer without GTK state
        # when they only need to track the selected mode.
        if not hasattr(self, "_pending"):
            return
        self._pending.clear()
        self._cache.clear()
        self._base_path = None
        self._queue_pack_frames()

    def get_mode(self) -> str:
        return self._mode

    def set_live_frames(self, buffer) -> None:
        """Hand the renderer a :class:`voxa.ui.live_face.FrameBuffer` (or ``None``).

        With a buffer that already holds frames, live mode draws the server's
        JPEG frames. While speech frames are warming up it animates the matching
        face pack, then returns to the still portrait between utterances.
        """
        if buffer is self._live_buffer:
            return
        self._live_buffer = buffer
        # Frames are never reused across utterances. Release decoded textures
        # immediately instead of retaining a second video-sized cache.
        self._live_textures.clear()
        self._live_frame_key = None

    def set_idle_clip(self, clip) -> None:
        """Hand the renderer a loopable :class:`voxa.ui.live_face.IdleClip` (or ``None``).

        While silent in High mode the renderer replays these frames against its own wall
        clock, so an idle face keeps moving at zero GPU cost.  Setting a new clip (or None)
        restarts the loop from its first frame and drops the decoded textures of the old one.
        """
        if clip is self._idle_clip:
            return
        self._idle_clip = clip
        self._idle_textures.clear()
        self._idle_frame_key = None
        self._idle_active = False
        self._idle_t0 = _now()

    def set_state(self, state: AssistantState, detail: str = "") -> None:
        self._state = state

    def set_listening(self, active: bool) -> None:
        self._listening = bool(active)

    def set_thinking(self, active: bool) -> None:
        self._thinking = bool(active)

    def set_speaking(self, active: bool) -> None:
        self._speaking = bool(active)
        if active:
            self._speaking_since = _now()
            self._ensure_render_tick()
        else:
            self._speaking_since = None
            self._raw_words = []
            self._word_timeline = []

    def set_word_timeline(self, words: list[tuple[str, float, float]]) -> None:
        self._raw_words.extend(words)
        self._word_timeline = timeline(self._raw_words)

    def reset_word_timeline(self) -> None:
        """A new piece of speech starts: its word times count from zero again."""
        self._raw_words = []
        self._word_timeline = []

    def set_speech_clock(self, clock) -> None:
        self._speech_clock = clock

    def set_audio_level(self, level: float) -> None:
        self._audio_level = max(0.0, min(1.0, float(level)))

    def set_emotion(self, name: str) -> None:
        self._emotion = name

    def set_viseme(self, name: str) -> None:
        self._forced_viseme = {name: 1.0}

    def set_gaze_target(self, x: float, y: float) -> None:
        self._gaze = (float(x), float(y))

    def set_activity_intensity(self, value: float) -> None:
        self._intensity = max(0.0, min(1.0, float(value)))

    def queue_render(self) -> None:
        self.widget.queue_draw()

    def _ensure_render_tick(self) -> None:
        if self._tick_added:
            return
        self._tick_added = True
        # A plain timer, not a frame-clock tick callback: a tick callback keeps the frame clock running flat
        # out, which starves the rest of the window's idle work.
        self._was_parented = False
        self.widget.add_tick_callback(self._on_tick)

    def _speech_visemes(self) -> dict[str, float]:
        if self._speech_clock is not None:
            # The clock reads 0 until sound is actually playing and again after it ends: keep the mouth shut
            # then, instead of mouthing along while the voice is still being fetched.
            played = self._speech_clock()
            if played <= 0.0:
                return {}
            if self._word_timeline:
                return weights_at(self._word_timeline, played)
            return viseme_weights(played)
        return viseme_weights(_now() - self._speaking_since)

    def _on_tick(self, widget, *args):
        if self.widget.get_parent() is not None:
            self._was_parented = True
        elif self._was_parented:
            self._tick_added = False
            return GLib.SOURCE_REMOVE  # removed from the window: this renderer is finished
        try:
            self._load_some()
            now = _now()
            speaking = self._speaking_since is not None
            fading = self.widget.previous is not None and self.widget.fade < 1.0
            live = self._live_buffer if self._mode == "live" else None
            # The looped idle clip only plays while silent in High mode: while the neural
            # face is speaking its own frames own the canvas, and in every other mode the
            # face pack / still portrait does.
            idle = self._idle_clip if self._mode == "live" and not speaking else None
            # GTK can call a tick callback at 60/120 Hz. Do the animation work
            # only as often as it can produce a visible frame; live video is
            # generated at its negotiated rate and the pack animation tops out at 30 fps.
            active = speaking or bool(self._viseme) or fading or now < self._fast_animation_until
            if live is not None and speaking:
                fps = float(live.fps)
            elif idle is not None and len(idle) and not fading:
                fps = float(idle.fps)
            else:
                fps = 30.0 if active else 10.0
            interval = 1.0 / fps
            if now - self._last_redraw < interval:
                return GLib.SOURCE_CONTINUE
            self._last_redraw = now
            if speaking:
                self._viseme = blend(self._viseme, self._speech_visemes(), 0.45)
            elif self._viseme:
                self._viseme = blend(self._viseme, {}, 0.45)
            if self._forced_viseme:
                self._viseme = dict(self._forced_viseme)
            # FaceMotion rebuilds its blink schedule from time zero on every call, so its cost grows with the
            # time it is given. Feeding it the monotonic clock (seconds since boot) made every tick take longer
            # than a frame and froze the rest of the window. Use the renderer's own age, wrapped.
            pose = self._face_motion.pose(
                (now - self._motion_t0) % MOTION_PERIOD,
                speaking=self._speaking,
                listening=self._listening,
                energy=self._intensity,
            )
            blink = pose.morphs.get("eyeBlinkLeft", 0.0)
            if self._forced_blink is not None:
                blink = self._forced_blink
            if blink >= 0.01:
                # Idle faces are sampled at 10 fps, but once a blink begins,
                # render its short closing/opening motion at the full pack rate.
                self._fast_animation_until = now + 0.25
            if live is not None:
                seconds = self._speech_clock() if self._speech_clock is not None else (
                    _now() - self._speaking_since if self._speaking_since is not None else 0.0
                )
                if seconds > 0.0 and hasattr(live, "frame_with_index_at"):
                    index, jpeg = live.frame_with_index_at(seconds)
                else:
                    index = live.index_at(seconds) if seconds > 0.0 else None
                    jpeg = live.get(index) if index is not None else None
                if jpeg is not None:
                    key = f"live:{live.utterance_id}:{index}"
                    if key != self._live_frame_key:
                        self._draw_live(self._live_texture(key, jpeg))
                        self._live_frame_key = key
                    return GLib.SOURCE_CONTINUE
            if idle is not None and len(idle):
                if not self._idle_active and self._idle_frame_key is not None:
                    # The canvas went elsewhere (a reply) and the silence is back: restart the
                    # loop at its neutral seam, so the cross-fade in is seamless whatever the
                    # clip length and the last frame the reply left on screen.
                    self._idle_t0 = now
                    self._idle_frame_key = None
                # Replay the pre-rendered loop against the wall clock: the face keeps
                # moving while silent without any GPU work.  The seam is neutral at both
                # ends, so wrapping from the last frame to the first is invisible.
                index = int((now - self._idle_t0) * idle.fps) % len(idle)
                key = f"idle:{index}"
                if key != self._idle_frame_key:
                    self._draw_idle(self._idle_texture(key, idle.frames[index]))
                    self._idle_frame_key = key
                elif self.widget.previous is not None and self.widget.fade < 1.0:
                    # The cross-fade into the clip is still easing between frame changes:
                    # keep advancing it at the redraw rate so the entry stays smooth.
                    self.widget.fade = _clamp((now - self._crossfade_t0) * 1000.0 / CROSSFADE_MS, 0.0, 1.0)
                    if self.widget.fade >= 1.0:
                        self.widget.previous = None
                        self.widget.fade = 1.0
                    self.widget.queue_draw()
                return GLib.SOURCE_CONTINUE
            frame, self._index = compose(
                self._pack,
                fallback_mode(self._mode, speaking),
                self._viseme,
                blink,
                pose.head,
                self._index,
                self._portrait,
            )
            self._draw(frame)
        except Exception as exc:  # nothing may raise out of a tick callback
            if not self._logged:
                self._logged = True
                logging.warning("photo face tick failed (%s); falling back to still portrait", exc)
            self._draw_still()
        return GLib.SOURCE_CONTINUE

    def _draw(self, frame: FaceFrame) -> None:
        """Hand the frame to the canvas; a frame that is not decoded yet keeps the current one on screen."""
        canvas = self.widget
        now = _now()
        base = str(frame.base)
        if base != self._base_path and not self._ensure_cached(base):
            # High intentionally does not preload the full face pack: live video
            # normally supplies its frames and keeping another 120 decoded
            # textures wastes GPU memory.  Its animated fallback still needs the
            # frame chosen for *this* tick, though.  Decode that prioritised frame
            # now; otherwise the viseme can select a different uncached image on
            # every tick and the renderer perpetually chases the moving target.
            self._load_some()
        if base != self._base_path and self._cache.has(base):
            if canvas.base is not None:
                canvas.previous = canvas.base
                self._crossfade_t0 = now
            canvas.base = self._cache.get(base)
            self._base_path = base
        if canvas.previous is not None:
            canvas.fade = _clamp((now - self._crossfade_t0) * 1000.0 / CROSSFADE_MS, 0.0, 1.0)
            if canvas.fade >= 1.0:
                canvas.previous = None
        canvas.patch = None
        if frame.eye_patch is not None and self._ensure_cached(frame.eye_patch):
            canvas.patch = self._cache.get(frame.eye_patch)
        canvas.eye_box = frame.eye_box
        canvas.frame_size = frame.size
        canvas.offset = frame.offset
        canvas.zoom = frame.scale
        canvas.rotation = frame.rotation
        # Idle listening draws the same resting frame tick after tick: never
        # queue_draw when nothing about the canvas changed, so an idle face costs
        # no drawing at all. A running crossfade moves canvas.fade every tick,
        # so it keeps drawing until it finishes.
        state = (canvas.base, canvas.previous, canvas.patch, canvas.eye_box, canvas.frame_size,
                 canvas.offset, canvas.zoom, canvas.rotation, canvas.fade)
        if state != self._drawn:
            self._drawn = state
            canvas.queue_draw()

    def _draw_still(self) -> None:
        if not self._portrait:
            return
        try:
            canvas = self.widget
            canvas.base = self._cache.get(self._portrait)
            self._base_path = self._portrait
            canvas.previous = None
            canvas.patch = None
            canvas.offset = (0.0, 0.0)
            canvas.zoom = 1.0
            canvas.rotation = 0.0
            canvas.queue_draw()
            self._drawn = None
        except Exception:  # the portrait itself is unreadable: leave the canvas as it is
            pass

    def _live_texture(self, key: str, jpeg: bytes):
        """Return a Gdk.Texture for *jpeg*, with a small sequential-video LRU."""
        items = self._live_textures
        if key in items:
            items.move_to_end(key)
            return items[key]
        texture = Gdk.Texture.new_from_bytes(GLib.Bytes.new(jpeg))  # a plain bytes object is rejected
        items[key] = texture
        while len(items) > LIVE_TEXTURE_CACHE:
            items.popitem(last=False)
        return texture

    def _idle_texture(self, key: str, jpeg: bytes):
        """Return a Gdk.Texture for an idle-clip frame, with a small loop LRU."""
        items = self._idle_textures
        if key in items:
            items.move_to_end(key)
            return items[key]
        texture = Gdk.Texture.new_from_bytes(GLib.Bytes.new(jpeg))
        items[key] = texture
        while len(items) > IDLE_TEXTURE_CACHE:
            items.popitem(last=False)
        return texture

    def _draw_live(self, texture) -> None:
        """Draw a live JPEG frame directly (no eye patch).

        When the canvas was showing a looped idle frame, the switch into speech is
        cross-faded so the last idle pose eases into the first neural frame; otherwise
        (pack or still portrait underneath) the frame is swapped crisply, as before.
        """
        canvas = self.widget
        if self._idle_active and canvas.base is not None and canvas.previous is None:
            canvas.previous = canvas.base
            self._crossfade_t0 = _now()
        self._idle_active = False
        canvas.base = texture
        # The canvas no longer shows a pack frame: make the next pre-rendered draw put its frame back even if
        # it is the same resting frame as before, or the last neural frame would stay on screen after speech.
        self._base_path = None
        canvas.patch = None
        canvas.offset = (0.0, 0.0)
        canvas.zoom = 1.0
        canvas.rotation = 0.0
        if canvas.previous is not None:
            canvas.fade = _clamp((_now() - self._crossfade_t0) * 1000.0 / CROSSFADE_MS, 0.0, 1.0)
            if canvas.fade >= 1.0:
                canvas.previous = None
                canvas.fade = 1.0
        else:
            canvas.previous = None
            canvas.fade = 1.0
        canvas.queue_draw()
        self._drawn = None

    def _draw_idle(self, texture) -> None:
        """Draw one looped idle-clip frame.

        The first frame of a newly set clip cross-fades in from whatever was on screen
        (the still portrait), so the switch to motion is gentle; every later frame is
        swapped crisply because the clip is already a smooth animation.  Leaving idle is
        handled by :meth:`_draw_live`, which cross-fades out of the last idle frame.
        """
        canvas = self.widget
        now = _now()
        if not self._idle_active and canvas.base is not None:
            canvas.previous = canvas.base
            self._crossfade_t0 = now
        self._idle_active = True
        canvas.base = texture
        self._base_path = None
        canvas.patch = None
        canvas.offset = (0.0, 0.0)
        canvas.zoom = 1.0
        canvas.rotation = 0.0
        if canvas.previous is not None:
            canvas.fade = _clamp((now - self._crossfade_t0) * 1000.0 / CROSSFADE_MS, 0.0, 1.0)
            if canvas.fade >= 1.0:
                canvas.previous = None
                canvas.fade = 1.0
        else:
            canvas.fade = 1.0
        canvas.queue_draw()
        self._drawn = None
