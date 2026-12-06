#!/usr/bin/env python3
"""vx29 (crhy/voxa#140): does the silent High face move, and do its seams jump?

Starts this repository's face server on the graphics card named by ``--gpu`` (never the busy
one), asks it for the loopable idle clip exactly the way the app does, and measures the frames
that come back:

* the mean per-frame pixel change inside the face region - above 0 means the silent face is
  alive rather than frozen on the last neural frame of the reply;
* the loop seam (the last frame back to the first) against the ordinary frame-to-frame change -
  a seam larger than any ordinary step is a visible jump every time the loop wraps;
* the GPU the one-off render costs, and the GPU left while the clip is replayed.  Pre-rendering
  is the point: replaying the finished JPEGs costs the card nothing at all.

``--fake`` skips the model and measures the wiring only (every frame is then the still
portrait, so the motion numbers are 0 by construction).  ``--strip PATH`` writes a film strip of
the measured frames; that PNG is the committed evidence for the issue.

    CUDA_VISIBLE_DEVICES=1 /Voxa/.venv/bin/python3 tools/idle_motion_probe.py
"""

from __future__ import annotations

import argparse
import io
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat  # noqa: E402

from voxa.ui.live_face import LiveFaceClient  # noqa: E402

#: The installed face server bundle: its portraits, its Ditto checkout and its own Python.
FACE_HOME = Path(os.environ.get("VOXA_FACE_HOME") or Path.home() / ".local" / "share" / "voxa" / "face-server")
SERVER = REPO / "face-server" / "face_server.py"
#: The face region the pixel change is measured in, as fractions of the frame.  The head fills
#: most of a portrait crop; the border is shoulders and background, which must not dilute the
#: number with motion the user never sees.
FACE_BOX = (0.18, 0.06, 0.82, 0.94)
#: The server pays for CUDA start-up and a warm-up sentence before it binds its socket.
START_SECONDS = 300.0


def _free_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _gpu_index(name: str) -> int:
    return int(name) if str(name).isdigit() else 0


def _gpu_util(index: int) -> int:
    """This card's utilization %, or -1 when nvidia-smi is not there to ask."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", str(index)],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return int(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return -1


class GpuSampler:
    """Samples one card's utilization in the background, so the render can be costed."""

    def __init__(self, index: int):
        self.index = index
        self.samples: list[tuple[float, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            util = _gpu_util(self.index)
            if util >= 0:
                self.samples.append((time.monotonic(), util))
            self._stop.wait(0.4)

    def between(self, started: float, ended: float) -> tuple[int, float]:
        """(peak %, mean %) over the samples taken inside a wall-clock window."""
        window = [util for at, util in self.samples if started <= at <= ended]
        if not window:
            return 0, 0.0
        return max(window), sum(window) / len(window)

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def _start_server(port: int, steps: int, max_fps: float, gpu: str, fake: bool) -> tuple[list, Path]:
    """This repository's face server, plus the loopback relay the client connects through."""
    if not SERVER.exists():
        raise SystemExit(f"no face server at {SERVER}")
    if not FACE_HOME.is_dir():
        raise SystemExit(f"no installed face server bundle at {FACE_HOME}; set VOXA_FACE_HOME")
    python = FACE_HOME / "python" / "bin" / "python3"
    if not python.exists():
        python = Path(sys.executable)
    sock = FACE_HOME / "out" / f"vx29-probe-{os.getpid()}.sock"
    sock.parent.mkdir(parents=True, exist_ok=True)
    sock.unlink(missing_ok=True)
    command = [str(python), str(SERVER), str(sock), "--steps", str(steps), "--max-fps", str(max_fps)]
    if fake:
        command.append("--fake")
    env = dict(os.environ, VOXA_FACE_HOME=str(FACE_HOME), CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONDONTWRITEBYTECODE="1")
    server = subprocess.Popen(command, cwd=FACE_HOME / "ditto-talkinghead", env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    relay = subprocess.Popen([str(python), str(FACE_HOME / "face_relay.py"), str(sock), str(port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return [server, relay], sock


def _wait_for_clip(client: LiveFaceClient, character: str, seconds: float):
    """Ask for the idle clip the way the app does, and wait for the pump to deliver it."""
    if not client.request_idle_clip(character):
        raise SystemExit("the face server refused the idle-clip request")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        clip = client.idle_clip()
        if clip is not None:
            return clip
        if not client.idle_inflight():
            raise SystemExit("the idle-clip job failed or was preempted")
        time.sleep(0.2)
    raise SystemExit(f"no idle clip after {seconds:.0f}s")


def _change(first: Image.Image, second: Image.Image, box: tuple) -> float:
    """Mean absolute pixel change between two frames inside the face region."""
    difference = ImageChops.difference(first.crop(box), second.crop(box))
    return sum(ImageStat.Stat(difference).mean) / 3.0


def _eye_box(box: tuple) -> tuple:
    """The band the eyelids live in: the middle half of the face, its upper third."""
    left, top, right, bottom = box
    return (left + (right - left) // 4, top + (bottom - top) // 6,
            right - (right - left) // 4, top + (bottom - top) // 3)


def _tiles(first: Image.Image, second: Image.Image, box: tuple, grid: int = 4) -> list[float]:
    """The same change per tile of the face region: which part of the face moves."""
    left, top, right, bottom = box
    step_x = (right - left) // grid
    step_y = (bottom - top) // grid
    return [
        _change(first, second, (left + column * step_x, top + row * step_y,
                                left + (column + 1) * step_x, top + (row + 1) * step_y))
        for row in range(grid)
        for column in range(grid)
    ]


def _decode(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


def _strip(path: Path, frames: list, picked: list, changes: list, seam: float, character: str) -> None:
    """A film strip of the measured frames: what the loop looks like, and where it moves."""
    cell, caption, columns = 176, 18, 4
    rows = max(1, (len(picked) + columns - 1) // columns)
    ordinary = changes[:-1]
    canvas = Image.new("RGB", (columns * cell, 34 + rows * (cell + caption)), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), f"vx29 idle clip - {character} - {len(frames)} frames - mean pixel change "
                      f"{sum(ordinary) / max(1, len(ordinary)):.2f} - loop seam {seam:.2f}",
              fill=(230, 232, 240), font=font)
    for slot, index in enumerate(picked):
        x = (slot % columns) * cell
        y = 34 + (slot // columns) * (cell + caption)
        canvas.paste(frames[index].resize((cell - 8, cell - 8)), (x + 4, y))
        if index == len(frames) - 1:
            mark = "seam"
        elif index == 0:
            mark = "loop start"
        else:
            mark = f"change {changes[index]:.2f}"
        draw.text((x + 4, y + cell - 6), f"frame {index}: {mark}", fill=(150, 160, 180), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="vx29 idle-motion probe (crhy/voxa#140)")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "1"),
                        help="the card to render on; never the busy one (default 1)")
    parser.add_argument("--character", default="grace", help="which portrait to animate")
    parser.add_argument("--steps", type=int, default=5, help="diffusion sampling steps")
    parser.add_argument("--max-fps", type=float, default=15.0, help="the render rate Voxa uses")
    parser.add_argument("--fake", action="store_true", help="no model: measure the wiring only")
    parser.add_argument("--dump", default="", help="write the rendered frames here for offline study")
    parser.add_argument("--strip", default=str(REPO / "docs" / "notes" / "vx29-idle.png"),
                        help="where to write the film-strip PNG")
    args = parser.parse_args()
    gpu = _gpu_index(args.gpu)

    port = _free_port()
    started = time.monotonic()
    processes, sock = _start_server(port, args.steps, args.max_fps, args.gpu, args.fake)
    client = LiveFaceClient(host="127.0.0.1", port=port, connect_timeout=2.0)
    try:
        while time.monotonic() - started < START_SECONDS:
            if client.available():
                break
            if processes[0].poll() is not None:
                raise SystemExit(f"the face server exited ({processes[0].returncode}); is {FACE_HOME} intact?")
            time.sleep(1.0)
        else:
            raise SystemExit(f"the face server did not come up within {START_SECONDS:.0f}s")
        print(f"face server up in {time.monotonic() - started:.1f}s, protocol {client.protocol_version()}")
        if client.protocol_version() < 6:
            raise SystemExit("this face server predates the idle clip (protocol 6)")

        with GpuSampler(gpu) as sampler:
            render_started = time.monotonic()
            clip = _wait_for_clip(client, args.character, START_SECONDS)
            render_peak, render_mean = sampler.between(render_started, time.monotonic())
        render_seconds = time.monotonic() - render_started

        frames = [_decode(jpeg) for jpeg in clip.frames]
        width, height = frames[0].size
        box = (int(FACE_BOX[0] * width), int(FACE_BOX[1] * height),
               int(FACE_BOX[2] * width), int(FACE_BOX[3] * height))
        changes = [_change(frames[i], frames[i + 1], box) for i in range(len(frames) - 1)]
        seam = _change(frames[-1], frames[0], box)
        ordinary = changes  # every rendered neighbour pair; the seam is measured separately
        mean = sum(ordinary) / len(ordinary)
        # A blink is ten frames of eyelid travel, so it never spikes the whole-face mean on
        # its own: measure the band the lids live in and flag the frames that stand out
        # against their own neighbourhood, which is where a blink actually shows.
        eye_box = _eye_box(box)
        eyelid = [_change(frames[i], frames[i + 1], eye_box) for i in range(len(frames) - 1)]
        blinks = []
        for index, value in enumerate(eyelid):
            around = sorted(eyelid[j] for j in range(max(0, index - 4), min(len(eyelid), index + 5))
                            if j != index)
            if value > 1.8 * around[len(around) // 2]:
                blinks.append(index)
        print(f"idle clip: {len(frames)} frames at {clip.fps:.0f} fps for character {clip.character!r}")
        print(f"  mean per-frame pixel change in the face region: {mean:.3f} (max {max(ordinary):.3f})")
        print(f"  loop seam, last frame back to the first:        {seam:.3f}")
        print(f"  blink onsets in the eyelid band:                {blinks} (the scheduled blinks)")
        loudest = sorted(range(len(changes)), key=lambda i: -changes[i])[:6]
        print(f"  loudest neighbour pairs:                        {[(i, round(changes[i], 2)) for i in loudest]}")
        tiles = min(10, len(changes))
        ordinary_tiles = [
            sum(_tiles(frames[i], frames[i + 1], box)[tile] for i in range(tiles)) / tiles
            for tile in range(16)
        ]
        print(f"  seam by tile (4x4 over the face):  {[round(v, 1) for v in _tiles(frames[-1], frames[0], box)]}")
        print(f"  ordinary by tile:                  {[round(v, 1) for v in ordinary_tiles]}")
        if args.dump:
            dump = Path(args.dump)
            dump.mkdir(parents=True, exist_ok=True)
            for index, jpeg in enumerate(clip.frames):
                (dump / f"frame-{index:03d}.jpg").write_bytes(jpeg)
            print(f"  the {len(frames)} frames are in {dump}")
        print(f"  one-off render: {render_seconds:.1f}s wall, GPU peak {render_peak}%, mean {render_mean:.0f}%"
              f" on card {args.gpu}")

        replay_started = time.monotonic()
        with GpuSampler(gpu) as replay:
            decoded = 0
            while time.monotonic() - replay_started < 3.0:  # what the renderer does while silent
                for jpeg in clip.frames:
                    _decode(jpeg)
                    decoded += 1
            replay_peak, replay_mean = replay.between(replay_started, time.monotonic())
        print(f"  replay, no GPU work: {decoded / 3.0:.0f} frames decoded per second, GPU peak "
              f"{replay_peak}%, mean {replay_mean:.0f}%")

        if args.fake:
            print("  --fake: every frame is the still portrait, so the motion numbers are 0 by design")
            return 0
        moving = mean > 0.0
        no_jump = seam <= max(ordinary)
        verdict = moving and no_jump and bool(blinks)
        print(f"  verdict: {'the silent face moves, blinks and loops without a jump' if verdict else 'CHECK THE NUMBERS ABOVE'}")
        if not blinks:
            print("  note: nothing stood out in the eyelid band, so this clip showed no blink")
        picked = sorted({0, len(frames) - 1, *blinks[:4],
                         *[round(i * (len(frames) - 1) / 9) for i in range(10)]})
        _strip(Path(args.strip), frames, picked, changes, seam, clip.character)
        print(f"  film strip written to {args.strip}")
        return 0 if verdict else 1
    finally:
        client.close()
        sock.unlink(missing_ok=True)
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())