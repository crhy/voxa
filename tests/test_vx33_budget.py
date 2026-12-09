"""vx33: the card budget sized from vx32's measured peaks, so the voice and the
small brain also run on the RTX 3050.

Measured on rhY's machine 2026-12-07 (docs/notes/voxa-3050-budget.md,
tools/gpu_budget_probe.py): High face 3844 MiB, Whisper turbo 2190 MiB, Maggie's
voice 628 MiB, the default small brain 737 MiB. The stale hand-rounded shares
(face 4.8, Whisper 2.4, voice 2.0 GB, install 4.0 GB) put the voice and the
brain on the processor although all four fit on the 8 GB card. Every reservation
and "min free" gate now reads hardware.py's MEASURED_VRAM_MIB table. No real card
is touched: every card is a fake entry.
"""

from __future__ import annotations

import re
from pathlib import Path

import voxa.hardware as hardware
from voxa.hardware import MEASURED_VRAM_MIB


def _card(index: int, name: str, total_gb: float, used_gb: float, util: float = 0.0) -> hardware.GpuDevice:
    return hardware.GpuDevice(
        index=index,
        vendor="nvidia",
        name=name,
        total_vram_gb=total_gb,
        used_vram_gb=used_gb,
        utilization_percent=util,
        device_id=f"nvidia:{index}",
    )


FULL_CARD = _card(0, "NVIDIA GeForce RTX 4070 Ti SUPER", 16.0, 15.7, 100.0)
# rhY's 3050 as the probe saw it: 8 GB with 13 MiB used.
RHY_CARD = _card(1, "NVIDIA GeForce RTX 3050 OEM", 8.0, 13 / 1024.0)
# The same card with 6 GB free: the voice and the brain fall back to the processor.
SIX_GB_FREE = _card(1, "NVIDIA GeForce RTX 3050 OEM", 8.0, 2.0)


def test_all_four_fit_on_the_measured_3050() -> None:
    """GPU 0 full, GPU 1 = 8 GB with 13 MiB used: face, Whisper, voice and brain all on card 1."""
    plan = hardware.plan_gpu_work("auto", [FULL_CARD, RHY_CARD], face_mode="live")
    assert plan.card is not None and plan.card.index == 1
    for part in (plan.face, plan.whisper, plan.voice, plan.brain):
        assert part is not None and part.index == 1
    assert plan.notes == ()


def test_voice_and_brain_fall_back_when_the_card_has_6_gb_free() -> None:
    """With 6 GB free the voice and the brain fall back to the processor in vx32's
    order (face and speech recognition first), and the status line says why."""
    plan = hardware.plan_gpu_work("auto", [FULL_CARD, SIX_GB_FREE], face_mode="live")
    assert plan.face is not None and plan.face.index == 1
    assert plan.whisper is not None and plan.whisper.index == 1
    assert plan.voice is None
    assert plan.brain is None
    assert any("runs on the processor" in note for note in plan.notes)
    status = hardware.gpu_plan_status(plan, face_running=True, voice_running=True)
    assert "High face and speech recognition on RTX 3050 OEM" in status
    assert "voice and the small brain on the processor" in status
    assert "needs about" in status


def test_the_measured_table_is_the_only_source() -> None:
    assert hardware.FACE_SERVER_VRAM_GB == hardware.measured_need_gb("face")
    assert hardware.WHISPER_VRAM_GB == hardware.measured_need_gb("whisper")
    assert hardware.VOICE_SERVER_VRAM_GB == hardware.measured_need_gb("voice")
    stale = re.compile(r"VRAM_GB = (4\.8|2\.4|2\.0)|CUDA_MIN_FREE_GB = 4\.0")
    repo = Path(__file__).resolve().parent.parent
    for name in ("voxa/hardware.py", "voxa/voiceinstall.py"):
        assert not stale.search((repo / name).read_text(encoding="utf-8")), f"stale share in {name}"


def test_every_gate_reads_the_table() -> None:
    from voxa import faceinstall, transcription, voiceinstall

    assert transcription.MIN_FREE_VRAM_GB == round(hardware.measured_need_gb("whisper", hardware.MEASURED_HEADROOM), 2)
    assert faceinstall.MIN_VRAM_GB == round(hardware.measured_need_gb("face", hardware.MEASURED_HEADROOM), 2)
    assert voiceinstall.CUDA_MIN_FREE_GB == round(hardware.measured_need_gb("voice", hardware.MEASURED_HEADROOM), 2)


def test_the_default_brain_is_the_measured_peak_and_a_bigger_one_uses_its_own_file() -> None:
    measured_bytes = MEASURED_VRAM_MIB["brain_0.8b"] * 1024 * 1024
    assert hardware.small_brain_need_bytes() == int(measured_bytes * hardware.MEASURED_HEADROOM)
    big = 4 * 1024**3
    assert hardware.small_brain_need_bytes(big) == int(big * hardware.MEASURED_HEADROOM)
    assert hardware.small_brain_need_bytes(big) > hardware.small_brain_need_bytes()