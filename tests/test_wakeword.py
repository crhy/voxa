"""The Voxa wake pipeline (issue #136): front end, network, dataset cuts, wake counting.

Tiny synthetic signals only: Piper synthesis and the bench corpus are faked, so nothing here
touches the network, a sound device or the real bench data. What is checked is what the wake
task asks for: the feature shape, the network's size budget, positive windows that really hold
the wake clip, adversarial/bench negatives labelled 0, the refractory wake counter, and the
ONNX export staying under the 5 MB budget.
"""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from tools.wakeword import dataset as ds
from tools.wakeword import features as ft
from tools.wakeword.eval import wake_times


def _tone(freq: float, seconds: float, sr: int = ft.SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_log_mel_shape_and_determinism() -> None:
    x = _tone(220.0, 1.0)
    m1 = ft.log_mel(x)
    m2 = ft.log_mel(x)
    assert m1.shape == (ft.N_FRAMES, ft.N_MELS)
    assert np.array_equal(m1, m2)
    assert np.all(np.isfinite(m1))


def test_stream_features_are_windowed_and_transposed() -> None:
    x = _tone(220.0, 3.0)
    f = ft.features_for_stream(x, hop_samples=8000)
    assert f.ndim == 3
    assert f.shape[1] == ft.N_MELS
    assert f.shape[2] == ft.N_FRAMES


def test_network_is_tiny_and_shapes_right() -> None:
    torch = pytest.importorskip("torch")

    from tools.wakeword.model import build_net, param_count

    net = build_net()
    out = net(torch.zeros(2, ft.N_MELS, ft.N_FRAMES))
    assert out.shape == (2, 1)
    assert param_count() < 200_000


def test_rir_tail_decays() -> None:
    rng = np.random.default_rng(0)
    rir = ds.make_rir(rng, 0.4)
    head = float(np.sum(np.square(rir[:1000])))
    tail = float(np.sum(np.square(rir[-1000:])))
    assert tail < head


def test_place_holds_a_positive_clip_inside_the_window() -> None:
    rng = np.random.default_rng(1)
    clip = _tone(300.0, 0.5)
    win = ds.place(rng, clip, 1)
    assert win.shape == (ft.WINDOW_SAMPLES,)
    assert float(np.max(np.abs(win))) > 0.1


def _fake_synth(text: str, voice_path: Path, length_scale: float = 1.0) -> np.ndarray:
    freq = 150.0 + 100.0 * (len(text) % 5)
    return _tone(freq, 0.4 + 0.05 * len(text))


def _write_mic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (_tone(200.0, 0.5) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ft.SR)
        w.writeframes(pcm.tobytes())


def test_bench_nonaddressed_filter_and_dataset_labels(tmp_path: Path, monkeypatch) -> None:
    bench = tmp_path / "bench"
    _write_mic(bench / "full" / "c0" / "mic.wav", "")
    (bench / "full" / "c0" / "truth.json").write_text(json.dumps({"user": {"text": "turn on the lights"}}))
    _write_mic(bench / "full" / "c1" / "mic.wav", "")
    (bench / "full" / "c1" / "truth.json").write_text(json.dumps({"playback": {"text": "Voxa, stop"}}))
    paths = ds._bench_nonaddressed(bench)
    assert [p.parent.name for p in paths] == ["c0"]

    monkeypatch.setattr(ds, "synth_clip", _fake_synth)
    for extra in ("BARE_FORMS", "ESPEAK_FORMS"):  # the forms under test only
        monkeypatch.setattr(ds, extra, ())
    monkeypatch.setattr("tools.wakeword.synthesize.download_voice", lambda name, dest: Path("/fake"))
    manifest = ds.build_dataset(
        tmp_path / "ds", seed=0, bench_root=bench, voice_dir=tmp_path / "voices", n_aug=1,
        forms=("Voxa",), adversarial=("vodka",), hard_confusables=(), general=("turn on the lights",), voices=("lessac",),
    )
    X = np.load(tmp_path / "ds" / "X.npy")
    y = np.load(tmp_path / "ds" / "y.npy")
    assert X.shape[1:] == (ft.N_MELS, ft.N_FRAMES)
    # positives: 1 voice x 1 form x SPEEDS(3) x n_aug(1) = 3. Negatives: 1 adversarial x
    # SPEEDS(3) + 1 general + 1 bench clip x 6 windows = 10, and the three sets cut from
    # running speech (4000 + 2000 + 3000).
    assert int(y.sum()) == manifest["n_positives"] == 3
    assert len(y) == 3 + 10 + 9000
    assert manifest["n_bench_clips"] == 1


def test_wake_times_respects_refractory() -> None:
    # hop = 0.25 s; window centre t = i*0.25 + 0.5. Three hot windows in a row -> one wake.
    probs = np.array([0.1, 0.9, 0.95, 0.8, 0.2, 0.2, 0.2, 0.9])
    times = wake_times(probs, 0.5)
    assert len(times) == 2
    assert times[1] - times[0] >= 1.0


def test_onnx_export_under_budget(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tools.wakeword.model import build_net, export_onnx

    net = build_net()
    path = export_onnx(net, tmp_path / "tiny.onnx")
    assert path.stat().st_size < 5_000_000


def test_sources_md_pins_every_voice() -> None:
    text = (Path(__file__).resolve().parents[1] / "tools" / "wakeword" / "SOURCES.md").read_text()
    from tools.wakeword.synthesize import VOICES

    for name in VOICES:
        assert name in text, f"voice {name} not pinned in SOURCES.md"
    hexes = re.findall(r"\b[0-9a-f]{64}\b", text)
    assert len(hexes) >= len(VOICES)