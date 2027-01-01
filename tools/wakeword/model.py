"""The wake network: an openWakeWord-style tiny CNN on log-mel, trained with torch, exported to ONNX.

Input (batch, 32 mel bins, 97 frames of 1 s); output one sigmoid probability that the window
contains the wake word. ~120k parameters, a few hundred KB as ONNX - the 4 GB plan's wake stage
must stay under 5 MB and under 2 % of one core (docs/dev/hearing-speaking-plan-4gb.md row 1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import N_FRAMES, N_MELS

# Two max-pool stages of kernel 2: 97 -> 48 -> 24 frames.
_T_AFTER_POOL = ((N_FRAMES - 2) // 2 + 1 - 2) // 2 + 1


def build_net():
    import torch
    from torch import nn

    class WakeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(N_MELS, 48, kernel_size=5, padding=2)
            self.bn1 = nn.BatchNorm1d(48)
            self.conv2 = nn.Conv1d(48, 96, kernel_size=5, padding=2)
            self.bn2 = nn.BatchNorm1d(96)
            self.conv3 = nn.Conv1d(96, 128, kernel_size=5, padding=2)
            self.bn3 = nn.BatchNorm1d(128)
            self.fc1 = nn.Linear(128 * _T_AFTER_POOL, 128)
            self.fc2 = nn.Linear(128, 1)

        def forward(self, x) -> torch.Tensor:
            import torch.nn.functional as F

            x = F.max_pool1d(F.relu(self.bn1(self.conv1(x))), kernel_size=2)
            x = F.max_pool1d(F.relu(self.bn2(self.conv2(x))), kernel_size=2)
            x = F.relu(self.bn3(self.conv3(x)))
            x = x.flatten(1)
            return self.fc2(F.relu(self.fc1(x)))

    return WakeNet()


def param_count() -> int:
    net = build_net()
    return sum(p.numel() for p in net.parameters())


def export_onnx(net, path: Path) -> Path:
    """Export to ONNX (opset 17, dynamic batch) and verify onnxruntime reproduces torch's logits."""
    import onnxruntime as ort
    import torch

    net.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(2, N_MELS, N_FRAMES)
    torch.onnx.export(
        net,
        dummy,
        str(path),
        input_names=["mel"],
        output_names=["logit"],
        dynamic_axes={"mel": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
    )
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((3, N_MELS, N_FRAMES)).astype(np.float32)
    ort_out = sess.run(None, {"mel": x})[0]
    with torch.no_grad():
        torch_out = net(torch.from_numpy(x)).numpy()
    diff = float(np.max(np.abs(ort_out - torch_out)))
    if diff > 1e-4:
        raise RuntimeError(f"ONNX export diverges from torch by {diff:.2e}")
    # torch's exporter writes large weights to an external .onnx.data; fold them back into the
    # single .onnx so the shipped model is one file.
    import onnx

    model = onnx.load(str(path))
    onnx.save(model, str(path))
    return path