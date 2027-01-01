"""Train the Voxa wake model on CPU and export ONNX.

Usage (from the repo root, with the bench venv):
    /home/rhy/voxa-bench-venv/bin/python tools/wakeword/train.py \
        --data .voxa-bench/wakeword/dataset --out .voxa-bench/wakeword/voxa.onnx --epochs 25

The GPU belongs to the fleet's model server; this trains on CPU threads only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _train_torch(data_dir: Path, out: Path, epochs: int = 60, seed: int = 0, batch: int = 128,
                 lr: float = 1e-3) -> dict:
    torch.set_num_threads(min(16, torch.get_num_threads()))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X = np.load(data_dir / "X.npy")  # (N, 32, 97)
    y = np.load(data_dir / "y.npy").astype(np.float32)
    n = len(y)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    from tools.wakeword.model import build_net, export_onnx, param_count

    net = build_net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(X[tr_idx])
    yt = torch.from_numpy(y[tr_idx])
    xv = torch.from_numpy(X[val_idx])
    yv = torch.from_numpy(y[val_idx])

    t0 = time.time()
    best = (-1.0, 1.0, -1)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(tr_idx), generator=torch.Generator().manual_seed(seed + epoch))
        for i in range(0, len(tr_idx), batch):
            idx = order[i : i + batch]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx].unsqueeze(1))
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_logits = net(xv)[:, 0].numpy()
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        pos_mask = yv.numpy() > 0.5
        val_recall = float((val_probs[pos_mask] >= 0.5).mean()) if pos_mask.any() else 0.0
        val_fpr = float((val_probs[~pos_mask] >= 0.5).mean()) if (~pos_mask).any() else 1.0
        print(f"epoch {epoch + 1}/{epochs} val_recall {val_recall:.4f} val_fpr {val_fpr:.4f}", flush=True)
        if (val_recall, -val_fpr) > (best[0], best[1]):
            best = (val_recall, val_fpr, epoch)

    elapsed = time.time() - t0
    net.eval()
    path = export_onnx(net, out)
    size = path.stat().st_size
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    stats = {
        "epochs_run": epochs,
        "best_epoch": best[2] + 1,
        "best_val_recall": round(best[0], 4),
        "best_val_fpr": round(best[1], 4),
        "train_seconds": round(elapsed, 1),
        "params": param_count(),
        "onnx_bytes": size,
        "onnx_sha256": sha,
        "n_windows": n,
    }
    (out.parent / "train-stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stats = _train_torch(args.data, args.out, epochs=args.epochs, seed=args.seed, batch=args.batch, lr=args.lr)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())