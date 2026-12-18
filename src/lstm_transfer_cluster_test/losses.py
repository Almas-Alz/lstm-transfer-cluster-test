"""smooth_joint_nse_star_loss.

``smooth_joint_nse_star_loss`` is the reference function verbatim (Python loop over basin-id
strings; kept for tests and as documentation). ``NSEStarLoss`` computes exactly the same value
vectorized on integer basin indices, without host-device synchronisation:

    w_i  = 1 / (std_b(i) + eps)^2          (std from the train split; unknown basin -> median std)
    per_i = mean_h w_i * (yhat_ih - y_ih)^2
    loss = mean over basins present in the batch of (mean of per_i over that basin's windows)
"""
from __future__ import annotations

import numpy as np
import torch


def smooth_joint_nse_star_loss(yhat, y, basin_ids, basin_std, eps=0.1):
    if yhat.ndim == 1:
        yhat = yhat.unsqueeze(1)
        y = y.unsqueeze(1)
    fallback = float(np.median([v for v in basin_std.values() if np.isfinite(v)]))
    w = torch.tensor([1.0 / ((float(basin_std.get(b, fallback)) + eps) ** 2) for b in basin_ids],
                     device=yhat.device, dtype=yhat.dtype).unsqueeze(1)
    per = (w * (yhat - y) ** 2).mean(dim=1)
    groups = {}
    for i, b in enumerate(basin_ids):
        groups.setdefault(b, []).append(i)
    return torch.stack([per[idx].mean() for idx in groups.values()]).mean()


def basin_weights(basin_ids, basin_std: dict, eps: float) -> np.ndarray:
    """Per-basin weights 1/(std+eps)^2 in the order of ``basin_ids`` (dataset order)."""
    fallback = float(np.median([v for v in basin_std.values() if np.isfinite(v)]))
    return np.array([1.0 / ((float(basin_std.get(b, fallback)) + eps) ** 2) for b in basin_ids], np.float64)


class NSEStarLoss:
    """Vectorized ``smooth_joint_nse_star_loss`` for batches carrying integer basin indices."""

    def __init__(self, basin_ids, basin_std: dict, eps: float = 0.1, device="cpu"):
        self.basin_ids = list(basin_ids)
        self.eps = float(eps)
        self.w = torch.tensor(basin_weights(self.basin_ids, basin_std, eps), dtype=torch.float32, device=device)
        self.ar = torch.arange(len(self.basin_ids), device=device)

    def to(self, device):
        self.w = self.w.to(device)
        self.ar = self.ar.to(device)
        return self

    def __call__(self, yhat: torch.Tensor, y: torch.Tensor, basin_idx: torch.Tensor) -> torch.Tensor:
        yhat = yhat.float()
        y = y.float()
        if yhat.ndim == 1:
            yhat, y = yhat.unsqueeze(1), y.unsqueeze(1)
        w = self.w[basin_idx].unsqueeze(1)
        per = (w * (yhat - y) ** 2).mean(dim=1)
        # per-basin sums via a (batch x basins) membership matrix: deterministic (no atomics) and
        # without host-device sync (bincount/unique would sync every step)
        member = (basin_idx.unsqueeze(1) == self.ar.unsqueeze(0)).to(per.dtype)
        sums = per @ member
        cnt = member.sum(dim=0)
        present = (cnt > 0).to(per.dtype)
        return (sums / cnt.clamp(min=1.0)).sum() / present.sum()
