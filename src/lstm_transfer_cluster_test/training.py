"""Train / validate / predict / evaluate - the reference ``train_and_validate`` and
``train_and_validate_ft`` (same loss, Adam, grad-clip 1.0, val loss = mean of batch losses,
early stopping on val loss with patience, best weights restored), plus:

* a checkpoint after every epoch (model, optimizer, epoch, best val/epoch/weights, patience counter,
  history, RNG states) and exact resume from it;
* history mirrored to history.csv / history.json, epoch lines to train.log;
* optional bf16 autocast, MAX_STEPS_PER_EPOCH, DataLoader workers + pinned memory;
* an optional telemetry reporter (``report(...)`` is called, never blocks training).
"""
from __future__ import annotations

import logging
import math
import random
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .dataset import StreamflowDataset, make_loader
from .metrics import metrics_per_lead
from .runs import CHECKPOINT, HistoryWriter, atomic_torch_save
from .scaling import inverse_1col, invert_y_transform

log = logging.getLogger(__name__)


def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def resolve_device(setting: str = "auto") -> torch.device:
    if setting in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


def get_rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict):
    random.setstate(st["python"]); np.random.set_state(st["numpy"]); torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def epoch_seed(seed: int, epoch: int) -> int:
    return (int(seed) * 1_000_003 + int(epoch)) % (2 ** 63)


def autocast(device: torch.device, amp: str):
    enabled = (amp or "none").lower() == "bf16" and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def make_inverse(sY, y_transform):
    def inv(a):
        x = np.asarray(a, np.float64)
        if sY is not None:
            x = inverse_1col(sY, x.reshape(-1, 1)).reshape(a.shape)
        return invert_y_transform(x, y_transform)
    return inv


def nse_per_basin(obs: np.ndarray, sim: np.ndarray, bidx: np.ndarray, n_basins: int) -> np.ndarray:
    """NSE per basin averaged over leads (vectorised; same formula as ``nse_metric``)."""
    out = np.full((n_basins, obs.shape[1]), np.nan)
    for h in range(obs.shape[1]):
        o, s = obs[:, h], sim[:, h]
        m = np.isfinite(o) & np.isfinite(s)
        o, s, b = o[m], s[m], bidx[m]
        n = np.bincount(b, minlength=n_basins).astype(np.float64)
        so = np.bincount(b, o, n_basins)
        so2 = np.bincount(b, o * o, n_basins)
        sse = np.bincount(b, (o - s) ** 2, n_basins)
        with np.errstate(divide="ignore", invalid="ignore"):
            sst = so2 - so * so / n
            out[:, h] = np.where((n >= 2) & (sst > 0), 1 - sse / sst, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # basins without val windows -> NaN
        return np.nanmean(out, axis=1)


# --------------------------------------------------------------------------- fit
def fit(model, optimizer, train_ds: StreamflowDataset, val_ds: StreamflowDataset, loss_fn, *,
        epochs: int, patience: int, batch: int, seed: int, device: torch.device, run_dir=None,
        resume: bool = False, max_steps_per_epoch: int | None = None, max_val_steps: int | None = None,
        amp: str = "none", num_workers: int = 0, grad_clip: float = 1.0, reporter=None,
        y_inverse=None, desc: str = "", log_every: int = 50, extra_ckpt: dict | None = None) -> dict:
    """Train with early stopping; returns the history dict (reference keys train/val/best_epoch/best_val
    + extras). The model ends with the best weights loaded."""
    run_dir = Path(run_dir) if run_dir else None
    pin = device.type == "cuda"
    tl = make_loader(train_ds, batch, shuffle=True, drop_last=True, seed=seed, num_workers=num_workers, pin_memory=pin)
    vl = make_loader(val_ds, batch, shuffle=False, drop_last=False, num_workers=num_workers, pin_memory=pin)
    steps = len(tl) if not max_steps_per_epoch else min(len(tl), int(max_steps_per_epoch))
    val_steps = len(vl) if not max_val_steps else min(len(vl), int(max_val_steps))
    if steps == 0:
        raise RuntimeError(f"train set has {len(train_ds)} windows < batch {batch}: no training step possible")
    trainable = [p for p in model.parameters() if p.requires_grad]
    loss_fn = loss_fn.to(device) if hasattr(loss_fn, "to") else loss_fn
    y_inverse = y_inverse or (lambda a: np.asarray(a, np.float64))
    hw = HistoryWriter(run_dir) if run_dir else None

    st = dict(epoch=0, best_val=float("inf"), best_epoch=-1, best_state=None, no_imp=0, global_step=0,
              rows=[], done=False)
    ckpt_path = run_dir / CHECKPOINT if run_dir else None
    if resume and ckpt_path and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        for k in st:
            if k in ck:
                st[k] = ck[k]
        set_rng_state(ck["rng"])
        log.info("  resumed from %s: %d epochs done, best val %.4e @ epoch %d%s", ckpt_path.name, st["epoch"],
                 st["best_val"], st["best_epoch"], " (already stopped early)" if st["done"] else "")

    log.info("  train windows %d | val windows %d | input_size %d | %d updates/epoch%s | device %s | workers %d%s",
             len(train_ds), len(val_ds), train_ds.input_size, steps,
             f" (of {len(tl)}, MAX_STEPS_PER_EPOCH)" if steps < len(tl) else "", device, num_workers,
             " | AMP bf16" if (amp == "bf16" and device.type == "cuda") else "")
    t_start = time.perf_counter()
    epochs_this_session = 0
    for ep in range(st["epoch"], epochs):
        if st["done"]:
            break
        tl.batch_sampler.set_epoch(ep)
        # Dropout RNG re-seeded from (seed, epoch): cuDNN keeps its own LSTM-dropout state that is not
        # part of torch.cuda.get_rng_state() and is only re-initialised on a re-seed. Seeding every epoch
        # makes a resumed run bit-identical to an uninterrupted one on GPU as well as on CPU.
        torch.manual_seed(epoch_seed(seed, ep))
        model.train()
        t0 = time.perf_counter()
        s = torch.zeros((), device=device)
        n = samples = 0
        pbar = tqdm(total=steps, leave=False, desc=f"{desc}ep{ep + 1:02d}")
        for X, y, b, _ in tl:
            if n >= steps:
                break
            X = X.to(device, non_blocking=True); y = y.to(device, non_blocking=True); b = b.to(device, non_blocking=True)
            with autocast(device, amp):
                out = model(X)
            loss = loss_fn(out, y, b)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            s += loss.detach(); n += 1; samples += X.shape[0]; st["global_step"] += 1
            pbar.update(1)
            if n % log_every == 0 or n == steps:
                running = (s / n).item()
                pbar.set_postfix(loss=f"{running:.4f}")
                if reporter is not None:
                    el = time.perf_counter() - t0
                    reporter.report(epoch=ep + n / steps, total_epochs=epochs, global_step=st["global_step"],
                                    total_steps=epochs * steps, train_loss=running,
                                    samples_per_sec=samples / max(el, 1e-9))
        pbar.close()
        train_sec = time.perf_counter() - t0
        tr = (s / max(1, n)).item()

        model.eval()
        vs = 0.0; nv = 0; P, Y, B = [], [], []
        with torch.no_grad():
            for X, y, b, _ in vl:
                if nv >= val_steps:
                    break
                with autocast(device, amp):
                    out = model(X.to(device, non_blocking=True))
                vs += loss_fn(out, y.to(device), b.to(device)).item(); nv += 1
                P.append(out.float().cpu().numpy()); Y.append(y.numpy()); B.append(b.numpy())
        va = vs / max(1, nv)
        nse_b = nse_per_basin(y_inverse(np.concatenate(Y)), np.maximum(y_inverse(np.concatenate(P)), 0.0),
                              np.concatenate(B), len(val_ds.basin_ids)) if P else np.array([np.nan])
        val_nse = float(np.nanmedian(nse_b)) if np.isfinite(nse_b).any() else float("nan")

        improved = va < st["best_val"]
        if improved:
            st["best_val"] = va
            st["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            st["best_epoch"] = ep + 1; st["no_imp"] = 0
        else:
            st["no_imp"] += 1
        sec = time.perf_counter() - t0
        st["rows"].append({"epoch": ep + 1, "train_loss": tr, "val_loss": va, "val_nse_median": val_nse,
                           "improved": bool(improved), "best_val": st["best_val"], "steps": n,
                           "samples_per_sec": samples / max(train_sec, 1e-9), "epoch_seconds": sec,
                           "gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                           "lr": optimizer.param_groups[0]["lr"], "global_step": st["global_step"],
                           "time": datetime.now().isoformat(timespec="seconds")})
        log.info("  epoch %2d | train %.4e | val %.4e%s | val NSE med %.3f | %.0fs, %.0f samples/s",
                 ep + 1, tr, va, "  *" if improved else "   ", val_nse, sec, samples / max(train_sec, 1e-9))
        st["epoch"] = ep + 1
        epochs_this_session += 1
        if st["no_imp"] >= patience:
            st["done"] = True
            log.info("  [early stop @ %d]", ep + 1)
        if ckpt_path:
            atomic_torch_save({**st, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "rng": get_rng_state(), **(extra_ckpt or {})}, ckpt_path)
        if hw:
            hw.write(st["rows"])
        if reporter is not None:
            el = time.perf_counter() - t_start
            left = (epochs - st["epoch"]) * (el / epochs_this_session) if not st["done"] else 0.0
            reporter.report(epoch=st["epoch"], total_epochs=epochs, global_step=st["global_step"],
                            train_loss=tr, val_loss=va, metric=val_nse,
                            samples_per_sec=samples / max(train_sec, 1e-9), eta_seconds=left,
                            best_val_loss=st["best_val"], best_epoch=st["best_epoch"])
        if st["done"]:
            break

    if st["best_state"] is not None:
        model.load_state_dict(st["best_state"])
    rows = st["rows"]
    return {"train": [r["train_loss"] for r in rows], "val": [r["val_loss"] for r in rows],
            "val_nse_median": [r["val_nse_median"] for r in rows],
            "epoch_seconds": [r["epoch_seconds"] for r in rows],
            "samples_per_sec": [r["samples_per_sec"] for r in rows],
            "best_epoch": st["best_epoch"], "best_val": float(st["best_val"]),
            "epochs_run": st["epoch"], "stopped_early": bool(st["done"]), "global_step": st["global_step"]}


# --------------------------------------------------------------------------- predict / evaluate
def predict(model, ds: StreamflowDataset, device, batch: int = 4096, num_workers: int = 0,
            sY=None, y_transform="none", amp="none", desc="predict"):
    """Reference ``predict_windows`` on a prepared dataset: predictions clipped at 0 after inverse
    transform. Returns (pred, obs, basin_idx, date_idx)."""
    loader = make_loader(ds, batch, shuffle=False, drop_last=False, num_workers=num_workers,
                         pin_memory=device.type == "cuda")
    model.eval()
    ps, ys, bs, dd = [], [], [], []
    with torch.no_grad():
        for X, y, b, d in tqdm(loader, leave=False, desc=desc):
            with autocast(device, amp):
                out = model(X.to(device, non_blocking=True))
            ps.append(out.float().cpu().numpy()); ys.append(y.numpy()); bs.append(b.numpy()); dd.append(d.numpy())
    inv = make_inverse(sY, y_transform)
    ps, ys = np.concatenate(ps), np.concatenate(ys)
    return np.maximum(inv(ps), 0.0), inv(ys), np.concatenate(bs), np.concatenate(dd)


def evaluate_per_basin(ds: StreamflowDataset, pred, obs, bidx, expected_basins=None,
                       basins_with_rows=None) -> dict:
    """Reference ``evaluate_basin`` for every basin at once: same windows, same metrics."""
    order = np.argsort(bidx, kind="stable")
    bounds = np.searchsorted(bidx[order], np.arange(len(ds.basin_ids) + 1))
    res = {}
    for k, bid in enumerate(ds.basin_ids):
        sel = order[bounds[k]:bounds[k + 1]]
        if len(sel) == 0:
            res[bid] = {"status": "error", "error": "Dataset: no valid windows"}
            continue
        res[bid] = {"status": "ok", **metrics_per_lead(obs[sel], pred[sel], "stream_"), "n_windows": int(len(sel))}
    for bid in expected_basins or []:
        if bid not in res:
            has_rows = basins_with_rows is None or bid in basins_with_rows
            res[bid] = ({"status": "error", "error": "Dataset: no valid windows"} if has_rows
                        else {"status": "empty"})
    return res


def history_rows_to_hist(rows: list[dict]) -> dict:
    return {"train": [r["train_loss"] for r in rows], "val": [r["val_loss"] for r in rows],
            "val_nse_median": [r.get("val_nse_median", math.nan) for r in rows]}
