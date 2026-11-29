"""Train one model. Usage:
    python src/train.py --model regression|diffusion_pca|diffusion_raw --seed 0 [--steps 60000] [--half]
Reads data/processed/train_*.npz, writes runs/<model>_s<seed>[_half]/model.pt and log.csv.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Diffusion, Regressor, regression_loss

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["hist", "nei", "poly", "tl", "type", "fut", "fut_valid"]


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fill_gaps(fut, valid):
    """Linear interpolation of missing future points (end point must be valid); used only as a diffusion target."""
    out = fut.copy()
    t = np.arange(fut.shape[1])
    for i in np.where(~valid.all(1))[0]:
        v = valid[i]
        for c in range(2):
            out[i, :, c] = np.interp(t, t[v], fut[i, v, c])
    return out


def load(split, half=False, keys=KEYS):
    files = sorted(glob.glob(str(ROOT / "data" / "processed" / f"{split}_*.npz")))
    if half:
        files = files[: len(files) // 2]
    parts = [np.load(f, allow_pickle=True) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    return d, files


def to_dev(d, idx, dev):
    return {k: torch.as_tensor(v[idx]).to(dev) for k, v in d.items()}


def fit_basis(fut, kind, n_fit=100_000, n_comp=10, seed=0):
    """Whitened PCA (MotionDiffuser) or per-coordinate standardization, fitted on training futures."""
    rng = np.random.default_rng(seed)
    y = fut[rng.choice(len(fut), min(n_fit, len(fut)), replace=False)].reshape(-1, 160).astype(np.float64)
    mean = y.mean(0)
    if kind == "pca":
        _, s, vt = np.linalg.svd(y - mean, full_matrices=False)
        sd = s[:n_comp] / np.sqrt(len(y) - 1)
        W = sd[:, None] * vt[:n_comp]                     # z (whitened) -> xy offset
        rec = ((y - mean) @ vt[:n_comp].T) @ vt[:n_comp] + mean
        info = {"explained": float((s[:n_comp] ** 2).sum() / (s ** 2).sum()),
                "recon_rmse_m": float(np.sqrt(((rec - y) ** 2).reshape(-1, 80, 2).sum(-1).mean()))}
    else:
        sd = y.std(0) + 1e-3
        W = np.diag(sd)
        info = {}
    return {"mean": mean.astype(np.float32), "W": W.astype(np.float32)}, info


def encode(basis, fut):
    y = fut.reshape(len(fut), -1) - basis["mean"]
    return np.linalg.lstsq(basis["W"].T.astype(np.float64), y.T.astype(np.float64), rcond=None)[0].T.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["regression", "diffusion_pca", "diffusion_raw"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--half", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = device()
    name = f"{a.model}_s{a.seed}" + ("_half" if a.half else "")
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    d, files = load("train", a.half)
    keep = d["fut_valid"][:, -1]                            # same agents for every model: end point known
    d = {k: v[keep] for k, v in d.items()}
    d["fut"] = fill_gaps(d["fut"], d["fut_valid"])
    n = len(d["fut"])
    meta = {"model": a.model, "seed": a.seed, "steps": a.steps, "batch": a.batch, "lr": a.lr, "train_agents": int(n),
            "train_files": [Path(f).name for f in files], "device": str(dev)}

    if a.model == "regression":
        net = Regressor().to(dev)
    else:
        basis, info = fit_basis(d["fut"], "pca" if a.model == "diffusion_pca" else "raw", seed=a.seed)
        meta["basis"] = info
        net = Diffusion(basis["W"].shape[0], basis).to(dev)
        d["z"] = encode(basis, d["fut"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.02)
    log = open(out / "log.csv", "w")
    log.write("step,loss,seconds\n")
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, n, a.batch)
        b = to_dev(d, idx, dev)
        if a.model == "regression":
            traj, score = net(b)
            loss = regression_loss(traj, score, b["fut"], b["fut_valid"])
        else:
            loss = net.loss(b, b["z"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0 or step == a.steps:
            log.write(f"{step},{run:.5f},{time.time() - t0:.0f}\n")
            log.flush()
            print(f"{name} step {step} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
    meta["seconds"] = time.time() - t0
    torch.save({"state": net.state_dict(), "meta": meta}, out / "model.pt")
    json.dump(meta, open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
