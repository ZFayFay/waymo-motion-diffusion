"""Score models on the dev or test shards and save per-agent metrics.

    python src/evaluate.py --split dev|test [--guide_w W] [--tau T] [--limit N]

Writes results/<split>_metrics.npz (one row per agent, one column block per model variant), with one cached file per
model in results/<split>_runs/ so a stopped run resumes. Metrics follow the WOMD challenge definitions (prereg.md),
computed on the 10 Hz path.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from data import LANE_RADIUS
from model import Diffusion, Regressor, offroad_cost
from train import device, load

ROOT = Path(__file__).resolve().parents[1]
EVAL_KEYS = ["hist", "nei", "poly", "tl", "type", "fut", "fut_valid", "fut_head", "speed", "lane", "scenario", "track_id"]
STEPS = {3: 29, 5: 49, 8: 79}
THRESH = {3: (1.0, 2.0), 5: (1.8, 3.6), 8: (3.0, 6.0)}       # lateral, longitudinal (m)
OFFROAD_M = 3.0


def speed_scale(v):
    return np.clip(0.5 + 0.5 * (v - 1.4) / (11.0 - 1.4), 0.5, 1.0)


def metrics(traj, d, idx):
    """traj (B, K, 80, 2) in meters. Returns dict of per-agent arrays (NaN where the truth is missing)."""
    fut, val = d["fut"][idx], d["fut_valid"][idx]
    out = {}
    err = np.linalg.norm(traj - fut[:, None], axis=-1)                       # (B, K, 80)
    for s, st in STEPS.items():
        v = val[:, : st + 1]
        ade = (err[:, :, : st + 1] * v[:, None]).sum(-1) / np.maximum(v.sum(-1), 1)[:, None]
        ok = val[:, st]
        out[f"minADE_{s}"] = np.where(ok, ade.min(1), np.nan)
        out[f"minFDE_{s}"] = np.where(ok, err[:, :, st].min(1), np.nan)
        h = d["fut_head"][idx][:, st]
        dxy = traj[:, :, st] - fut[:, None, st]
        lon = dxy[..., 0] * np.cos(h)[:, None] + dxy[..., 1] * np.sin(h)[:, None]
        lat = -dxy[..., 0] * np.sin(h)[:, None] + dxy[..., 1] * np.cos(h)[:, None]
        sc = speed_scale(d["speed"][idx])[:, None]
        hit = (np.abs(lat) <= THRESH[s][0] * sc) & (np.abs(lon) <= THRESH[s][1] * sc)
        out[f"miss_{s}"] = np.where(ok, (~hit.any(1)).astype(float), np.nan)
    lane = d["lane"][idx].astype(np.float32)
    pts = traj[:, :, 4::5]                                                    # 2 Hz, (B, K, 16, 2)
    dist = np.sqrt(((pts[:, :, :, None] - lane[:, None, None]) ** 2).sum(-1)).min(-1)
    veh = d["type"][idx] == 1
    # only points inside the stored lane map are scored (v2): beyond it, "no lane nearby" says nothing about the road
    inc = np.linalg.norm(pts, axis=-1) <= (coverage(lane) - OFFROAD_M)[:, None, None]
    n_in = inc.sum((1, 2))
    off = ((dist > OFFROAD_M) & inc).sum((1, 2)) / np.maximum(n_in, 1)
    out["offroad"] = np.where(veh & (n_in > 0), off, np.nan)
    out["offroad_covered"] = np.where(veh, inc.mean((1, 2)), np.nan)          # share of points that could be scored
    return out


def coverage(lane):
    """Radius (m) around the agent inside which every lane point was kept. data.py keeps the N_LANE_PTS nearest points
    within LANE_RADIUS, so when the cap binds the map ends at the farthest kept point. lane (B, P, 2), padding at 1e4."""
    xp = torch if torch.is_tensor(lane) else np
    r = (lane ** 2).sum(-1) ** 0.5
    real = r < 5000
    far = xp.where(real, r, xp.zeros_like(r)).max(-1)
    far = far.values if torch.is_tensor(lane) else far
    full = real.all(-1)
    return xp.where(full, far, xp.full_like(far, LANE_RADIUS))


def truth_offroad(d, idx):
    gt = d["fut"][idx][:, None]
    m = metrics(gt, d, idx)
    vv = d["fut_valid"][idx][:, 4::5].all(1)
    return np.where(vv, m["offroad"], np.nan)


def const_vel(d, idx):
    v = d["hist"][idx][:, -1, 4:6]
    t = 0.1 * np.arange(1, 81)
    return np.repeat((v[:, None] * t[None, :, None])[:, None], 6, 1)


def aggregate(samples, tau):
    """Greedy aggregation (MultiPath++): repeatedly take the sample with the most unassigned neighbors within `tau` m
    (endpoint distance), average its cluster. samples (B, N, 80, 2) torch. Returns (B, 6, 80, 2), (B, 6) scores."""
    B, N = samples.shape[:2]
    end = samples[:, :, -1]
    near = torch.cdist(end, end) < tau
    free = torch.ones(B, N, dtype=torch.bool, device=samples.device)
    trajs, scores = [], []
    for _ in range(6):
        cnt = (near & free[:, None, :] & free[:, :, None]).sum(-1).float()
        cnt = cnt.masked_fill(~free, -1)
        c = cnt.argmax(1)
        mem = near[torch.arange(B), c] & free
        mem[torch.arange(B), c] |= free[torch.arange(B), c]
        w = mem.float()
        anyfree = free.any(1)
        rep = (samples * w[..., None, None]).sum(1) / w.sum(1).clamp(min=1)[:, None, None]
        # v2: when every sample is already in a group, take the sample whose end point is farthest from the kept paths
        # (v1 repeated the first sample, which could leave fewer than 6 different paths)
        if trajs:
            kept = torch.stack([t[:, -1] for t in trajs], 1)
            far = torch.cdist(end, kept).min(-1).values.argmax(1)
        else:
            far = torch.zeros(B, dtype=torch.long, device=samples.device)
        rep = torch.where(anyfree[:, None, None], rep, samples[torch.arange(B), far])
        trajs.append(rep)
        scores.append(w.sum(1) / N)
        free &= ~mem
    return torch.stack(trajs, 1), torch.stack(scores, 1)


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck["state"]
    if ck["meta"]["model"] == "regression":
        net = Regressor()
    else:
        dim = st["W"].shape[0]
        net = Diffusion(dim, {"mean": np.zeros(160, np.float32), "W": np.zeros((dim, 160), np.float32)})
    net.load_state_dict(st)
    return net.to(dev).eval(), ck["meta"]


def tb(d, idx, dev):
    keys = ["hist", "nei", "poly", "tl", "type"]
    return {k: torch.as_tensor(d[k][idx]).to(dev) for k in keys}


@torch.no_grad()
def run_model(net, meta, d, dev, batch, tau, guide_ws, seed, name=""):
    """Returns {variant: metrics dict}. Diffusion variants: clustered 6 of 64, random 6 (first 6 i.i.d. samples), and
    guided (vehicles only) for each weight in guide_ws, all with the same noise."""
    n = len(d["fut"])
    res = {}
    t0 = time.time()
    for s in range(0, n, batch):
        if s and (s // batch) % 10 == 0:
            done = s / n
            print(f"  {name} {s}/{n} agents, {time.time() - t0:.0f}s, about {(time.time() - t0) * (1 - done) / done / 60:.0f} min left", flush=True)
        idx = np.arange(s, min(s + batch, n))
        b = tb(d, idx, dev)
        if meta["model"] == "regression":
            traj, _ = net(b)
            parts = {"main": traj.float().cpu().numpy()}
        else:
            parts = {}
            g = torch.Generator(device="cpu").manual_seed(seed * 100_003 + s)
            smp = sample_cpu_noise(net, b, g, dev)
            cl, _ = aggregate(smp, tau)
            parts["main"] = cl.cpu().numpy()
            parts["random6"] = smp[:, :6].cpu().numpy()
            cost = guide_fn(d, idx, dev)
            for w in guide_ws:
                g = torch.Generator(device="cpu").manual_seed(seed * 100_003 + s)
                smp_g = sample_cpu_noise(net, b, g, dev, guide=cost, guide_w=w if cost is not None else 0.0)
                parts[f"guided_{w:g}"] = aggregate(smp_g, tau)[0].cpu().numpy()
        for k, tr in parts.items():
            m = metrics(tr, d, idx)
            for mk, mv in m.items():
                res.setdefault(k, {}).setdefault(mk, []).append(mv)
    return {k: {mk: np.concatenate(v) for mk, v in m.items()} for k, m in res.items()}


def guide_fn(d, idx, dev, n=64):
    """Off-road cost for guidance, computed for vehicle rows only (the cost of every other row is zero, as before)."""
    vmask = d["type"][idx] == 1
    if not vmask.any():
        return None
    rows = torch.as_tensor(np.repeat(vmask, n), device=dev).nonzero().squeeze(1)
    lane = torch.as_tensor(d["lane"][idx][vmask].astype(np.float32), device=dev).repeat_interleave(n, 0)
    base = offroad_cost(lane, OFFROAD_M, cover=coverage(lane) - OFFROAD_M)

    def cost(xy):
        return torch.zeros(xy.shape[0], device=xy.device, dtype=xy.dtype).index_put((rows,), base(xy[rows]))
    return cost


def sample_cpu_noise(net, b, g, dev, **kw):
    """Draw the starting noise on the CPU so the same seed gives the same noise on any device."""
    noise = torch.randn(b["hist"].shape[0] * 64, net.dim, generator=g)
    return net.sample(b, n=64, steps=32, x0=noise, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--guide_w", type=float, nargs="*", default=[0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--guide_main", type=float, default=None, help="if set, seeds other than 0 score only this weight")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = device()
    d, files = load(a.split, keys=EVAL_KEYS)
    if a.limit:
        d = {k: v[: a.limit] for k, v in d.items()}
    n = len(d["fut"])
    out = {"scenario": d["scenario"], "track_id": d["track_id"], "type": d["type"], "speed": d["speed"]}
    chunks = [np.arange(i, min(i + 256, n)) for i in range(0, n, 256)]       # in chunks: the distance arrays are large
    out["truth_offroad"] = np.concatenate([truth_offroad(d, c) for c in chunks])
    cv = [metrics(const_vel(d, c), d, c) for c in chunks]
    for k in cv[0]:
        out[f"constvel__{k}"] = np.concatenate([m[k] for m in cv])
    runs = a.runs or sorted(Path(p).name for p in glob.glob(str(ROOT / "runs" / "*")) if (Path(p) / "model.pt").exists())
    log = {"split": a.split, "files": [Path(f).name for f in files], "agents": int(n), "tau": a.tau, "guide_w": a.guide_w, "runs": {}}
    cache = ROOT / "results" / f"{a.split}{a.tag}_runs"            # one file per model, so a stopped run resumes
    cache.mkdir(parents=True, exist_ok=True)
    for r in runs:
        f = cache / f"{r}.npz"
        if not f.exists():
            t0 = time.time()
            net, meta = load_model(ROOT / "runs" / r / "model.pt", dev)
            # guidance is scored for the two full-data PCA models only (the half-data run is a check on accuracy)
            gw = a.guide_w if meta["model"] == "diffusion_pca" and not r.endswith("_half") else []
            if gw and a.guide_main is not None and meta["seed"] != 0:
                gw = [a.guide_main]                                   # neighbor weights are a check, run on seed 0
            res = run_model(net, meta, d, dev, a.batch, a.tau, gw, meta["seed"], r)
            np.savez(f, **{f"{r}:{variant}__{mk}": mv for variant, m in res.items() for mk, mv in m.items()})
            log["runs"][r] = {"seconds": time.time() - t0, "variants": list(res)}
            print(r, f"{time.time() - t0:.0f}s", flush=True)
        z = np.load(f)
        out |= {k: z[k] for k in z.files}
    np.savez(ROOT / "results" / f"{a.split}{a.tag}_metrics.npz", **out)
    json.dump(log, open(ROOT / "results" / f"{a.split}{a.tag}_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
