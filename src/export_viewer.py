"""Export test scenes and predictions for the viewer (viewer/index.html). Usage: python src/export_viewer.py

Picks a fixed set of test agents (no looking at results): from the first test shard, the first 30 vehicles moving faster
than 2 m/s, the first 6 pedestrians and the first 4 cyclists. For each, writes the map, the neighbors, the history, the
true future and the predictions of every model (seed 0), including all 64 raw diffusion samples.
"""
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import EVAL_KEYS, aggregate, load_model, sample_cpu_noise, tb
from model import offroad_cost
from train import device

ROOT = Path(__file__).resolve().parents[1]
MAP_NAMES = ["lane_freeway", "lane_surface", "lane_bike", "road_line", "road_edge", "crosswalk", "speed_bump", "stop_sign"]


def pick(d):
    t, v = d["type"], d["speed"]
    veh = np.where((t == 1) & (v > 2))[0][:30]
    ped = np.where(t == 2)[0][:6]
    cyc = np.where(t == 3)[0][:4]
    return np.concatenate([veh, ped, cyc])


def r1(a):
    return np.round(np.asarray(a, dtype=float), 1).tolist()


def main():
    ch = json.load(open(ROOT / "results" / "dev_choices.json"))
    f = sorted((ROOT / "data" / "processed").glob("test_*.npz"))[0]
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in EVAL_KEYS}
    idx = pick(d)
    dev = device()
    preds = {}
    with torch.no_grad():
        b = tb(d, idx, dev)
        net, _ = load_model(ROOT / "runs" / "regression_s0" / "model.pt", dev)
        preds["regression"] = net(b)[0].cpu().numpy()
        for name in ("diffusion_pca", "diffusion_raw"):
            net, meta = load_model(ROOT / "runs" / f"{name}_s0" / "model.pt", dev)
            g = torch.Generator().manual_seed(12345)
            smp = sample_cpu_noise(net, b, g, dev)
            preds[name] = aggregate(smp, ch["tau"])[0].cpu().numpy()
            if name == "diffusion_pca":
                preds["samples"] = smp.cpu().numpy()
                veh = torch.as_tensor(d["type"][idx] == 1, device=dev).repeat_interleave(64)
                lane = torch.as_tensor(d["lane"][idx].astype(np.float32), device=dev).repeat_interleave(64, 0)
                cost = offroad_cost(lane)
                g = torch.Generator().manual_seed(12345)
                smp_g = sample_cpu_noise(net, b, g, dev, guide=lambda xy: cost(xy) * veh, guide_w=ch["guide_w"])
                preds["guided"] = aggregate(smp_g, ch["tau"])[0].cpu().numpy()

    scenes = []
    for j, i in enumerate(idx):
        poly = d["poly"][i].astype(float)
        lines = []
        for p in poly:
            kind = p[:, 4:].sum(1) > 0
            if kind.any():
                lines.append({"t": MAP_NAMES[int(p[kind][0, 4:].argmax())], "p": r1(p[kind, :2])})
        nei = [r1(n[:, :2][n[:, 6] > 0]) for n in d["nei"][i] if n[-1, 6] > 0]
        fv = d["fut_valid"][i]
        scenes.append({
            "scenario": str(d["scenario"][i]), "type": ["unset", "vehicle", "pedestrian", "cyclist", "other"][int(d["type"][i])],
            "speed": round(float(d["speed"][i]), 1), "map": lines, "neighbors": nei,
            "history": r1(d["hist"][i][:, :2]), "truth": r1(d["fut"][i][fv]),
            "pred": {k: [r1(t[::2]) for t in preds[k][j]] for k in ("regression", "diffusion_pca", "diffusion_raw", "guided")},
            "samples": [r1(t[::4]) for t in preds["samples"][j]],
        })
    out = ROOT / "viewer" / "scenes.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("window.SCENES = " + json.dumps(scenes, separators=(",", ":")) + ";\n")
    print(out, len(scenes), "scenes", out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
