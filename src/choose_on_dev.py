"""Choices made on the dev shards only (prereg.md), before the test shards are scored.

    python src/choose_on_dev.py tau     # aggregation threshold from {1, 2, 4} m: lowest dev minFDE at 8 s
    python src/choose_on_dev.py guide   # guidance weight: largest in {0.1, 0.3, 1, 3} with dev minADE at 8 s
                                        # at most 2% worse than unguided (diffusion_pca seed 0)
Writes results/dev_choices.json and results/dev_choices.args (the arguments for the test run).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from evaluate import EVAL_KEYS, aggregate, load_model, metrics, sample_cpu_noise, tb
from train import device, load

ROOT = Path(__file__).resolve().parents[1]
TAUS = [1.0, 2.0, 4.0]
WEIGHTS = [0.1, 0.3, 1.0, 3.0]
TAG = os.environ.get("EVAL_TAG", "")          # "_v2" for the corrected evaluation; "" for the first one
F = ROOT / "results" / f"dev_choices{TAG}.json"


def choose_tau():
    dev = device()
    d, _ = load("dev", keys=EVAL_KEYS)
    scores = {}
    for seed in (0, 1):
        net, meta = load_model(ROOT / "runs" / f"diffusion_pca_s{seed}" / "model.pt", dev)
        fde = {t: [] for t in TAUS}
        with torch.no_grad():
            for s in range(0, len(d["fut"]), 64):
                idx = np.arange(s, min(s + 64, len(d["fut"])))
                g = torch.Generator().manual_seed(seed * 100_003 + s)
                smp = sample_cpu_noise(net, tb(d, idx, dev), g, dev)
                for t in TAUS:
                    fde[t].append(metrics(aggregate(smp, t)[0].cpu().numpy(), d, idx)["minFDE_8"])
        for t in TAUS:
            scores.setdefault(t, []).append(np.nanmean(np.concatenate(fde[t])))
    mean = {t: float(np.mean(v)) for t, v in scores.items()}
    best = min(mean, key=mean.get)
    return {"tau": best, "tau_dev_minFDE_8": mean}


def choose_guide(ch):
    z = np.load(ROOT / "results" / f"dev{TAG}_metrics.npz", allow_pickle=True)
    seeds = [s for s in (0, 1) if f"diffusion_pca_s{s}:main__minADE_8" in z.files]   # seed 0 only, to save time
    base = np.mean([np.nanmean(z[f"diffusion_pca_s{s}:main__minADE_8"]) for s in seeds])
    off0 = np.mean([np.nanmean(z[f"diffusion_pca_s{s}:main__offroad"]) for s in seeds])
    table = {}
    for w in WEIGHTS:
        ade = np.mean([np.nanmean(z[f"diffusion_pca_s{s}:guided_{w:g}__minADE_8"]) for s in seeds])
        off = np.mean([np.nanmean(z[f"diffusion_pca_s{s}:guided_{w:g}__offroad"]) for s in seeds])
        table[w] = {"minADE_8_change": float(ade / base - 1), "offroad_change": float(off / off0 - 1)}
    ok = [w for w in WEIGHTS if table[w]["minADE_8_change"] <= 0.02]
    w = max(ok) if ok else min(WEIGHTS)
    i = WEIGHTS.index(w)
    around = [WEIGHTS[j] for j in (i - 1, i, i + 1) if 0 <= j < len(WEIGHTS)]
    return {"guide_seeds": seeds, "guide_w": w, "guide_w_checked": around, "guide_dev_table": {str(k): v for k, v in table.items()},
            "no_weight_met_the_2pct_rule": not ok}


if __name__ == "__main__":
    ch = json.load(open(F)) if F.exists() else {}
    if sys.argv[1] == "tau":
        ch |= choose_tau()
    else:
        ch |= choose_guide(ch)
        (ROOT / "results" / f"dev_choices{TAG}.args").write_text(f"--tau {ch['tau']} --guide_main {ch['guide_w']:g} --guide_w " + " ".join(f"{w:g}" for w in ch["guide_w_checked"]))
    json.dump(ch, open(F, "w"), indent=1)
    print(json.dumps(ch, indent=1))
