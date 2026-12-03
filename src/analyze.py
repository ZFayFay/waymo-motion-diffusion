"""Turn per-agent metrics into the pre-registered verdicts and checks. Writes results.json.

    python src/analyze.py

Reads results/test_metrics.npz (and results/dev_choices.json). A model's metric for an agent is the mean over its two
seeds. Intervals: 2,000 bootstrap draws resampling scenarios (all agents of a scenario together), paired across models.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 2000, 0
HOR = (3, 5, 8)
TYPES = {1: "vehicle", 2: "pedestrian", 3: "cyclist"}


class Data:
    def __init__(self, z, guide_w):
        self.z = z
        self.sc = z["scenario"]
        _, self.sid = np.unique(self.sc, return_inverse=True)
        self.n_sc = self.sid.max() + 1
        self.type = z["type"]
        self.speed = z["speed"]
        self.w = guide_w
        rng = np.random.default_rng(SEED)
        self.W = rng.multinomial(self.n_sc, np.full(self.n_sc, 1 / self.n_sc), size=N_BOOT).astype(np.float64)

    def get(self, model, metric, seeds=(0, 1)):
        """Per-agent metric for a named model; mean over seeds."""
        if model == "constvel":
            return self.z[f"constvel__{metric}"]
        name, variant = {"regression": ("regression", "main"), "diffusion_pca": ("diffusion_pca", "main"),
                         "diffusion_raw": ("diffusion_raw", "main"), "random6": ("diffusion_pca", "random6"),
                         "guided": ("diffusion_pca", f"guided_{self.w:g}")}.get(model, (model, None))
        if variant is None:                                      # e.g. "guided_0.3" or "regression_half"
            if model.startswith("guided_"):
                name, variant = "diffusion_pca", model
            elif model.endswith("_half"):
                return self.z[f"{model.replace('_half', '_s0_half')}:main__{metric}"]
        keys = [f"{name}_s{s}:{variant}__{metric}" for s in seeds if f"{name}_s{s}:{variant}__{metric}" in self.z.files]
        return np.mean([self.z[k] for k in keys], 0)                 # neighbor guidance weights exist for seed 0 only

    def _sums(self, x, mask):
        ok = mask & ~np.isnan(x)
        s = np.bincount(self.sid[ok], np.nan_to_num(x[ok]), minlength=self.n_sc)
        c = np.bincount(self.sid[ok], minlength=self.n_sc).astype(float)
        return s, c

    def mean(self, x, mask=None):
        mask = np.ones(len(x), bool) if mask is None else mask
        s, c = self._sums(x, mask)
        if c.sum() == 0:
            return None
        b = (self.W @ s) / np.maximum(self.W @ c, 1e-12)
        return {"value": float(s.sum() / c.sum()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_agents": int(c.sum())}

    def diff(self, a, b, mask=None):
        """Mean of (a - b) over agents where both exist."""
        mask = np.ones(len(a), bool) if mask is None else mask
        both = mask & ~np.isnan(a) & ~np.isnan(b)
        return self.mean(a - b, both)

    def rel(self, a, b, mask=None):
        """mean(a) / mean(b) - 1 over agents where both exist."""
        mask = np.ones(len(a), bool) if mask is None else mask
        both = mask & ~np.isnan(a) & ~np.isnan(b)
        sa, c = self._sums(a, both)
        sb, _ = self._sums(b, both)
        boot = (self.W @ sa) / (self.W @ sb) - 1
        return {"value": float(sa.sum() / sb.sum() - 1), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "n_agents": int(c.sum())}


def table(D, models, mask=None):
    out = {}
    for m in models:
        row = {}
        for h in HOR:
            for k in ("minADE", "minFDE", "miss"):
                row[f"{k}_{h}s"] = D.mean(D.get(m, f"{k}_{h}"), mask)
        row["offroad_vehicles"] = D.mean(D.get(m, "offroad"), mask)
        out[m] = row
    return out


def main():
    tag = os.environ.get("EVAL_TAG", "")           # "_v2" for the corrected evaluation; "" for the first one
    z = np.load(ROOT / "results" / f"test{tag}_metrics.npz", allow_pickle=True)
    ch = json.load(open(ROOT / "results" / f"dev_choices{tag}.json"))
    w = ch["guide_w"]
    D = Data(z, w)
    veh = D.type == 1
    models = ["constvel", "regression", "diffusion_pca", "diffusion_raw", "random6", "guided"]

    H = {}
    e = D.diff(D.get("diffusion_pca", "minFDE_8"), D.get("diffusion_raw", "minFDE_8"))
    H["H1"] = {"claim": "PCA diffusion has lower minFDE at 8 s than raw-coordinate diffusion", "pca_minus_raw_m": e, "pass": e["ci95"][1] < 0}
    e = D.diff(D.get("diffusion_pca", "minFDE_8"), D.get("regression", "minFDE_8"))
    H["H2"] = {"claim": "PCA diffusion has lower minFDE at 8 s than regression", "diffusion_minus_regression_m": e, "pass": e["ci95"][1] < 0}
    e = D.diff(D.get("diffusion_pca", "miss_8"), D.get("regression", "miss_8"))
    H["H3"] = {"claim": "PCA diffusion has a lower miss rate at 8 s than regression", "diffusion_minus_regression": e, "pass": e["ci95"][1] < 0}
    off = D.rel(D.get("guided", "offroad"), D.get("diffusion_pca", "offroad"), veh)
    ade = D.rel(D.get("guided", "minADE_8"), D.get("diffusion_pca", "minADE_8"), veh)
    H["H4"] = {"claim": "Guidance cuts the vehicle off-road rate by at least 30% and raises vehicle minADE at 8 s by less than 5%",
               "guide_w": w, "offroad_relative_change": off, "minADE_8_relative_change": ade,
               "pass": off["ci95"][1] < -0.30 and ade["ci95"][1] < 0.05}
    e = D.diff(D.get("diffusion_pca", "minFDE_8"), D.get("random6", "minFDE_8"))
    H["H5"] = {"claim": "Aggregating 64 samples beats 6 random samples on minFDE at 8 s", "aggregated_minus_random_m": e, "pass": e["ci95"][1] < 0}
    rels = {m: D.rel(D.get(m, "minFDE_8"), D.get("constvel", "minFDE_8")) for m in ("regression", "diffusion_pca", "diffusion_raw")}
    H["H6"] = {"claim": "Every learned model has a minFDE at 8 s at least 50% lower than constant velocity", "relative_to_constvel": rels,
               "pass": all(r["ci95"][1] < -0.5 for r in rels.values())}
    for h in H.values():
        h["pass"] = bool(h["pass"])

    checks = {}
    checks["by_type"] = {TYPES[t]: table(D, models, D.type == t) for t in TYPES}
    checks["by_type_diffusion_minus_regression_miss_8"] = {
        TYPES[t]: D.diff(D.get("diffusion_pca", "miss_8"), D.get("regression", "miss_8"), D.type == t) for t in TYPES}
    # added after the results: does aggregation (threshold chosen on dev for all road users) help each type?
    checks["by_type_aggregated_minus_random6_miss_8"] = {
        TYPES[t]: D.diff(D.get("diffusion_pca", "miss_8"), D.get("random6", "miss_8"), D.type == t) for t in TYPES}
    checks["by_type_diffusion_minus_regression_minFDE_8"] = {
        TYPES[t]: D.diff(D.get("diffusion_pca", "minFDE_8"), D.get("regression", "minFDE_8"), D.type == t) for t in TYPES}
    checks["per_seed"] = {f"seed_{s}": {
        "H1": D.diff(D.get("diffusion_pca", "minFDE_8", (s,)), D.get("diffusion_raw", "minFDE_8", (s,))),
        "H2": D.diff(D.get("diffusion_pca", "minFDE_8", (s,)), D.get("regression", "minFDE_8", (s,))),
        "H3": D.diff(D.get("diffusion_pca", "miss_8", (s,)), D.get("regression", "miss_8", (s,)))} for s in (0, 1)}
    checks["half_data"] = {
        "regression_half": D.mean(D.get("regression_half", "minFDE_8")),
        "diffusion_pca_half": D.mean(D.get("diffusion_pca_half", "minFDE_8")),
        "diffusion_minus_regression_m": D.diff(D.get("diffusion_pca_half", "minFDE_8"), D.get("regression_half", "minFDE_8")),
        "regression_seed0_full": D.mean(D.get("regression", "minFDE_8", (0,))),
        "diffusion_pca_seed0_full": D.mean(D.get("diffusion_pca", "minFDE_8", (0,)))}
    # every weight compared on seed 0 only, because the neighbor weight was scored for seed 0 only (paired like for like)
    checks["guidance_weights_seed0"] = {f"{g:g}": {
        "offroad_relative_change": D.rel(D.get(f"guided_{g:g}", "offroad", (0,)), D.get("diffusion_pca", "offroad", (0,)), veh),
        "minADE_8_relative_change": D.rel(D.get(f"guided_{g:g}", "minADE_8", (0,)), D.get("diffusion_pca", "minADE_8", (0,)), veh)}
        for g in ch["guide_w_checked"]}
    checks["truth_offroad_vehicles"] = D.mean(z["truth_offroad"], veh)
    fast = D.speed > 5
    checks["by_speed"] = {k: table(D, ["constvel", "regression", "diffusion_pca"], m) for k, m in (("above_5_m_s", fast), ("below_5_m_s", ~fast))}
    checks["by_speed_diffusion_minus_regression"] = {k: {
        "minFDE_8": D.diff(D.get("diffusion_pca", "minFDE_8"), D.get("regression", "minFDE_8"), m),
        "miss_8": D.diff(D.get("diffusion_pca", "miss_8"), D.get("regression", "miss_8"), m)} for k, m in (("above_5_m_s", fast), ("below_5_m_s", ~fast))}
    checks["by_horizon_diffusion_minus_regression"] = {f"{h}s": {
        "minFDE": D.diff(D.get("diffusion_pca", f"minFDE_{h}"), D.get("regression", f"minFDE_{h}")),
        "miss": D.diff(D.get("diffusion_pca", f"miss_{h}"), D.get("regression", f"miss_{h}"))} for h in HOR}
    # how much each model gains from doubling the training data (seed 0 runs; added after the results)
    checks["data_gain_full_minus_half_minFDE_8"] = {
        "regression": D.diff(D.get("regression", "minFDE_8", (0,)), D.get("regression_half", "minFDE_8")),
        "diffusion_pca": D.diff(D.get("diffusion_pca", "minFDE_8", (0,)), D.get("diffusion_pca_half", "minFDE_8"))}

    res = {"split": "test", "n_agents": int(len(D.sid)), "n_scenarios": int(D.n_sc),
           "agent_types": {TYPES[t]: int((D.type == t).sum()) for t in TYPES},
           "dev_choices": ch, "main_table": table(D, models), "hypotheses": H, "checks": checks}
    json.dump(res, open(ROOT / f"results{tag}.json", "w"), indent=1)
    print({k: v["pass"] for k, v in H.items()})


if __name__ == "__main__":
    main()
