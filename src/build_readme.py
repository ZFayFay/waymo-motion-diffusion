"""Write README.md from results.json and the run logs. Usage: python src/build_readme.py"""
import json

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    r = json.load(open(ROOT / "results.json"))
    ch = r["dev_choices"]
    H, M, C = r["hypotheses"], r["main_table"], r["checks"]
    meta = {n: json.load(open(ROOT / "runs" / n / "meta.json")) for n in ("regression_s0", "regression_s0_half", "diffusion_pca_s0")}
    tl = json.load(open(ROOT / "results" / "test_log.json"))
    m = lambda e, d=2: f"{e['value']:.{d}f}"
    ci = lambda e, d=2: f"{e['value']:+.{d}f} [{e['ci95'][0]:+.{d}f}, {e['ci95'][1]:+.{d}f}]"
    pp = lambda e, d=1: f"{100 * e['value']:+.{d}f} [{100 * e['ci95'][0]:+.{d}f}, {100 * e['ci95'][1]:+.{d}f}] pts"
    pr = lambda e, d=1: f"{100 * e['value']:+.{d}f}% [{100 * e['ci95'][0]:+.{d}f}, {100 * e['ci95'][1]:+.{d}f}]"
    V = lambda k: "**Pass**" if H[k]["pass"] else "**Fail**"
    n_pass = sum(h["pass"] for h in H.values())
    rows = []
    names = {"constvel": "Constant velocity", "regression": "Regression (6 learned guesses)", "diffusion_pca": "Diffusion, PCA (MotionDiffuser-style)",
             "guided": f"Diffusion, PCA, road guidance (w = {ch['guide_w']:g})", "random6": "Diffusion, PCA, 6 random of 64 samples",
             "diffusion_raw": "Diffusion, raw coordinates"}
    for k in ("constvel", "regression", "diffusion_pca", "guided", "random6", "diffusion_raw"):
        t = M[k]
        rows.append(f"| {names[k]} | {m(t['minADE_8s'])} | {m(t['minFDE_8s'])} | {100 * t['miss_8s']['value']:.1f}% | {100 * t['offroad_vehicles']['value']:.1f}% |")
    table = "\n".join(rows)
    g01 = C["guidance_weights_seed0"]
    mt = C["by_type_diffusion_minus_regression_miss_8"]
    ag = C["by_type_aggregated_minus_random6_miss_8"]
    ps = C["per_seed"]
    h4 = H["H4"]
    sp = C["by_speed_diffusion_minus_regression"]
    dg = C["data_gain_full_minus_half_minFDE_8"]
    bt = C["by_type_diffusion_minus_regression_minFDE_8"]
    types = r["agent_types"]
    basis = meta["diffusion_pca_s0"]["basis"]
    gw_rows = "\n".join(f"| {w} | {100 * v['minADE_8_change']:+.1f}% | {100 * v['offroad_change']:+.1f}% |" for w, v in sorted(ch["guide_dev_table"].items(), key=lambda x: float(x[0])))
    tau_rows = ", ".join(f"{float(t):g} m: {v:.2f} m" for t, v in ch["tau_dev_minFDE_8"].items())
    type_rows = []
    for t in ("vehicle", "pedestrian", "cyclist"):
        tab = C["by_type"][t]
        type_rows.append(f"| {t} ({tab['regression']['minFDE_8s']['n_agents']:,}) | {m(tab['constvel']['minFDE_8s'])} | {m(tab['regression']['minFDE_8s'])} | {m(tab['diffusion_pca']['minFDE_8s'])} | "
                         f"{m(tab['diffusion_raw']['minFDE_8s'])} | {ci(bt[t])} |")
    type_table = "\n".join(type_rows)
    seed_rows = "\n".join(f"| {s.replace('_', ' ')} | {ci(v['H1'])} | {ci(v['H2'])} | {pp(v['H3'])} |" for s, v in C["per_seed"].items())
    hor = C["by_horizon_diffusion_minus_regression"]
    hor_rows = "\n".join(f"| {h} | {ci(v['minFDE'])} | {pp(v['miss'])} |" for h, v in hor.items())
    secs = {k: v["seconds"] for k, v in tl["runs"].items()}
    assert not H["H2"]["pass"] and H["H1"]["pass"] and dg["regression"]["value"] < dg["diffusion_pca"]["value"]

    r2 = json.load(open(ROOT / "results_v2.json"))
    z2 = np.load(ROOT / "results" / "test_v2_metrics.npz", allow_pickle=True)
    covered = float(np.mean([np.nanmean(z2[f"diffusion_pca_s{k}:main__offroad_covered"]) for k in (0, 1)]))
    H2v, C2 = r2["hypotheses"], r2["checks"]
    key = {"H1": ("pca_minus_raw_m", 1, "m"), "H2": ("diffusion_minus_regression_m", 1, "m"), "H3": ("diffusion_minus_regression", 100, "pts"),
           "H4": ("offroad_relative_change", 100, "%"), "H5": ("aggregated_minus_random_m", 1, "m")}
    vv = lambda h: "pass" if h["pass"] else "fail"
    rows2 = "\n".join(f"| {k} | {sc * H[k][f]['value']:+.2f} {u} ({vv(H[k])}) | {sc * H2v[k][f]['value']:+.2f} {u} [{sc * H2v[k][f]['ci95'][0]:+.2f}, {sc * H2v[k][f]['ci95'][1]:+.2f}] ({vv(H2v[k])}) |"
                      for k, (f, sc, u) in key.items())
    ped = lambda R, m: 100 * R["checks"]["by_type"]["pedestrian"][m]["miss_8s"]["value"]
    v2_section = f"""## Read this first: the evaluation was run twice

A review after the first results found two defects in the scoring code. The fixes and the plan for a second evaluation were committed before it was run ([prereg_v2.md](prereg_v2.md)). No model was retrained. The test files have now been scored twice, and both sets of results are in this repository. The technical note ([whitepaper.md](whitepaper.md)) and the notebook report the second evaluation. The sections below this one describe the first.

- Off-road measure: the first version counted predicted points beyond the stored lane map as off-road. The second scores only points inside it ({100 * covered:.1f}% of the diffusion model's predicted points for cars).
- Aggregation: when the 64 samples ran out before 6 groups existed, the first version repeated one sample. The second always returns 6 different paths.

| | First evaluation | Second evaluation [95% interval] |
|---|---|---|
{rows2}
| H4 minADE change | {100 * H['H4']['minADE_8_relative_change']['value']:+.1f}% | {100 * H2v['H4']['minADE_8_relative_change']['value']:+.1f}% |
| Guidance weight chosen on dev | {ch['guide_w']:g} | {r2['dev_choices']['guide_w']:g} |
| Pedestrian miss rate, diffusion | {ped(r, 'diffusion_pca'):.1f}% | {ped(r2, 'diffusion_pca'):.1f}% |
| Real car paths counted off-road | {100 * C['truth_offroad_vehicles']['value']:.1f}% | {100 * C2['truth_offroad_vehicles']['value']:.1f}% |

One verdict changed: H4 (guidance) now passes, at the weight the dev files selected with the corrected code. {sum(h['pass'] for h in H2v.values())} of 6 rules pass in the second evaluation, {n_pass} in the first. H6 passes in both."""

    text = f"""# A laptop rebuild of Waymo's MotionDiffuser

Can a diffusion model that draws 64 possible futures for every road user predict where cars, cyclists and pedestrians go better than a plain model that outputs 6 guesses? I rebuilt a small version of Waymo's MotionDiffuser (Jiang et al., CVPR 2023) and trained it on real scenes from the Waymo Open Motion Dataset on one MacBook Pro, with the rules written before any training ([prereg.md](prereg.md)).

{v2_section}

## Answer in three lines (first evaluation)

- Waymo's main design choice held: diffusing in a compressed 10-number PCA space instead of raw coordinates cut the error at 8 seconds from {m(M['diffusion_raw']['minFDE_8s'])} m to {m(M['diffusion_pca']['minFDE_8s'])} m.
- At laptop scale, the plain regression model was more accurate than diffusion ({m(M['regression']['minFDE_8s'])} m against {m(M['diffusion_pca']['minFDE_8s'])} m). Diffusion's higher miss rate came almost entirely from pedestrians; for cars and cyclists the miss rates were within noise of each other.
- Road guidance at sampling time cut off-road predictions by {-100 * h4['offroad_relative_change']['value']:.0f}% at no cost in accuracy, short of the 30% I required; on seed 0, a stronger weight cut them by {-100 * g01['0.3']['offroad_relative_change']['value']:.0f}% but cost {100 * g01['0.3']['minADE_8_relative_change']['value']:.0f}% in car accuracy.

{n_pass} of 6 pre-registered rules passed. Everything here is real data; nothing is simulated.

![accuracy](figures/v1/01_accuracy.png)

## Results (test set, {r['n_agents']:,} road users in {r['n_scenarios']:,} scenes)

minADE / minFDE: distance in meters from the best of 6 predictions to the truth, averaged over the 8 s path / at 8 s. Miss: none of the 6 is within the Waymo challenge's lateral and longitudinal limits (3 m and 6 m at 8 s, scaled by speed). Off-road: share of predicted points (cars, 2 Hz) more than 3 m from any lane center; real cars' own paths score {100 * C['truth_offroad_vehicles']['value']:.1f}% by this measure. Each learned model is the average of two training seeds.

| Model | minADE 8 s (m) | minFDE 8 s (m) | Miss rate 8 s | Off-road (cars) |
|---|---|---|---|---|
{table}

### Pre-registered hypotheses

Intervals: 95% bootstrap (2,000 draws) resampling scenes, paired on the same road users. They hold the trained models fixed, so they do not include training randomness: the two seeds differ by more than the interval width on H2 (see the per-seed table).

| # | Claim | Result [95% interval] | Verdict |
|---|---|---|---|
| H1 | PCA diffusion beats raw-coordinate diffusion on minFDE at 8 s | {ci(H['H1']['pca_minus_raw_m'])} m | {V('H1')} |
| H2 | PCA diffusion beats regression on minFDE at 8 s | {ci(H['H2']['diffusion_minus_regression_m'])} m | {V('H2')} |
| H3 | PCA diffusion has a lower miss rate at 8 s than regression | {pp(H['H3']['diffusion_minus_regression'])} | {V('H3')} |
| H4 | Guidance cuts car off-road rate by at least 30% with less than 5% worse minADE | off-road {pr(h4['offroad_relative_change'])}, minADE {pr(h4['minADE_8_relative_change'])} | {V('H4')} |
| H5 | Aggregating 64 samples into 6 beats 6 random samples on minFDE at 8 s | {ci(H['H5']['aggregated_minus_random_m'])} m | {V('H5')} |
| H6 | Every learned model is at least 50% better than constant velocity on minFDE at 8 s | regression {pr(H['H6']['relative_to_constvel']['regression'])}, PCA {pr(H['H6']['relative_to_constvel']['diffusion_pca'])}, raw {pr(H['H6']['relative_to_constvel']['diffusion_raw'])} | {V('H6')} |

Notes:

- **H1.** The paper's own ablation found the same direction. Ten whitened PCA components explain {100 * basis['explained']:.3f}% of the variance of 8 s paths in my training data and reconstruct them to {basis['recon_rmse_m']:.2f} m, so the compression costs almost nothing, and the model has 10 numbers to denoise instead of 160.
- **H2, H3.** Regression won on minFDE for every road user type, at every horizon and with each seed. The miss rate is a different story. By type, diffusion minus regression was {pp(mt['vehicle'])} for cars, {pp(mt['cyclist'])} for cyclists and {pp(mt['pedestrian'])} for pedestrians, so pedestrians drive H3. By speed it was {pp(sp['above_5_m_s']['miss_8'])} above 5 m/s and {pp(sp['below_5_m_s']['miss_8'])} below (negative favors diffusion). A check added after the results points at the aggregation step: for pedestrians, the 6 aggregated paths missed {pp(ag['pedestrian'])} more often than 6 random samples, while aggregation helped cars ({pp(ag['vehicle'])}) and cyclists ({pp(ag['cyclist'])}). The threshold was chosen on all road users (4 m, the edge of the grid), which is wide for someone walking. I did not test a per-type threshold. Aggregation accounts for only part of the pedestrian gap: 6 random samples still missed {100 * C['by_type']['pedestrian']['random6']['miss_8s']['value']:.1f}% of pedestrians against {100 * C['by_type']['pedestrian']['regression']['miss_8s']['value']:.1f}% for regression, so most of the gap is unexplained.
- **H4.** The rule picked the largest guidance weight whose dev minADE was within 2% of unguided, which was {ch['guide_w']:g}. The next weight, 0.3, passes the 30% bar on the test set (seed 0) but costs {100 * g01['0.3']['minADE_8_relative_change']['value']:.1f}% in car minADE, over the 5% limit.
- **H5.** Greedy aggregation (MultiPath++) of 64 samples into 6 helped by almost a meter; random samples waste guesses on near-duplicates.

![miss gaps](figures/v1/02_miss_gaps.png)

## Checks fixed in advance

By road user type (minFDE at 8 s, m):

| Type (road users with a known position at 8 s) | Constant velocity | Regression | Diffusion PCA | Diffusion raw | Diffusion minus regression |
|---|---|---|---|---|---|
{type_table}

Each seed on its own:

| Seed | H1 PCA minus raw (m) | H2 diffusion minus regression (m) | H3 miss difference |
|---|---|---|---|
{seed_rows}

By horizon, diffusion minus regression:

| Horizon | minFDE (m) | Miss rate |
|---|---|---|
{hor_rows}

Half the training data ({meta['regression_s0_half']['train_agents']:,} road users instead of {meta['regression_s0']['train_agents']:,}), seed 0: regression {m(C['half_data']['regression_half'])} m, diffusion {m(C['half_data']['diffusion_pca_half'])} m, difference {ci(C['half_data']['diffusion_minus_regression_m'])} m. Doubling the data improved regression by {-dg['regression']['value']:.2f} m and diffusion by {-dg['diffusion_pca']['value']:.2f} m (added after the results; intervals {ci(dg['regression'])} and {ci(dg['diffusion_pca'])}). This comparison uses one training run per model, and two seeds of the same model differ by {abs(C['per_seed']['seed_0']['H2']['value'] - C['per_seed']['seed_1']['H2']['value']):.2f} m on the H2 gap, so the difference in data gain is a hint, not a finding.

![data](figures/v1/04_data.png)

Guidance weights on the test set (cars, seed 0, relative to unguided seed 0): {", ".join(f"w = {w}: off-road {pr(v['offroad_relative_change'])}, minADE {pr(v['minADE_8_relative_change'])}" for w, v in g01.items())}.

![guidance](figures/v1/03_guidance.png)

## Choices made on the dev set (5 validation shards, before the test set was scored)

- Aggregation threshold from {{1, 2, 4}} m: dev minFDE at 8 s {tau_rows}. The rule picked {ch['tau']:g} m, the edge of the grid, so a wider threshold might have been better still.
- Guidance weight, rule "largest weight whose dev minADE is at most 2% worse than unguided" (seed 0):

| Weight | Dev minADE change (all road users) | Dev off-road change (cars) |
|---|---|---|
{gw_rows}

## What the models are

All learned models share one scene encoder: the target's 1.1 s history, up to 32 nearest road users, up to 128 nearby map segments and traffic light states, in the target's own frame, through a 3-layer transformer (128 dimensions). Same 20,000 training steps (batch 256, AdamW) for every model, about 2 hours each on an M1 Max.

- **Regression:** 6 learned queries decode 6 full 8 s paths and scores, trained winner-take-all.
- **Diffusion, PCA:** EDM-style diffusion (Karras et al. 2022) on 10 whitened PCA coefficients of the 8 s path, a transformer denoiser conditioned on the scene, a 32-step Heun sampler, 64 samples per road user, reduced to 6 by greedy aggregation.
- **Diffusion, raw:** the same on the 160 raw coordinates.
- **Guidance:** at each sampling step, the denoised estimate is nudged down the gradient of an off-road cost (how far predicted points lie beyond 3 m from a lane center), with MotionDiffuser's clipping. Cars only.

## Viewer

`viewer/index.html` opens in a browser and shows 40 test scenes (chosen by a fixed rule before looking at errors) with the map, the past, what happened, all 64 diffusion samples and every model's 6 predictions, with an 8 s playback.

![examples](figures/05_examples.png)

## How to run

On a Mac with Apple silicon (or any machine with PyTorch), after accepting the Waymo Open Dataset license and with about 30 GB free:

```
bash run_mac.sh          # environment, Google sign-in, download, preparation; after a speed check it waits for a file named GO
touch GO                 # in another terminal, to start training, dev choices and test scoring
python src/analyze.py    # results.json
python src/export_viewer.py && python src/make_figures.py
python src/build_readme.py && python src/build_post.py
python -m pytest -q tests
```

Model weights (`runs/*/model.pt`) are not committed, so `export_viewer.py` needs a training run first; `viewer/scenes.js` is committed. Data version and shards: `data/SOURCE.md`.

Test scoring took {secs['diffusion_pca_s0'] / 3600:.1f} h for the guided PCA model with two guidance weights and about {secs['diffusion_raw_s0'] / 3600:.1f} h for each unguided diffusion model on an M1 Max.

## Correction to the pre-registration

The first paragraph of prereg.md compares MotionDiffuser to Tesla's "Reality View" in FSD v15. I could not verify how that feature works, so that comparison should be ignored. The pre-registration is left unedited because it is the committed record.

## Deviations from the plan

- Training length: set by a fixed rule committed before training (8 runs in about 16 hours at the measured speed), giving 20,000 steps.
- Training uses the {meta['regression_s0']['train_agents']:,} road users whose position at 8 s is known (of 87,312); gaps inside a path are filled by linear interpolation for the diffusion target only.
- Guidance weight chosen on seed 0 only (to save 3.5 hours). The 2% rule averaged minADE over all road users, while guidance acts only on cars, so the dev accuracy cost understates the cost for cars ({100 * ch['guide_dev_table']['0.3']['minADE_8_change']:.1f}% on dev against {100 * g01['0.3']['minADE_8_relative_change']['value']:.1f}% for cars on test at w = 0.3).
- On the test set, the neighbor guidance weight (0.3) was scored for seed 0 only; there is no weight below 0.1 in the grid.
- Guidance is computed for car rows only; other rows had zero cost already, so results are unchanged (guided and unguided non-car rows are identical on the test set). A version that used every other lane point existed in the repository for three hours on December 1 but never ran: the dev guidance runs had started earlier with the full-lane version, and the Mac's evaluate.py still had that version's hash when it was replaced.
- Added after the results: miss and minFDE differences by speed, horizon and type with intervals, aggregated against random samples by type, and the data-size comparison. Guidance weights are compared on seed 0 against seed 0.
- Data: Motion Dataset v1.3.1 (October 2025), the newest version, scenario format.
- The PCA basis was fitted on all {meta['regression_s0']['train_agents']:,} training paths, not the 100,000 in the plan, because fewer were available.
- No early stopping was used: every model ran the fixed number of steps and the last checkpoint was scored.

## Limits

- Laptop scale: about 4% of the training data, a 128-dimension model, 20,000 steps. The numbers are far from the Waymo leaderboards and are not a reproduction of the paper's.
- 20,000 steps of 256 is about 76 passes over the training set, and the half-data regression model reached a lower training loss than the full one while testing worse, so the models look short of data rather than of steps. Why diffusion gained less from more data is not known; I did not run longer or larger models.
- Two seeds per model is thin. The intervals cover which test scenes were drawn, not training randomness.
- No mAP (the challenge's ranking metric) and metrics are computed at 10 Hz rather than the challenge's 2 Hz sampling of the path.
- One road user at a time; the paper's headline results are for joint prediction of interacting pairs.
- The off-road measure is mine (distance to lane centers), not Waymo's, and it flags {100 * C['truth_offroad_vehicles']['value']:.1f}% of real car positions.

## Files

`prereg.md` the plan. `src/data.py` reads scenario protos without TensorFlow. `src/model.py` models. `src/train.py`, `src/evaluate.py`, `src/choose_on_dev.py`, `src/analyze.py`. `results/test_metrics.npz` per-road-user metrics for every model. `results.json` every number above. `runs/*/meta.json, log.csv` training logs.

## Credits

Chiyu Max Jiang, Andre Cornman, Cheolho Park, Ben Sapp, Yin Zhou and Dragomir Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion" (CVPR 2023). Waymo Open Motion Dataset (Ettinger et al., ICCV 2021), used under the Waymo Open Dataset license (non-commercial). Tero Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022). Balakrishnan Varadarajan et al., "MultiPath++" (ICRA 2022).
"""
    (ROOT / "README.md").write_text(text)
    print("README written,", len(text.split()), "words")


if __name__ == "__main__":
    main()
