"""Write whitepaper.md: the same results as the post, in the register of a motion-forecasting research note.
Every number is read from results.json and the run logs. Usage: python src/build_whitepaper.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    r = json.load(open(ROOT / "results_v2.json"))          # second evaluation (prereg_v2.md)
    r1 = json.load(open(ROOT / "results.json"))            # first evaluation, for Table 3
    z2 = np.load(ROOT / "results" / "test_v2_metrics.npz", allow_pickle=True)
    covered = float(np.mean([np.nanmean(z2[f"diffusion_pca_s{k}:main__offroad_covered"]) for k in (0, 1)]))
    H, M, C, ch = r["hypotheses"], r["main_table"], r["checks"], r["dev_choices"]
    tl = json.load(open(ROOT / "results" / "test_v2_log.json"))["runs"]
    meta = json.load(open(ROOT / "runs" / "diffusion_pca_s0" / "meta.json"))
    basis, n_train, n_files = meta["basis"], meta["train_agents"], len(meta["train_files"])
    at = r["agent_types"]
    v = lambda k, m: M[k][m]["value"]
    ci = lambda e, s=1, d=2: f"{s * e['value']:+.{d}f} [{s * e['ci95'][0]:+.{d}f}, {s * e['ci95'][1]:+.{d}f}]"
    iv = lambda e, s=1, d=2: f"95% interval [{s * e['ci95'][0]:+.{d}f}, {s * e['ci95'][1]:+.{d}f}]"
    g, bt = C["guidance_weights_seed0"], C["by_type"]
    mt, ag = C["by_type_diffusion_minus_regression_miss_8"], C["by_type_aggregated_minus_random6_miss_8"]
    sp, dg, ps = C["by_speed_diffusion_minus_regression"], C["data_gain_full_minus_half_minFDE_8"], C["per_seed"]
    h1, h2, h3, h4, h5 = (H[k] for k in ("H1", "H2", "H3", "H4", "H5"))
    hours = sum(x["seconds"] for x in tl.values()) / 3600
    ratio = tl["diffusion_raw_s0"]["seconds"] / tl["regression_s0"]["seconds"]
    n_sup = {3: 'Three', 4: 'Four', 5: 'Five'}[sum(h['pass'] for h in H.values())]
    gw = sorted(g, key=float)
    assert H['H4']['pass'] and ch['guide_w'] == 0.3 and gw == ['0.1', '0.3', '1']
    assert ag['pedestrian']['ci95'][0] < 0 < ag['pedestrian']['ci95'][1] and ag['vehicle']['ci95'][1] < 0 and ag['cyclist']['ci95'][1] < 0
    H1v = r1["hypotheses"]
    key = [("H1", "pca_minus_raw_m", 1, " m", "PCA latent vs raw waypoints, minFDE 8 s"), ("H2", "diffusion_minus_regression_m", 1, " m", "Diffusion vs regression, minFDE 8 s"),
           ("H3", "diffusion_minus_regression", 100, " pts", "Diffusion vs regression, miss rate 8 s"), ("H4", "offroad_relative_change", 100, "%", "Guidance, vehicle off-road rate"),
           ("H5", "aggregated_minus_random_m", 1, " m", "Aggregation vs 6 random samples, minFDE 8 s")]
    t3 = "\n".join(f"| {k}. {name} | {sc * H1v[k][f]['value']:+.2f}{u} | {sc * H[k][f]['value']:+.2f}{u} [{sc * H[k][f]['ci95'][0]:+.2f}, {sc * H[k][f]['ci95'][1]:+.2f}] | "
                   f"{'Supported' if H[k]['pass'] else 'Not supported'}{'' if H[k]['pass'] == H1v[k]['pass'] else ' (changed)'} |" for k, f, sc, u, name in key)
    verdict = lambda k: "Supported" if H[k]["pass"] else "Not supported"
    names = [("constvel", "Constant velocity"), ("regression", "Regression, 6 modes"), ("diffusion_raw", "Diffusion, raw waypoints"),
             ("diffusion_pca", "Diffusion, PCA latent"), ("random6", "&nbsp;&nbsp;with 6 random samples, no aggregation"),
             ("guided", f"&nbsp;&nbsp;with off-road guidance (w = {ch['guide_w']})")]
    rows = "\n".join(f"| {n} | {v(k, 'minADE_8s'):.2f} | {v(k, 'minFDE_3s'):.2f} | {v(k, 'minFDE_5s'):.2f} | {v(k, 'minFDE_8s'):.2f} | "
                     f"{100 * v(k, 'miss_8s'):.1f} | {100 * v(k, 'offroad_vehicles'):.1f} |" for k, n in names)
    trow = "\n".join(f"| {t.capitalize()} | {bt[t]['regression']['minFDE_8s']['n_agents']:,} | {bt[t]['regression']['minFDE_8s']['value']:.2f} | "
                     f"{bt[t]['diffusion_pca']['minFDE_8s']['value']:.2f} | {100 * bt[t]['regression']['miss_8s']['value']:.1f} | "
                     f"{100 * bt[t]['diffusion_pca']['miss_8s']['value']:.1f} | {ci(mt[t], 100, 1)} |" for t in ("vehicle", "pedestrian", "cyclist"))

    text = f"""# MotionDiffuser at Laptop Scale: A Marginal Motion Prediction Study on the Waymo Open Motion Dataset

*Faycal Zouine. Independent work, not affiliated with Waymo. Code, pre-registration and per-agent outputs: [github.com/ZFayFay/waymo-motion-diffusion](https://github.com/ZFayFay/waymo-motion-diffusion)*

## Abstract

MotionDiffuser (Jiang et al., CVPR 2023) represents the distribution of future trajectories with a diffusion model over a PCA-compressed trajectory, and steers samples at inference time with differentiable cost functions. This note reports a small-scale reimplementation for marginal motion prediction on the Waymo Open Motion Dataset (WOMD) v{'1.3.1'}, trained on a single Apple M1 Max, and tests six hypotheses registered before any data was downloaded. First, diffusing in the PCA latent instead of raw waypoints reduces minFDE at 8 s from {v('diffusion_raw', 'minFDE_8s'):.2f} m to {v('diffusion_pca', 'minFDE_8s'):.2f} m. Second, aggregating 64 samples into 6 modes improves minFDE at 8 s by {abs(h5['aggregated_minus_random_m']['value']):.2f} m over 6 random samples. Third, at this scale an anchor-free regression baseline with 6 learned modes remains more accurate ({v('regression', 'minFDE_8s'):.2f} m) and has a lower miss rate. Fourth, off-road guidance reduces the vehicle off-road rate by {abs(100 * h4['offroad_relative_change']['value']):.0f}% at a {100 * h4['minADE_8_relative_change']['value']:.1f}% cost in minADE, which meets the registered criterion. {n_sup} of the six hypotheses are supported. The evaluation was run twice: the second run fixes two scoring defects found in review and changes one verdict (Section 5). All results are on {r['n_agents']:,} agents in {r['n_scenarios']:,} held-out scenarios, with paired scenario-level bootstrap intervals.

## 1. Overview

On the held-out split used here, extrapolating each agent at constant velocity is off by {v('constvel', 'minFDE_8s'):.1f} m at 8 s, and the same 1 s history is often followed by different maneuvers. Predictors therefore output several trajectories per agent, and WOMD scores the best of 6. Regression models learn those 6 modes directly. Diffusion models sample from the distribution of futures, 64 times per agent in this study, and reduce the samples to 6 modes afterwards. MotionDiffuser makes two design choices that this study isolates. The first is the compressed trajectory representation via PCA. The second is constrained sampling, which adds the gradient of a differentiable cost to the denoising process and needs no retraining.

The question is whether either choice survives a cut to about 4% of the training data and one laptop GPU, and how the diffusion predictor then compares with a regression baseline that shares its scene encoder and its 20,000 training steps. The setting is marginal prediction of single agents; the paper's headline results are for joint prediction of interacting agents and are out of scope here.

## 2. Approach

**Scene encoder.** All learned models share one encoder: a 3-layer transformer of width 128 over the agent history (1 s at 10 Hz), up to 32 context agents, 128 map polyline segments and 16 traffic signal states, in an agent-centric frame.

**Regression baseline.** Six mode queries decode six 8 s trajectories and their scores, trained with a winner-take-all loss. No anchors are used.

**Diffusion in the PCA latent.** The 8 s future (80 waypoints) is projected on 10 whitened PCA components, which retain {100 * basis['explained']:.3f}% of the variance of training trajectories. The denoiser follows the EDM formulation (Karras et al., 2022) and is conditioned on the scene encoding. Sampling uses a 32-step Heun solver. A raw-waypoint variant diffuses the 160 coordinates directly and is otherwise identical.

**Mode aggregation.** For each agent, 64 samples are reduced to 6 modes by greedy clustering on the endpoint (as in MultiPath++, Varadarajan et al., 2022). The clustering radius is selected on the dev split from {{1, 2, 4}} m and is {ch['tau']:.0f} m.

**Constrained sampling.** For vehicles, the cost is the distance of each predicted waypoint beyond 3 m from the nearest lane centerline point. Its gradient is applied to the denoised estimate at every step, with clipping. The guidance weight is selected on the dev split.

## 3. Experimental Setup

**Data.** WOMD v1.3.1, scenario format. Training uses {n_train:,} agents from {n_files} training shards, about 4% of the training set, restricted to agents in `tracks_to_predict` with a valid position at 8 s. Validation shards 0 to 4 form the dev split, used for every tuning decision. Validation shards 5 to 29 form the held-out split reported here: {at['vehicle']:,} vehicles, {at['pedestrian']:,} pedestrians and {at['cyclist']:,} cyclists.

**Training.** Each model is trained for 20,000 steps at batch size 256, about two hours on the M1 Max GPU. Diffusion and regression models are trained with two seeds and results are averaged.

**Metrics.** minADE, minFDE and miss rate over 6 modes at 3, 5 and 8 s, with the WOMD miss definition (lateral and longitudinal thresholds scaled by initial speed). The off-road rate is the share of predicted vehicle waypoints more than 3 m from any lane centerline point. Metrics are pooled over agents and computed at 10 Hz; the WOMD challenge averages over agent types and reports mAP, which is not computed here. Intervals are 95% paired bootstrap intervals over scenarios (2,000 resamples).

## 4. Results

**Table 1.** Marginal motion prediction on the held-out split. Lower is better in every column. Off-road is computed for vehicles only.

| Model | minADE 8 s (m) | minFDE 3 s (m) | minFDE 5 s (m) | minFDE 8 s (m) | Miss rate 8 s (%) | Off-road (%) |
|---|---|---|---|---|---|---|
{rows}

![accuracy](figures/01_accuracy.png)

*Figure 1. minFDE at 8 s for each model. Bars are means over two seeds; intervals are scenario-level bootstrap intervals.*

**PCA latent versus raw waypoints (H1, {verdict('H1').lower()}).** The PCA latent reduces minFDE at 8 s by {abs(h1['pca_minus_raw_m']['value']):.2f} m ({iv(h1['pca_minus_raw_m'])} m). The compressed representation is the largest single effect in the study.

**Aggregation versus random samples (H5, {verdict('H5').lower()}).** Aggregated modes improve minFDE at 8 s by {abs(h5['aggregated_minus_random_m']['value']):.2f} m over 6 random samples ({iv(h5['aggregated_minus_random_m'])} m).

**Diffusion versus regression (H2 and H3, {verdict('H2').lower()}).** The regression baseline has lower minFDE at 8 s by {h2['diffusion_minus_regression_m']['value']:.2f} m ({iv(h2['diffusion_minus_regression_m'])} m) and a lower miss rate by {100 * h3['diffusion_minus_regression']['value']:.1f} points ({iv(h3['diffusion_minus_regression'], 100, 1)}). The sign holds for every agent type, every horizon and both seeds. The two seeds differ by {abs(ps['seed_0']['H2']['value'] - ps['seed_1']['H2']['value']):.2f} m on this gap, more than the width of the bootstrap interval, which reflects scenario sampling only.

**Table 2.** Breakdown by agent type at 8 s. The last column is the miss rate of diffusion minus regression, in points.

| Agent type | Agents | minFDE regression (m) | minFDE diffusion (m) | Miss regression (%) | Miss diffusion (%) | Difference [95% interval] |
|---|---|---|---|---|---|---|
{trow}

![miss](figures/02_miss_gaps.png)

*Figure 2. Miss rate difference, diffusion minus regression, by horizon and by speed. Negative values favor diffusion.*

The miss rate gap is concentrated in pedestrians. For vehicles and cyclists the two predictors are within noise. For pedestrians, aggregation neither helps nor hurts the miss rate ({ci(ag['pedestrian'], 100, 1)} points against 6 random samples), while it lowers it for vehicles ({100 * ag['vehicle']['value']:+.1f} points) and cyclists ({100 * ag['cyclist']['value']:+.1f} points). Six random samples miss {100 * bt['pedestrian']['random6']['miss_8s']['value']:.1f}% of pedestrians against {100 * bt['pedestrian']['regression']['miss_8s']['value']:.1f}% for regression, so the pedestrian gap sits in the sampler, not in the aggregation, and its cause is not identified. For agents moving faster than 5 m/s, diffusion has the lower miss rate ({ci(sp['above_5_m_s']['miss_8'], 100, 1)} points). Both analyses were added after the results.

**Constrained sampling (H4, {verdict('H4').lower()}).** At the dev-selected weight of {ch['guide_w']}, guidance reduces the vehicle off-road rate by {abs(100 * h4['offroad_relative_change']['value']):.1f}% ({iv(h4['offroad_relative_change'], 100, 1)}%) with a minADE change of {ci(h4['minADE_8_relative_change'], 100, 1)}%. The registered criterion (a 30% reduction at under 5% minADE cost) is met. The usable range is narrow. On seed 0, the weight below (0.1) gives a {abs(100 * g['0.1']['offroad_relative_change']['value']):.0f}% reduction at no minADE cost, and the weight above (1.0) gives {abs(100 * g['1']['offroad_relative_change']['value']):.0f}% at a {100 * g['1']['minADE_8_relative_change']['value']:.0f}% minADE cost.

![guidance](figures/03_guidance.png)

*Figure 3. Off-road reduction against minADE cost for the guidance weights evaluated on the held-out split, seed 0.*

**Data scaling.** With half the training agents (seed 0, one run per model), minFDE at 8 s degrades by {abs(dg['regression']['value']):.2f} m for regression and {abs(dg['diffusion_pca']['value']):.2f} m for diffusion. With one seed this is indicative only.

![data](figures/04_data.png)

*Figure 4. minFDE at 8 s with half and all of the training agents.*

**Inference cost.** Evaluating the held-out split takes {tl['regression_s0']['seconds'] / 60:.0f} minutes for the regression model and about {ratio:.0f} times longer for an unguided diffusion model (64 samples, 63 network evaluations each). Evaluation of all models took {hours:.1f} hours.

![examples](figures/05_examples.png)

*Figure 5. Held-out vehicles with the largest heading change, selected by a fixed rule, with samples and modes from the first evaluation. Green: ground truth. Light blue: 64 diffusion samples. Blue: 6 aggregated modes. Orange: 6 regression modes.*

## 5. Evaluation History and Limitations

The held-out split was evaluated twice. A review of the first evaluation found two defects in the scoring code. The fixes and the plan for a second evaluation were committed before it was run (`prereg_v2.md`); hypotheses, pass rules, models, splits, seeds and selection grids were unchanged, and no model was retrained. All numbers above are from the second evaluation.

- **Off-road rate.** Each scenario stores the 3,000 lane centerline points nearest the agent. The first evaluation counted waypoints beyond the stored map as off-road. The second scores only waypoints inside it, which is {100 * covered:.1f}% of the diffusion model's vehicle waypoints, and the guidance cost ignores the rest.
- **Aggregation.** When all 64 samples were assigned before 6 clusters existed, the first evaluation duplicated one sample. The second fills the remaining modes with the sample whose endpoint is farthest from the modes already selected.

**Table 3.** First and second evaluation. Each row is the registered comparison; negative values favor the first-named method. Intervals are for the second evaluation.

| Hypothesis | First evaluation | Second evaluation [95% interval] | Verdict |
|---|---|---|---|
{t3}

One verdict changed. With the corrected off-road cost, the dev split selects a guidance weight of {ch['guide_w']} instead of {r1['dev_choices']['guide_w']}, and H4 is supported. Because this verdict changed on a second look at the held-out split, it carries less weight than the five that did not move.

Remaining limitations:

- **Scale.** About 4% of the training set, a width-128 model and 20,000 steps. The numbers are far from the WOMD leaderboard and are not a reproduction of the paper. Training loss is lower with half the data than with all of it, so the comparison is made in a low-data regime.
- **Marginal only.** No joint prediction, no mAP, no overlap rate.
- **Off-road proxy.** The measure uses lane centerlines, not road edges; {100 * C['truth_offroad_vehicles']['value']:.1f}% of ground-truth vehicle waypoints fail it.
- **Seeds.** Two seeds per model; intervals do not include training variance.

## 6. Conclusion

With 4% of the training data and a width-128 model, three MotionDiffuser components keep their value: the PCA latent ({abs(h1['pca_minus_raw_m']['value']):.2f} m lower minFDE at 8 s than raw waypoints), sample aggregation ({abs(h5['aggregated_minus_random_m']['value']):.2f} m lower than 6 random samples) and constrained sampling. Constrained sampling reduces the vehicle off-road rate by {abs(100 * h4['offroad_relative_change']['value']):.0f}% at a {100 * h4['minADE_8_relative_change']['value']:.1f}% minADE cost, within a narrow range of guidance weights and under a lane-centerline cost that {100 * C['truth_offroad_vehicles']['value']:.1f}% of ground-truth waypoints fail. The 6-mode regression baseline is the stronger marginal predictor here and evaluates about {ratio:.0f} times faster. Two follow-ups come out of Table 2: a trajectory basis fitted per agent type, since a single PCA basis is fitted on vehicles, pedestrians and cyclists together and the pedestrian gap sits in the sampler; and a hybrid in which regression proposes modes and diffusion refines them under constraints.

## References

- C. Jiang, A. Cornman, C. Park, B. Sapp, Y. Zhou, D. Anguelov. MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion. CVPR 2023.
- S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV 2021. Used under the dataset's non-commercial license.
- T. Karras, M. Aittala, T. Aila, S. Laine. Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022.
- B. Varadarajan et al. MultiPath++: Efficient Information Fusion and Trajectory Aggregation for Behavior Prediction. ICRA 2022.
"""
    (ROOT / "whitepaper.md").write_text(text)
    print("whitepaper written,", len(text.split()), "words")


if __name__ == "__main__":
    main()
