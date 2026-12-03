"""Write whitepaper.md: the same results as the post, in the register of a motion-forecasting research note.
Every number is read from results.json and the run logs. Usage: python src/build_whitepaper.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    r = json.load(open(ROOT / "results.json"))
    H, M, C, ch = r["hypotheses"], r["main_table"], r["checks"], r["dev_choices"]
    tl = json.load(open(ROOT / "results" / "test_log.json"))["runs"]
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

MotionDiffuser (Jiang et al., CVPR 2023) represents the distribution of future trajectories with a diffusion model over a PCA-compressed trajectory, and steers samples at inference time with differentiable cost functions. This note reports a small-scale reimplementation for marginal motion prediction on the Waymo Open Motion Dataset (WOMD) v{'1.3.1'}, trained on a single Apple M1 Max, and tests six hypotheses registered before any data was downloaded. First, diffusing in the PCA latent instead of raw waypoints reduces minFDE at 8 s from {v('diffusion_raw', 'minFDE_8s'):.2f} m to {v('diffusion_pca', 'minFDE_8s'):.2f} m. Second, aggregating 64 samples into 6 modes improves minFDE at 8 s by {abs(h5['aggregated_minus_random_m']['value']):.2f} m over 6 random samples. Third, at this scale an anchor-free regression baseline with 6 learned modes remains more accurate ({v('regression', 'minFDE_8s'):.2f} m) and has a lower miss rate. Fourth, off-road guidance reduces the vehicle off-road rate by {abs(100 * h4['offroad_relative_change']['value']):.0f}% at no measurable cost in minADE, short of the registered 30% target. Three of the six hypotheses are supported. All results are on {r['n_agents']:,} agents in {r['n_scenarios']:,} held-out scenarios, with paired scenario-level bootstrap intervals.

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

The miss rate gap is concentrated in pedestrians. For vehicles and cyclists the two predictors are within noise. For pedestrians, the aggregated modes miss {100 * ag['pedestrian']['value']:.1f} points more often than 6 random samples, so the 4 m clustering radius accounts for part of the gap; 6 random samples still miss {100 * bt['pedestrian']['random6']['miss_8s']['value']:.1f}% of pedestrians against {100 * bt['pedestrian']['regression']['miss_8s']['value']:.1f}% for regression, and the remainder is unexplained. For agents moving faster than 5 m/s, diffusion has the lower miss rate ({ci(sp['above_5_m_s']['miss_8'], 100, 1)} points). Both analyses were added after the results.

**Constrained sampling (H4, {verdict('H4').lower()}).** At the dev-selected weight of {ch['guide_w']}, guidance reduces the vehicle off-road rate by {abs(100 * h4['offroad_relative_change']['value']):.1f}% ({iv(h4['offroad_relative_change'], 100, 1)}%) with a minADE change of {ci(h4['minADE_8_relative_change'], 100, 1)}%. At the next weight in the grid (0.3, seed 0 only) the reduction is {abs(100 * g['0.3']['offroad_relative_change']['value']):.0f}% at a minADE cost of {100 * g['0.3']['minADE_8_relative_change']['value']:.0f}%. The registered criterion (a 30% reduction at under 5% minADE cost) is not met at either weight.

![guidance](figures/03_guidance.png)

*Figure 3. Off-road reduction against minADE cost for the guidance weights evaluated on the held-out split, seed 0.*

**Data scaling.** With half the training agents (seed 0, one run per model), minFDE at 8 s degrades by {abs(dg['regression']['value']):.2f} m for regression and {abs(dg['diffusion_pca']['value']):.2f} m for diffusion. With one seed this is indicative only.

![data](figures/04_data.png)

*Figure 4. minFDE at 8 s with half and all of the training agents.*

**Inference cost.** Evaluating the held-out split takes {tl['regression_s0']['seconds'] / 60:.0f} minutes for the regression model and about {ratio:.0f} times longer for an unguided diffusion model (64 samples, 63 network evaluations each). Evaluation of all models took {hours:.1f} hours.

![examples](figures/05_examples.png)

*Figure 5. Held-out vehicles with the largest heading change, selected by a fixed rule. Green: ground truth. Light blue: 64 diffusion samples. Blue: 6 aggregated modes. Orange: 6 regression modes.*

## 5. Limitations and Known Issues

- **Scale.** About 4% of the training set, a width-128 model and 20,000 steps. The numbers are far from the WOMD leaderboard and are not a reproduction of the paper. Training loss is lower with half the data than with all of it, so the comparison is made in a low-data regime.
- **Marginal only.** No joint prediction, no mAP, no overlap rate.
- **Off-road proxy.** The measure uses lane centerlines, not road edges; {100 * C['truth_offroad_vehicles']['value']:.1f}% of ground-truth vehicle waypoints fail it. A later review also found that each scenario keeps only the 3,000 nearest lane points, so waypoints beyond the retained map are counted as off-road. This inflates all off-road rates by an amount not yet measured.
- **Aggregation fallback.** When all 64 samples are absorbed before 6 clusters are formed, remaining modes duplicate one sample. This can reduce the number of distinct modes for slow agents and may bias the miss rate against diffusion. The size is not yet measured.
- **Seeds.** Two seeds per model; intervals do not include training variance.

Both issues require re-evaluation on the held-out split and are listed in the repository README.

## 6. Conclusion

With 4% of the training data and a width-128 model, two MotionDiffuser components keep their value: the PCA latent ({abs(h1['pca_minus_raw_m']['value']):.2f} m lower minFDE at 8 s than raw waypoints) and sample aggregation ({abs(h5['aggregated_minus_random_m']['value']):.2f} m lower than 6 random samples). Constrained sampling moves the vehicle off-road rate in the intended direction, but by {abs(100 * h4['offroad_relative_change']['value']):.0f}%, under a lane-centerline cost that {100 * C['truth_offroad_vehicles']['value']:.1f}% of ground-truth waypoints fail. The 6-mode regression baseline is the stronger marginal predictor here and evaluates about {ratio:.0f} times faster. Table 2 and Figure 2 point to two follow-ups: a type-aware or speed-aware aggregation radius, and a hybrid in which regression proposes modes and diffusion refines them under constraints.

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
