# MotionDiffuser at Laptop Scale: A Marginal Motion Prediction Study on the Waymo Open Motion Dataset

*Faycal Zouine. Independent work, not affiliated with Waymo. Code, pre-registration and per-agent outputs: [github.com/ZFayFay/waymo-motion-diffusion](https://github.com/ZFayFay/waymo-motion-diffusion)*

## Abstract

MotionDiffuser (Jiang et al., CVPR 2023) represents the distribution of future trajectories with a diffusion model over a PCA-compressed trajectory, and steers samples at inference time with differentiable cost functions. This note reports a small-scale reimplementation for marginal motion prediction on the Waymo Open Motion Dataset (WOMD) v1.3.1, trained on a single Apple M1 Max, and tests six hypotheses registered before any data was downloaded. First, diffusing in the PCA latent instead of raw waypoints reduces minFDE at 8 s from 6.14 m to 3.81 m. Second, aggregating 64 samples into 6 modes improves minFDE at 8 s by 0.96 m over 6 random samples. Third, at this scale an anchor-free regression baseline with 6 learned modes remains more accurate (3.39 m) and has a lower miss rate. Fourth, off-road guidance reduces the vehicle off-road rate by 35% at a 3.1% cost in minADE, which meets the registered criterion. Four of the six hypotheses are supported. The evaluation was run twice: the second run fixes two scoring defects found in review and changes one verdict (Section 5). All results are on 32,110 agents in 7,401 held-out scenarios, with paired scenario-level bootstrap intervals.

## 1. Overview

On the held-out split used here, extrapolating each agent at constant velocity is off by 26.0 m at 8 s, and the same 1 s history is often followed by different maneuvers. Predictors therefore output several trajectories per agent, and WOMD scores the best of 6. Regression models learn those 6 modes directly. Diffusion models sample from the distribution of futures, 64 times per agent in this study, and reduce the samples to 6 modes afterwards. MotionDiffuser makes two design choices that this study isolates. The first is the compressed trajectory representation via PCA. The second is constrained sampling, which adds the gradient of a differentiable cost to the denoising process and needs no retraining.

The question is whether either choice survives a cut to about 4% of the training data and one laptop GPU, and how the diffusion predictor then compares with a regression baseline that shares its scene encoder and its 20,000 training steps. The setting is marginal prediction of single agents; the paper's headline results are for joint prediction of interacting agents and are out of scope here.

## 2. Approach

**Scene encoder.** All learned models share one encoder: a 3-layer transformer of width 128 over the agent history (1 s at 10 Hz), up to 32 context agents, 128 map polyline segments and 16 traffic signal states, in an agent-centric frame.

**Regression baseline.** Six mode queries decode six 8 s trajectories and their scores, trained with a winner-take-all loss. No anchors are used.

**Diffusion in the PCA latent.** The 8 s future (80 waypoints) is projected on 10 whitened PCA components, which retain 99.998% of the variance of training trajectories. The denoiser follows the EDM formulation (Karras et al., 2022) and is conditioned on the scene encoding. Sampling uses a 32-step Heun solver. A raw-waypoint variant diffuses the 160 coordinates directly and is otherwise identical.

**Mode aggregation.** For each agent, 64 samples are reduced to 6 modes by greedy clustering on the endpoint (as in MultiPath++, Varadarajan et al., 2022). The clustering radius is selected on the dev split from {1, 2, 4} m and is 4 m.

**Constrained sampling.** For vehicles, the cost is the distance of each predicted waypoint beyond 3 m from the nearest lane centerline point. Its gradient is applied to the denoised estimate at every step, with clipping. The guidance weight is selected on the dev split.

## 3. Experimental Setup

**Data.** WOMD v1.3.1, scenario format. Training uses 67,283 agents from 40 training shards, about 4% of the training set, restricted to agents in `tracks_to_predict` with a valid position at 8 s. Validation shards 0 to 4 form the dev split, used for every tuning decision. Validation shards 5 to 29 form the held-out split reported here: 27,665 vehicles, 3,536 pedestrians and 909 cyclists.

**Training.** Each model is trained for 20,000 steps at batch size 256, about two hours on the M1 Max GPU. Diffusion and regression models are trained with two seeds and results are averaged.

**Metrics.** minADE, minFDE and miss rate over 6 modes at 3, 5 and 8 s, with the WOMD miss definition (lateral and longitudinal thresholds scaled by initial speed). The off-road rate is the share of predicted vehicle waypoints more than 3 m from any lane centerline point. Metrics are pooled over agents and computed at 10 Hz; the WOMD challenge averages over agent types and reports mAP, which is not computed here. Intervals are 95% paired bootstrap intervals over scenarios (2,000 resamples).

## 4. Results

**Table 1.** Marginal motion prediction on the held-out split. Lower is better in every column. Off-road is computed for vehicles only.

| Model | minADE 8 s (m) | minFDE 3 s (m) | minFDE 5 s (m) | minFDE 8 s (m) | Miss rate 8 s (%) | Off-road (%) |
|---|---|---|---|---|---|---|
| Constant velocity | 9.55 | 4.75 | 12.10 | 26.00 | 90.9 | 10.1 |
| Regression, 6 modes | 1.46 | 0.70 | 1.57 | 3.39 | 33.5 | 4.4 |
| Diffusion, raw waypoints | 2.44 | 1.19 | 2.98 | 6.14 | 53.2 | 9.1 |
| Diffusion, PCA latent | 1.63 | 0.81 | 1.84 | 3.81 | 34.5 | 5.2 |
| &nbsp;&nbsp;with 6 random samples, no aggregation | 1.99 | 0.89 | 2.19 | 4.77 | 43.5 | 5.8 |
| &nbsp;&nbsp;with off-road guidance (w = 0.3) | 1.68 | 0.84 | 1.91 | 3.92 | 35.3 | 3.4 |

![accuracy](figures/01_accuracy.png)

*Figure 1. minFDE at 8 s for each model. Bars are means over two seeds; intervals are scenario-level bootstrap intervals.*

**PCA latent versus raw waypoints (H1, supported).** The PCA latent reduces minFDE at 8 s by 2.33 m (95% interval [-2.40, -2.26] m). The compressed representation is the largest single effect in the study.

**Aggregation versus random samples (H5, supported).** Aggregated modes improve minFDE at 8 s by 0.96 m over 6 random samples (95% interval [-0.99, -0.92] m).

**Diffusion versus regression (H2 and H3, not supported).** The regression baseline has lower minFDE at 8 s by 0.42 m (95% interval [+0.38, +0.46] m) and a lower miss rate by 1.1 points (95% interval [+0.7, +1.5]). The sign holds for every agent type, every horizon and both seeds. The two seeds differ by 0.16 m on this gap, more than the width of the bootstrap interval, which reflects scenario sampling only.

**Table 2.** Breakdown by agent type at 8 s. The last column is the miss rate of diffusion minus regression, in points.

| Agent type | Agents | minFDE regression (m) | minFDE diffusion (m) | Miss regression (%) | Miss diffusion (%) | Difference [95% interval] |
|---|---|---|---|---|---|---|
| Vehicle | 20,937 | 3.63 | 4.09 | 35.5 | 35.8 | +0.2 [-0.2, +0.7] |
| Pedestrian | 2,718 | 1.59 | 1.79 | 16.5 | 24.0 | +7.5 [+6.2, +8.8] |
| Cyclist | 731 | 3.26 | 3.42 | 37.6 | 38.4 | +0.8 [-1.8, +3.6] |

![miss](figures/02_miss_gaps.png)

*Figure 2. Miss rate difference, diffusion minus regression, by horizon and by speed. Negative values favor diffusion.*

The miss rate gap is concentrated in pedestrians. For vehicles and cyclists the two predictors are within noise. For pedestrians, aggregation neither helps nor hurts the miss rate (+0.1 [-1.1, +1.2] points against 6 random samples), while it lowers it for vehicles (-10.2 points) and cyclists (-6.0 points). Six random samples miss 23.9% of pedestrians against 16.5% for regression, so the pedestrian gap sits in the sampler, not in the aggregation, and its cause is not identified. For agents moving faster than 5 m/s, diffusion has the lower miss rate (-0.9 [-1.4, -0.3] points). Both analyses were added after the results.

**Constrained sampling (H4, supported).** At the dev-selected weight of 0.3, guidance reduces the vehicle off-road rate by 35.1% (95% interval [-36.3, -33.9]%) with a minADE change of +3.1 [+2.5, +3.7]%. The registered criterion (a 30% reduction at under 5% minADE cost) is met. The usable range is narrow. On seed 0, the weight below (0.1) gives a 15% reduction at no minADE cost, and the weight above (1.0) gives 36% at a 35% minADE cost.

![guidance](figures/03_guidance.png)

*Figure 3. Off-road reduction against minADE cost for the guidance weights evaluated on the held-out split, seed 0.*

**Data scaling.** With half the training agents (seed 0, one run per model), minFDE at 8 s degrades by 0.54 m for regression and 0.16 m for diffusion. With one seed this is indicative only.

![data](figures/04_data.png)

*Figure 4. minFDE at 8 s with half and all of the training agents.*

**Inference cost.** Evaluating the held-out split takes 2 minutes for the regression model and about 34 times longer for an unguided diffusion model (64 samples, 63 network evaluations each). Evaluation of all models took 13.2 hours.

![examples](figures/05_examples.png)

*Figure 5. Held-out vehicles with the largest heading change, selected by a fixed rule, with samples and modes from the first evaluation. Green: ground truth. Light blue: 64 diffusion samples. Blue: 6 aggregated modes. Orange: 6 regression modes.*

## 5. Evaluation History and Limitations

The held-out split was evaluated twice. A review of the first evaluation found two defects in the scoring code. The fixes and the plan for a second evaluation were committed before it was run (`prereg_v2.md`); hypotheses, pass rules, models, splits, seeds and selection grids were unchanged, and no model was retrained. All numbers above are from the second evaluation.

- **Off-road rate.** Each scenario stores the 3,000 lane centerline points nearest the agent. The first evaluation counted waypoints beyond the stored map as off-road. The second scores only waypoints inside it, which is 99.1% of the diffusion model's vehicle waypoints, and the guidance cost ignores the rest.
- **Aggregation.** When all 64 samples were assigned before 6 clusters existed, the first evaluation duplicated one sample. The second fills the remaining modes with the sample whose endpoint is farthest from the modes already selected.

**Table 3.** First and second evaluation. Each row is the registered comparison; negative values favor the first-named method. Intervals are for the second evaluation.

| Hypothesis | First evaluation | Second evaluation [95% interval] | Verdict |
|---|---|---|---|
| H1. PCA latent vs raw waypoints, minFDE 8 s | -2.31 m | -2.33 m [-2.40, -2.26] | Supported |
| H2. Diffusion vs regression, minFDE 8 s | +0.44 m | +0.42 m [+0.38, +0.46] | Not supported |
| H3. Diffusion vs regression, miss rate 8 s | +1.48 pts | +1.07 pts [+0.65, +1.48] | Not supported |
| H4. Guidance, vehicle off-road rate | -15.97% | -35.05% [-36.30, -33.85] | Supported (changed) |
| H5. Aggregation vs 6 random samples, minFDE 8 s | -0.94 m | -0.96 m [-0.99, -0.92] | Supported |

One verdict changed. With the corrected off-road cost, the dev split selects a guidance weight of 0.3 instead of 0.1, and H4 is supported. Because this verdict changed on a second look at the held-out split, it carries less weight than the five that did not move.

Remaining limitations:

- **Scale.** About 4% of the training set, a width-128 model and 20,000 steps. The numbers are far from the WOMD leaderboard and are not a reproduction of the paper. Training loss is lower with half the data than with all of it, so the comparison is made in a low-data regime.
- **Marginal only.** No joint prediction, no mAP, no overlap rate.
- **Off-road proxy.** The measure uses lane centerlines, not road edges; 3.0% of ground-truth vehicle waypoints fail it.
- **Seeds.** Two seeds per model; intervals do not include training variance.

## 6. Conclusion

With 4% of the training data and a width-128 model, three MotionDiffuser components keep their value: the PCA latent (2.33 m lower minFDE at 8 s than raw waypoints), sample aggregation (0.96 m lower than 6 random samples) and constrained sampling. Constrained sampling reduces the vehicle off-road rate by 35% at a 3.1% minADE cost, within a narrow range of guidance weights and under a lane-centerline cost that 3.0% of ground-truth waypoints fail. The 6-mode regression baseline is the stronger marginal predictor here and evaluates about 34 times faster. Two follow-ups come out of Table 2: a trajectory basis fitted per agent type, since a single PCA basis is fitted on vehicles, pedestrians and cyclists together and the pedestrian gap sits in the sampler; and a hybrid in which regression proposes modes and diffusion refines them under constraints.

## References

- C. Jiang, A. Cornman, C. Park, B. Sapp, Y. Zhou, D. Anguelov. MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion. CVPR 2023.
- S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV 2021. Used under the dataset's non-commercial license.
- T. Karras, M. Aittala, T. Aila, S. Laine. Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022.
- B. Varadarajan et al. MultiPath++: Efficient Information Fusion and Trajectory Aggregation for Behavior Prediction. ICRA 2022.
