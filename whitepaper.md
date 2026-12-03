# MotionDiffuser at Laptop Scale: A Marginal Motion Prediction Study on the Waymo Open Motion Dataset

*Faycal Zouine. Independent work, not affiliated with Waymo. Code, pre-registration and per-agent outputs: [github.com/ZFayFay/waymo-motion-diffusion](https://github.com/ZFayFay/waymo-motion-diffusion)*

## Abstract

MotionDiffuser (Jiang et al., CVPR 2023) represents the distribution of future trajectories with a diffusion model over a PCA-compressed trajectory, and steers samples at inference time with differentiable cost functions. This note reports a small-scale reimplementation for marginal motion prediction on the Waymo Open Motion Dataset (WOMD) v1.3.1, trained on a single Apple M1 Max, and tests six hypotheses registered before any data was downloaded. First, diffusing in the PCA latent instead of raw waypoints reduces minFDE at 8 s from 6.14 m to 3.83 m. Second, aggregating 64 samples into 6 modes improves minFDE at 8 s by 0.94 m over 6 random samples. Third, at this scale an anchor-free regression baseline with 6 learned modes remains more accurate (3.39 m) and has a lower miss rate. Fourth, off-road guidance reduces the vehicle off-road rate by 16% at no measurable cost in minADE, short of the registered 30% target. Three of the six hypotheses are supported. All results are on 32,110 agents in 7,401 held-out scenarios, with paired scenario-level bootstrap intervals.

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
| Constant velocity | 9.55 | 4.75 | 12.10 | 26.00 | 90.9 | 10.8 |
| Regression, 6 modes | 1.46 | 0.70 | 1.57 | 3.39 | 33.5 | 5.2 |
| Diffusion, raw waypoints | 2.44 | 1.19 | 2.98 | 6.14 | 53.2 | 9.8 |
| Diffusion, PCA latent | 1.64 | 0.81 | 1.85 | 3.83 | 35.0 | 5.9 |
| &nbsp;&nbsp;with 6 random samples, no aggregation | 1.99 | 0.89 | 2.19 | 4.77 | 43.5 | 6.6 |
| &nbsp;&nbsp;with off-road guidance (w = 0.1) | 1.64 | 0.82 | 1.86 | 3.83 | 34.9 | 5.0 |

![accuracy](figures/01_accuracy.png)

*Figure 1. minFDE at 8 s for each model. Bars are means over two seeds; intervals are scenario-level bootstrap intervals.*

**PCA latent versus raw waypoints (H1, supported).** The PCA latent reduces minFDE at 8 s by 2.31 m (95% interval [-2.38, -2.24] m). The compressed representation is the largest single effect in the study.

**Aggregation versus random samples (H5, supported).** Aggregated modes improve minFDE at 8 s by 0.94 m over 6 random samples (95% interval [-0.98, -0.90] m).

**Diffusion versus regression (H2 and H3, not supported).** The regression baseline has lower minFDE at 8 s by 0.44 m (95% interval [+0.40, +0.48] m) and a lower miss rate by 1.5 points (95% interval [+1.1, +1.9]). The sign holds for every agent type, every horizon and both seeds. The two seeds differ by 0.16 m on this gap, more than the width of the bootstrap interval, which reflects scenario sampling only.

**Table 2.** Breakdown by agent type at 8 s. The last column is the miss rate of diffusion minus regression, in points.

| Agent type | Agents | minFDE regression (m) | minFDE diffusion (m) | Miss regression (%) | Miss diffusion (%) | Difference [95% interval] |
|---|---|---|---|---|---|---|
| Vehicle | 20,937 | 3.63 | 4.10 | 35.5 | 35.9 | +0.3 [-0.2, +0.8] |
| Pedestrian | 2,718 | 1.59 | 1.84 | 16.5 | 27.0 | +10.5 [+9.2, +11.8] |
| Cyclist | 731 | 3.26 | 3.43 | 37.6 | 38.9 | +1.2 [-1.4, +4.0] |

![miss](figures/02_miss_gaps.png)

*Figure 2. Miss rate difference, diffusion minus regression, by horizon and by speed. Negative values favor diffusion.*

The miss rate gap is concentrated in pedestrians. For vehicles and cyclists the two predictors are within noise. For pedestrians, the aggregated modes miss 3.1 points more often than 6 random samples, so the 4 m clustering radius accounts for part of the gap; 6 random samples still miss 23.9% of pedestrians against 16.5% for regression, and the remainder is unexplained. For agents moving faster than 5 m/s, diffusion has the lower miss rate (-0.8 [-1.4, -0.3] points). Both analyses were added after the results.

**Constrained sampling (H4, not supported).** At the dev-selected weight of 0.1, guidance reduces the vehicle off-road rate by 16.0% (95% interval [-16.6, -15.4]%) with a minADE change of +0.1 [-0.3, +0.5]%. At the next weight in the grid (0.3, seed 0 only) the reduction is 37% at a minADE cost of 6%. The registered criterion (a 30% reduction at under 5% minADE cost) is not met at either weight.

![guidance](figures/03_guidance.png)

*Figure 3. Off-road reduction against minADE cost for the guidance weights evaluated on the held-out split, seed 0.*

**Data scaling.** With half the training agents (seed 0, one run per model), minFDE at 8 s degrades by 0.54 m for regression and 0.18 m for diffusion. With one seed this is indicative only.

![data](figures/04_data.png)

*Figure 4. minFDE at 8 s with half and all of the training agents.*

**Inference cost.** Evaluating the held-out split takes 2 minutes for the regression model and about 36 times longer for an unguided diffusion model (64 samples, 63 network evaluations each). Evaluation of all models took 11.4 hours.

![examples](figures/05_examples.png)

*Figure 5. Held-out vehicles with the largest heading change, selected by a fixed rule. Green: ground truth. Light blue: 64 diffusion samples. Blue: 6 aggregated modes. Orange: 6 regression modes.*

## 5. Limitations and Known Issues

- **Scale.** About 4% of the training set, a width-128 model and 20,000 steps. The numbers are far from the WOMD leaderboard and are not a reproduction of the paper. Training loss is lower with half the data than with all of it, so the comparison is made in a low-data regime.
- **Marginal only.** No joint prediction, no mAP, no overlap rate.
- **Off-road proxy.** The measure uses lane centerlines, not road edges; 3.7% of ground-truth vehicle waypoints fail it. A later review also found that each scenario keeps only the 3,000 nearest lane points, so waypoints beyond the retained map are counted as off-road. This inflates all off-road rates by an amount not yet measured.
- **Aggregation fallback.** When all 64 samples are absorbed before 6 clusters are formed, remaining modes duplicate one sample. This can reduce the number of distinct modes for slow agents and may bias the miss rate against diffusion. The size is not yet measured.
- **Seeds.** Two seeds per model; intervals do not include training variance.

Both issues require re-evaluation on the held-out split and are listed in the repository README.

## 6. Conclusion

With 4% of the training data and a width-128 model, two MotionDiffuser components keep their value: the PCA latent (2.31 m lower minFDE at 8 s than raw waypoints) and sample aggregation (0.94 m lower than 6 random samples). Constrained sampling moves the vehicle off-road rate in the intended direction, but by 16%, under a lane-centerline cost that 3.7% of ground-truth waypoints fail. The 6-mode regression baseline is the stronger marginal predictor here and evaluates about 36 times faster. Table 2 and Figure 2 point to two follow-ups: a type-aware or speed-aware aggregation radius, and a hybrid in which regression proposes modes and diffusion refines them under constraints.

## References

- C. Jiang, A. Cornman, C. Park, B. Sapp, Y. Zhou, D. Anguelov. MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion. CVPR 2023.
- S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV 2021. Used under the dataset's non-commercial license.
- T. Karras, M. Aittala, T. Aila, S. Laine. Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022.
- B. Varadarajan et al. MultiPath++: Efficient Information Fusion and Trajectory Aggregation for Behavior Prediction. ICRA 2022.
