# Pre-registration: a small rebuild of Waymo's MotionDiffuser

Written and committed before any model is trained or any validation data is scored. Everything after this commit that changes a rule, a metric or a data split is listed in the README as a deviation.

## Question

Waymo's MotionDiffuser (Jiang et al., CVPR 2023) predicts where road users will go by drawing many possible futures from a diffusion model, instead of regressing a fixed set of guesses. It is the same idea as Tesla's "Reality View" in FSD v15: a generative model that produces plausible futures rather than one answer. The paper claims, among other things, that diffusing in a compressed PCA space beats diffusing raw coordinates, and that a cost added at sampling time can steer predictions without retraining.

At a scale that fits on one laptop, with the real Waymo Open Motion Dataset: does a diffusion predictor beat a regression predictor that has the same scene encoder, does the PCA trick hold, and does sampling-time guidance keep predictions on the road without hurting accuracy?

## Data (all real; nothing is simulated)

- Waymo Open Motion Dataset, scenario format, newest version available on the download page at the time of download (version recorded in `data/SOURCE.md`). Each scenario is 9.1 s at 10 Hz: 1.1 s of history (11 steps) and 8 s of future (80 steps).
- Agents to predict: the scenario's `tracks_to_predict` (up to 8 per scenario), as in the official challenge.
- Training: the first N training shards by index, with N set by download size and laptop time before training starts (target about 4% of training scenarios). N is recorded in `data/SOURCE.md` before training.
- Validation shards are split once, before training, by shard index: the first 5 shards are the dev set (used for tuning, early stopping and choosing guidance strength); the next 25 are the test set. The test set is scored once per final model. No choice is made after looking at it.
- Waymo's test split has no public futures and is not used.

## Models

All learned models share one scene encoder (agent history, up to 32 nearest neighbors, up to 128 nearby map polylines and traffic light states, in the target agent's frame: origin at its current position, heading along +x) and get the same number of training steps.

1. Constant velocity: extends the last observed velocity for 8 s. Six copies of the same path.
2. Regression: 6 learned queries decode 6 trajectories and scores, trained winner-take-all (MultiPath++ / Wayformer style).
3. Diffusion, PCA: the 8 s future (80 points) projected on 10 whitened PCA components fitted on 100,000 training trajectories, as in the paper. EDM-style denoiser (Karras et al. 2022 preconditioning), transformer conditioned on the scene encoding, Heun sampler with 32 steps, 64 samples per agent, reduced to 6 by greedy aggregation (MultiPath++), each kept trajectory scored by the share of samples it absorbs. The aggregation threshold (distance between end points) is chosen on the dev set from {1, 2, 4} m as the one with the lowest dev minFDE at 8 s.
4. Diffusion, raw: identical to 3 but diffusing the 160 raw coordinates (normalized), the paper's "-PCA" ablation.
5. Diffusion, PCA, guided: model 3 with an off-road cost added at sampling time through the gradient of the cost on the denoised estimate, with the paper's score clipping. The guidance weight is chosen on the dev set from {0.1, 0.3, 1, 3} as the largest weight whose dev minADE is no more than 2% worse than unguided.

Two training seeds per learned model. Metrics for a model are the average over its two seeds, computed per agent before bootstrapping.

## Metrics (WOMD challenge definitions, my implementation)

- minADE and minFDE over 6 predictions at 8 s (also at 3 s and 5 s as checks), in meters.
- Miss rate at 8 s: a miss if no prediction is within 3.0 m laterally and 6.0 m longitudinally of the truth, in the frame of the true heading, with both thresholds scaled by the agent's current speed (0.5 below 1.4 m/s, 1.0 above 11 m/s, linear between). 3 s and 5 s use 1.0/2.0 m and 1.8/3.6 m.
- Off-road rate (vehicles only): the share of predicted points, over all 6 predictions and the 16 points at 2 Hz, that lie more than 3.0 m from the nearest lane centerline point of a freeway or surface street lane. The same measure is reported for the true futures as a reference.
- Agents with an invalid true position at a measurement step are excluded from that step's metrics, as in the challenge.

Intervals: 95% percentile bootstrap, 2,000 draws, resampling scenarios (all agents of a scenario together). Differences between models are paired on the same agents.

## Hypotheses and pass/fail rules (test set)

- **H1 (the paper's PCA claim).** Diffusion with PCA has a lower minFDE at 8 s than diffusion on raw coordinates. Pass if the 95% interval of (PCA minus raw) is entirely below 0.
- **H2 (diffusion vs regression, accuracy).** Diffusion with PCA has a lower minFDE at 8 s than regression. Pass if the interval of (diffusion minus regression) is entirely below 0.
- **H3 (diffusion vs regression, coverage).** Diffusion with PCA has a lower miss rate at 8 s than regression. Pass if the interval of the difference is entirely below 0.
- **H4 (guidance).** Guidance cuts the vehicle off-road rate of the diffusion model's predictions by at least 30% relative, and raises its minADE at 8 s by less than 5%. Pass if the upper end of the interval for the relative change in off-road rate is below -30% and the upper end of the interval for the relative change in minADE is below +5%.
- **H5 (clustering).** Greedy aggregation of 64 samples into 6 gives a lower minFDE at 8 s than 6 samples drawn at random from the same model. Pass if the interval of the difference is entirely below 0.
- **H6 (sanity).** Every learned model has a minFDE at 8 s at least 50% lower than constant velocity. Pass if the upper end of each interval for the relative difference is below -50%.

Lesson from my last project: rules are on paired differences with intervals, and the thresholds in H4 and H6 are relative to quantities measured on the same agents, not to an effect size guessed in advance.

## Checks fixed in advance (reported whatever they show)

1. All metrics by agent type: vehicle, pedestrian, cyclist.
2. All metrics at 3 s and 5 s.
3. Each seed on its own.
4. Training on half the shards (models 2 and 3 only).
5. Guidance weights one step below and one step above the chosen one.
6. Off-road rate of the true futures, to show how strict the off-road measure is.
7. Fast and slow agents separately (current speed above and below 5 m/s).

## What this cannot show

This is a laptop-scale model trained on a few percent of the data, so its numbers will be worse than the paper's and are not a reproduction of them. The paper evaluates joint prediction on the interactive split; this study predicts one agent at a time. The off-road measure is mine, not Waymo's.

## Credits

Chiyu Max Jiang, Andre Cornman, Cheolho Park, Ben Sapp, Yin Zhou and Dragomir Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion" (CVPR 2023). Waymo Open Motion Dataset (Ettinger et al., ICCV 2021). Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022). Varadarajan et al., "MultiPath++" (ICRA 2022).
