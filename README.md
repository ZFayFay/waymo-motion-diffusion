# A laptop rebuild of Waymo's MotionDiffuser

Can a diffusion model that draws 64 possible futures for every road user predict where cars, cyclists and pedestrians go better than a plain model that outputs 6 guesses? I rebuilt a small version of Waymo's MotionDiffuser (Jiang et al., CVPR 2023) and trained it on real scenes from the Waymo Open Motion Dataset on one MacBook Pro, with the rules written before any training ([prereg.md](prereg.md)).

## Read this first: the evaluation was run twice

A review after the first results found two defects in the scoring code. The fixes and the plan for a second evaluation were committed before it was run ([prereg_v2.md](prereg_v2.md)). No model was retrained. The test files have now been scored twice, and both sets of results are in this repository. The technical note ([whitepaper.md](whitepaper.md)) and the notebook report the second evaluation. The sections below this one describe the first.

- Off-road measure: the first version counted predicted points beyond the stored lane map as off-road. The second scores only points inside it (99.1% of the diffusion model's predicted points for cars).
- Aggregation: when the 64 samples ran out before 6 groups existed, the first version repeated one sample. The second always returns 6 different paths.

| | First evaluation | Second evaluation [95% interval] |
|---|---|---|
| H1 | -2.31 m (pass) | -2.33 m [-2.40, -2.26] (pass) |
| H2 | +0.44 m (fail) | +0.42 m [+0.38, +0.46] (fail) |
| H3 | +1.48 pts (fail) | +1.07 pts [+0.65, +1.48] (fail) |
| H4 | -15.97 % (fail) | -35.05 % [-36.30, -33.85] (pass) |
| H5 | -0.94 m (pass) | -0.96 m [-0.99, -0.92] (pass) |
| H4 minADE change | +0.1% | +3.1% |
| Guidance weight chosen on dev | 0.1 | 0.3 |
| Pedestrian miss rate, diffusion | 27.0% | 24.0% |
| Real car paths counted off-road | 3.7% | 3.0% |

One verdict changed: H4 (guidance) now passes, at the weight the dev files selected with the corrected code. 4 of 6 rules pass in the second evaluation, 3 in the first. H6 passes in both.

## Answer in three lines (first evaluation)

- Waymo's main design choice held: diffusing in a compressed 10-number PCA space instead of raw coordinates cut the error at 8 seconds from 6.14 m to 3.83 m.
- At laptop scale, the plain regression model was more accurate than diffusion (3.39 m against 3.83 m). Diffusion's higher miss rate came almost entirely from pedestrians; for cars and cyclists the miss rates were within noise of each other.
- Road guidance at sampling time cut off-road predictions by 16% at no cost in accuracy, short of the 30% I required; on seed 0, a stronger weight cut them by 37% but cost 6% in car accuracy.

3 of 6 pre-registered rules passed. Everything here is real data; nothing is simulated.

![accuracy](figures/v1/01_accuracy.png)

## Results (test set, 32,110 road users in 7,401 scenes)

minADE / minFDE: distance in meters from the best of 6 predictions to the truth, averaged over the 8 s path / at 8 s. Miss: none of the 6 is within the Waymo challenge's lateral and longitudinal limits (3 m and 6 m at 8 s, scaled by speed). Off-road: share of predicted points (cars, 2 Hz) more than 3 m from any lane center; real cars' own paths score 3.7% by this measure. Each learned model is the average of two training seeds.

| Model | minADE 8 s (m) | minFDE 8 s (m) | Miss rate 8 s | Off-road (cars) |
|---|---|---|---|---|
| Constant velocity | 9.55 | 26.00 | 90.9% | 10.8% |
| Regression (6 learned guesses) | 1.46 | 3.39 | 33.5% | 5.2% |
| Diffusion, PCA (MotionDiffuser-style) | 1.64 | 3.83 | 35.0% | 5.9% |
| Diffusion, PCA, road guidance (w = 0.1) | 1.64 | 3.83 | 34.9% | 5.0% |
| Diffusion, PCA, 6 random of 64 samples | 1.99 | 4.77 | 43.5% | 6.6% |
| Diffusion, raw coordinates | 2.44 | 6.14 | 53.2% | 9.8% |

### Pre-registered hypotheses

Intervals: 95% bootstrap (2,000 draws) resampling scenes, paired on the same road users. They hold the trained models fixed, so they do not include training randomness: the two seeds differ by more than the interval width on H2 (see the per-seed table).

| # | Claim | Result [95% interval] | Verdict |
|---|---|---|---|
| H1 | PCA diffusion beats raw-coordinate diffusion on minFDE at 8 s | -2.31 [-2.38, -2.24] m | **Pass** |
| H2 | PCA diffusion beats regression on minFDE at 8 s | +0.44 [+0.40, +0.48] m | **Fail** |
| H3 | PCA diffusion has a lower miss rate at 8 s than regression | +1.5 [+1.1, +1.9] pts | **Fail** |
| H4 | Guidance cuts car off-road rate by at least 30% with less than 5% worse minADE | off-road -16.0% [-16.6, -15.4], minADE +0.1% [-0.3, +0.5] | **Fail** |
| H5 | Aggregating 64 samples into 6 beats 6 random samples on minFDE at 8 s | -0.94 [-0.98, -0.90] m | **Pass** |
| H6 | Every learned model is at least 50% better than constant velocity on minFDE at 8 s | regression -87.0% [-87.2, -86.7], PCA -85.3% [-85.6, -85.0], raw -76.4% [-76.8, -76.0] | **Pass** |

Notes:

- **H1.** The paper's own ablation found the same direction. Ten whitened PCA components explain 99.998% of the variance of 8 s paths in my training data and reconstruct them to 0.12 m, so the compression costs almost nothing, and the model has 10 numbers to denoise instead of 160.
- **H2, H3.** Regression won on minFDE for every road user type, at every horizon and with each seed. The miss rate is a different story. By type, diffusion minus regression was +0.3 [-0.2, +0.8] pts for cars, +1.2 [-1.4, +4.0] pts for cyclists and +10.5 [+9.2, +11.8] pts for pedestrians, so pedestrians drive H3. By speed it was -0.8 [-1.4, -0.3] pts above 5 m/s and +3.6 [+2.9, +4.2] pts below (negative favors diffusion). A check added after the results points at the aggregation step: for pedestrians, the 6 aggregated paths missed +3.1 [+2.0, +4.3] pts more often than 6 random samples, while aggregation helped cars (-10.2 [-10.6, -9.7] pts) and cyclists (-5.5 [-8.0, -3.1] pts). The threshold was chosen on all road users (4 m, the edge of the grid), which is wide for someone walking. I did not test a per-type threshold. Aggregation accounts for only part of the pedestrian gap: 6 random samples still missed 23.9% of pedestrians against 16.5% for regression, so most of the gap is unexplained.
- **H4.** The rule picked the largest guidance weight whose dev minADE was within 2% of unguided, which was 0.1. The next weight, 0.3, passes the 30% bar on the test set (seed 0) but costs 6.0% in car minADE, over the 5% limit.
- **H5.** Greedy aggregation (MultiPath++) of 64 samples into 6 helped by almost a meter; random samples waste guesses on near-duplicates.

![miss gaps](figures/v1/02_miss_gaps.png)

## Checks fixed in advance

By road user type (minFDE at 8 s, m):

| Type (road users with a known position at 8 s) | Constant velocity | Regression | Diffusion PCA | Diffusion raw | Diffusion minus regression |
|---|---|---|---|---|---|
| vehicle (20,937) | 29.44 | 3.63 | 4.10 | 6.68 | +0.47 [+0.43, +0.52] |
| pedestrian (2,718) | 3.79 | 1.59 | 1.84 | 2.35 | +0.26 [+0.22, +0.30] |
| cyclist (731) | 10.14 | 3.26 | 3.43 | 4.76 | +0.16 [+0.01, +0.31] |

Each seed on its own:

| Seed | H1 PCA minus raw (m) | H2 diffusion minus regression (m) | H3 miss difference |
|---|---|---|---|
| seed 0 | -2.29 [-2.37, -2.21] | +0.52 [+0.47, +0.57] | +2.3 [+1.7, +2.9] pts |
| seed 1 | -2.34 [-2.42, -2.26] | +0.36 [+0.31, +0.41] | +0.6 [+0.0, +1.2] pts |

By horizon, diffusion minus regression:

| Horizon | minFDE (m) | Miss rate |
|---|---|---|
| 3s | +0.11 [+0.11, +0.12] | +1.4 [+1.1, +1.7] pts |
| 5s | +0.28 [+0.26, +0.29] | +1.6 [+1.2, +1.9] pts |
| 8s | +0.44 [+0.40, +0.48] | +1.5 [+1.1, +1.9] pts |

Half the training data (33,848 road users instead of 67,283), seed 0: regression 3.90 m, diffusion 4.06 m, difference +0.15 [+0.10, +0.21] m. Doubling the data improved regression by 0.54 m and diffusion by 0.18 m (added after the results; intervals -0.54 [-0.59, -0.50] and -0.18 [-0.22, -0.13]). This comparison uses one training run per model, and two seeds of the same model differ by 0.16 m on the H2 gap, so the difference in data gain is a hint, not a finding.

![data](figures/v1/04_data.png)

Guidance weights on the test set (cars, seed 0, relative to unguided seed 0): w = 0.1: off-road -15.6% [-16.3, -15.0], minADE +0.0% [-0.5, +0.6], w = 0.3: off-road -37.1% [-38.3, -36.0], minADE +6.0% [+5.0, +7.1].

![guidance](figures/v1/03_guidance.png)

## Choices made on the dev set (5 validation shards, before the test set was scored)

- Aggregation threshold from {1, 2, 4} m: dev minFDE at 8 s 1 m: 4.76 m, 2 m: 4.20 m, 4 m: 3.78 m. The rule picked 4 m, the edge of the grid, so a wider threshold might have been better still.
- Guidance weight, rule "largest weight whose dev minADE is at most 2% worse than unguided" (seed 0):

| Weight | Dev minADE change (all road users) | Dev off-road change (cars) |
|---|---|---|
| 0.1 | +0.6% | -14.7% |
| 0.3 | +4.7% | -35.6% |
| 1.0 | +54.4% | -41.0% |
| 3.0 | +147.9% | -28.5% |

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

Test scoring took 4.9 h for the guided PCA model with two guidance weights and about 1.1 h for each unguided diffusion model on an M1 Max.

## Correction to the pre-registration

The first paragraph of prereg.md compares MotionDiffuser to Tesla's "Reality View" in FSD v15. I could not verify how that feature works, so that comparison should be ignored. The pre-registration is left unedited because it is the committed record.

## Deviations from the plan

- Training length: set by a fixed rule committed before training (8 runs in about 16 hours at the measured speed), giving 20,000 steps.
- Training uses the 67,283 road users whose position at 8 s is known (of 87,312); gaps inside a path are filled by linear interpolation for the diffusion target only.
- Guidance weight chosen on seed 0 only (to save 3.5 hours). The 2% rule averaged minADE over all road users, while guidance acts only on cars, so the dev accuracy cost understates the cost for cars (4.7% on dev against 6.0% for cars on test at w = 0.3).
- On the test set, the neighbor guidance weight (0.3) was scored for seed 0 only; there is no weight below 0.1 in the grid.
- Guidance is computed for car rows only; other rows had zero cost already, so results are unchanged (guided and unguided non-car rows are identical on the test set). A version that used every other lane point existed in the repository for three hours on December 1 but never ran: the dev guidance runs had started earlier with the full-lane version, and the Mac's evaluate.py still had that version's hash when it was replaced.
- Added after the results: miss and minFDE differences by speed, horizon and type with intervals, aggregated against random samples by type, and the data-size comparison. Guidance weights are compared on seed 0 against seed 0.
- Data: Motion Dataset v1.3.1 (October 2025), the newest version, scenario format.
- The PCA basis was fitted on all 67,283 training paths, not the 100,000 in the plan, because fewer were available.
- No early stopping was used: every model ran the fixed number of steps and the last checkpoint was scored.

## Limits

- Laptop scale: about 4% of the training data, a 128-dimension model, 20,000 steps. The numbers are far from the Waymo leaderboards and are not a reproduction of the paper's.
- 20,000 steps of 256 is about 76 passes over the training set, and the half-data regression model reached a lower training loss than the full one while testing worse, so the models look short of data rather than of steps. Why diffusion gained less from more data is not known; I did not run longer or larger models.
- Two seeds per model is thin. The intervals cover which test scenes were drawn, not training randomness.
- No mAP (the challenge's ranking metric) and metrics are computed at 10 Hz rather than the challenge's 2 Hz sampling of the path.
- One road user at a time; the paper's headline results are for joint prediction of interacting pairs.
- The off-road measure is mine (distance to lane centers), not Waymo's, and it flags 3.7% of real car positions.

## Files

`prereg.md` the plan. `src/data.py` reads scenario protos without TensorFlow. `src/model.py` models. `src/train.py`, `src/evaluate.py`, `src/choose_on_dev.py`, `src/analyze.py`. `results/test_metrics.npz` per-road-user metrics for every model. `results.json` every number above. `runs/*/meta.json, log.csv` training logs.

## Credits

Chiyu Max Jiang, Andre Cornman, Cheolho Park, Ben Sapp, Yin Zhou and Dragomir Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion" (CVPR 2023). Waymo Open Motion Dataset (Ettinger et al., ICCV 2021), used under the Waymo Open Dataset license (non-commercial). Tero Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022). Balakrishnan Varadarajan et al., "MultiPath++" (ICRA 2022).
