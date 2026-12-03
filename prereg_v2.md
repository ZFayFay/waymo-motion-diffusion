# Second evaluation (v2): plan written before it was run

Committed on December 3, 2026, before any v2 number existed. The first evaluation (results.json, results/test_metrics.npz) stays in the repository unchanged.

## Why

A review after the first results found two defects in the evaluation code. Both are in scoring, not in training, so no model is retrained.

1. Off-road measure. Each scenario stores the 3,000 lane points nearest the agent (within 200 m). When that cap binds, the stored map ends before the predicted path does, and v1 counted every point beyond it as off-road. v2 scores only points that lie inside the stored map (closer to the agent than the farthest stored lane point, minus 3 m), and the guidance cost ignores points outside it. v2 also reports the share of points that could be scored.
2. Aggregation. When all 64 samples were already assigned before 6 groups existed, v1 filled the remaining slots with copies of the first sample. v2 fills them with the sample whose end point is farthest from the paths already kept, so there are always 6 different paths.

## What stays the same

The six hypotheses and their pass rules in prereg.md, the models, the dev and test shards, the noise seeds, the grids for the aggregation threshold ({1, 2, 4} m) and the guidance weight ({0.1, 0.3, 1, 3}), and the rules for choosing them on the dev shards.

## What is redone

The aggregation threshold and the guidance weight are chosen again on the dev shards with the corrected code, then every model is scored again on the test shards. The test shards have now been scored twice; v2 is reported next to v1, and any verdict that changes is stated as a change.
