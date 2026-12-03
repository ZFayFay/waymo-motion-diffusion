"""Write medium_post.md. The prose is fixed here; every number is read from results.json and the run logs. Usage: python src/build_post.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    r = json.load(open(ROOT / "results.json"))
    H, M, C, ch = r["hypotheses"], r["main_table"], r["checks"], r["dev_choices"]
    tl = json.load(open(ROOT / "results" / "test_log.json"))["runs"]
    basis = json.load(open(ROOT / "runs" / "diffusion_pca_s0" / "meta.json"))["basis"]
    n_train = json.load(open(ROOT / "runs" / "regression_s0" / "meta.json"))["train_agents"]
    f = lambda k, h=8: M[k][f"minFDE_{h}s"]["value"]
    miss = lambda k: 100 * M[k]["miss_8s"]["value"]
    g = C["guidance_weights_seed0"]
    mt = C["by_type_diffusion_minus_regression_miss_8"]
    ag = C["by_type_aggregated_minus_random6_miss_8"]
    bt = C["by_type"]
    ps = C["per_seed"]
    sp = C["by_speed_diffusion_minus_regression"]
    dg = C["data_gain_full_minus_half_minFDE_8"]
    h5 = H["H5"]["aggregated_minus_random_m"]
    pca_cut = 1 - f("diffusion_pca") / f("diffusion_raw")
    passes = 20000 * 256 / n_train
    test_hours = sum(v["seconds"] for v in tl.values()) / 3600
    speed_ratio = tl["diffusion_raw_s0"]["seconds"] / tl["regression_s0"]["seconds"]
    n_pass = sum(h["pass"] for h in H.values())
    words = {2: "Two", 3: "Three", 4: "Four"}
    assert n_pass == 3 and H["H1"]["pass"] and not H["H2"]["pass"] and not H["H3"]["pass"] and not H["H4"]["pass"]
    assert sp["above_5_m_s"]["miss_8"]["ci95"][1] < 0 < sp["below_5_m_s"]["miss_8"]["ci95"][0]
    assert mt["vehicle"]["ci95"][0] < 0 < mt["vehicle"]["ci95"][1] and mt["cyclist"]["ci95"][0] < 0 < mt["cyclist"]["ci95"][1] and mt["pedestrian"]["ci95"][0] > 0
    assert ag["pedestrian"]["ci95"][0] > 0 and ag["vehicle"]["ci95"][1] < 0 and ag["cyclist"]["ci95"][1] < 0
    assert ch["tau"] == 4.0 and abs(abs(ps["seed_0"]["H2"]["value"] - ps["seed_1"]["H2"]["value"])) > 0.08
    assert 2.5 < dg["regression"]["value"] / dg["diffusion_pca"]["value"] < 3.5

    text = f"""# I rebuilt Waymo's diffusion model for predicting traffic on a laptop. Its compression trick held up. Diffusion did not beat a simpler model

## On {r['n_agents']:,} real road users from the Waymo Open Motion Dataset, compressing paths into 10 numbers cut the error by {100 * pca_cut:.0f}%, but a plain model that outputs 6 guesses was still more accurate.

![cover](figures/cover.png)

A self-driving car has to guess where everyone around it will be in the next few seconds, and one guess is never enough: the cyclist ahead may go straight or turn. In 2023 Waymo published MotionDiffuser, a model that draws many possible futures with diffusion, the technique behind image generators, instead of predicting a fixed set of paths. I rebuilt a small version on real Waymo data on one MacBook Pro and wrote six pass or fail rules before training anything. {words[n_pass]} passed. Waymo's trick of compressing each path into 10 numbers worked well. A plain model with 6 learned guesses was still more accurate than diffusion at this scale, and steering predictions back onto the road helped less than I required.

## Why one guess is not enough

The key idea is that the future is a set of options, and averaging them gives a wrong answer. If a car at an intersection turns left half the time and goes straight the other half, a model trained to give one path learns the average of the two, which is a path through the corner of the block that nobody takes. Models in this field give 6 guesses, and they are scored on the best one.

There are two ways to get those 6. A regression model has 6 slots and learns to fill them. A diffusion model starts from random noise and removes it step by step, guided by the scene, until a plausible path appears. Run it 64 times and you get 64 different futures, which can then be grouped into 6.

## What Waymo did

Chiyu Max Jiang and colleagues at Waymo made two choices that matter here. First, they do not diffuse the raw path, which is 80 points with an x and a y each. They compress it with PCA, which finds the few patterns that explain most of the shapes paths take, and diffuse 10 numbers instead of 160. Second, because the model generates paths by gradually removing noise, they can nudge it during that process with any cost they write down, such as "stay on the road", without retraining. Their paper reports strong results on Waymo's own benchmark, mostly for predicting pairs of road users together.

## The setup

The data is real: the newest Waymo Open Motion Dataset, which has 9-second scenes recorded by Waymo cars with the map and every road user around. I trained on {n_train:,} road users from about 4% of the training files and tested once on {r['n_agents']:,} road users in {r['n_scenarios']:,} scenes the models never saw. All models share the same scene encoder, the part that turns the map and nearby road users into numbers, and got the same 20,000 training steps, about two hours each on the laptop's GPU. Each was trained twice from different random starting points, called seeds, and I report the average. I committed the rules to the repository before downloading any data, made every tuning choice on five separate files, and scored the test files once at the end.

The main measure is the distance from the best of the 6 guesses to where the road user really was 8 seconds later. A constant-velocity guess, which just keeps going straight at the same speed, is off by {f('constvel'):.0f} meters on average.

## What happened

Waymo's compression worked. Diffusing 10 PCA numbers instead of raw coordinates cut the error at 8 seconds from {f('diffusion_raw'):.2f} m to {f('diffusion_pca'):.2f} m. Ten components captured {100 * basis['explained']:.3f}% of the variation in real paths, so the model loses almost nothing and has far less to learn. My rule on grouping also passed: merging 64 samples into 6 clusters was {abs(h5['value']):.2f} m better than taking 6 samples at random, because random samples often land on top of each other.

![accuracy](figures/01_accuracy.png)

The comparison I cared about most went the other way. The regression model was off by {f('regression'):.2f} m and diffusion by {f('diffusion_pca'):.2f} m, and regression missed less often too, {miss('regression'):.1f}% against {miss('diffusion_pca'):.1f}%. A miss here follows Waymo's challenge definition: none of the 6 guesses lands within a few meters of the truth. Regression's smaller distance held for every type of road user, every horizon and both seeds. The intervals hold the trained models fixed, though, and the two seeds differed by more than the interval on this comparison, so the size of the gap is rougher than it looks.

The miss rates told a more specific story. For cars and cyclists the two models were within noise of each other. Pedestrians made the whole difference: regression missed {100 * bt['pedestrian']['regression']['miss_8s']['value']:.1f}% of them and diffusion {100 * bt['pedestrian']['diffusion_pca']['miss_8s']['value']:.1f}%. A check I ran after the results explains part of it: the step that groups 64 samples into 6. The grouping distance was tuned on all road users and landed at 4 meters, the widest value I allowed, which is a lot for someone walking. For pedestrians, 6 random samples missed {abs(100 * ag['pedestrian']['value']):.1f} points less often than the 6 grouped ones, while grouping helped cars and cyclists. That covers about 3 of the {100 * mt['pedestrian']['value']:.1f} points; I can't explain the rest. For road users moving faster than 5 m/s it went the other way: diffusion missed {abs(100 * sp['above_5_m_s']['miss_8']['value']):.1f} points less often, though its distance error was still larger.

![miss gaps](figures/02_miss_gaps.png)

Another check I added afterwards: doubling the training data improved regression by {abs(dg['regression']['value']):.2f} m and diffusion by only {abs(dg['diffusion_pca']['value']):.2f} m. That is one training run per model, so treat it as a hint. I don't know why it would be. Each model saw the training data about {passes:.0f} times, and the half-data models fit their training data better while testing worse, so both look short of data rather than of training time.

![data](figures/04_data.png)

## Keeping predictions on the road

Guidance is MotionDiffuser's other selling point. Some of the predicted paths leave the road. During sampling, I pushed each path away from points more than 3 meters from any lane center. The rule I wrote picked the strongest push that cost less than 2% accuracy on a separate tuning set. On the test set it cut off-road predictions by {abs(100 * H['H4']['offroad_relative_change']['value']):.0f}% with no measurable loss in accuracy, short of the 30% I asked for. The next setting, tested on one seed, cut them by {abs(100 * g['0.3']['offroad_relative_change']['value']):.0f}% but made car predictions {100 * g['0.3']['minADE_8_relative_change']['value']:.0f}% less accurate.

![guidance](figures/03_guidance.png)

My off-road measure is crude: real cars' own paths fail it {100 * C['truth_offroad_vehicles']['value']:.1f}% of the time, so it also punishes some normal driving. A cost built from road edges instead of lane centers would be a better test.

## Running it on a laptop

The slow part was not training. Each model trained in about two hours, but scoring the test set took {test_hours:.0f} hours in total, because every road user gets 64 sampled paths and each one takes 32 denoising steps. Guidance more than doubled that, since it measures the distance from every predicted point to thousands of lane points at every step: the run that scored two guidance strengths took {tl['diffusion_pca_s0']['seconds'] / 3600:.1f} hours. My first test run crashed when one step tried to hold every road user's distances in memory at once, and the laptop fell asleep during one night of training. Both cost time, not results, because every finished model was saved as it went.

## What this can't show

This is a small model trained on a few percent of the data, so the numbers are far from the published benchmarks and are not a reproduction of Waymo's. I predicted one road user at a time, while the paper's main results are for pairs that interact. And speed matters for a car as much as accuracy: scoring the test set took the regression model {tl['regression_s0']['seconds'] / 60:.0f} minutes and each unguided diffusion model about {speed_ratio:.0f} times longer, because it runs its network 63 times for each of its 64 sampled paths.

## What I take from it

My opinion is that the PCA trick is worth copying whatever model sits on top of it, and that at small scale a plain multi-guess model is the better default. Diffusion earns its cost when you need what regression cannot give: many futures for the cases that really branch, and a way to steer predictions with rules after training.

If you build any model that outputs several guesses, you can run my cheapest test in an afternoon. Compare your top guesses with the same number of random samples from the model. If the gap is small, your model is not using its guesses well.

The viewer in the repo shows 40 test scenes with all 64 sampled futures and what really happened.

*Code, pre-registration and viewer: [github.com/ZFayFay/waymo-motion-diffusion](https://github.com/ZFayFay/waymo-motion-diffusion). Credit: Chiyu Max Jiang, Andre Cornman, Cheolho Park, Ben Sapp, Yin Zhou and Dragomir Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion" (CVPR 2023); Waymo Open Motion Dataset (Ettinger et al., ICCV 2021), used under its non-commercial license; Tero Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022); Balakrishnan Varadarajan et al., "MultiPath++" (ICRA 2022).*
"""
    (ROOT / "medium_post.md").write_text(text)
    body = text.split("![cover]")[1].split("*Code, pre-registration")[0]
    print("post written,", len(body.split()), "words in the body")


if __name__ == "__main__":
    main()
