# I rebuilt Waymo's diffusion model for predicting traffic on a laptop. Its compression trick held up. Diffusion did not beat a simpler model

## On 32,110 real road users from the Waymo Open Motion Dataset, compressing paths into 10 numbers cut the error by 38%, but a plain model that outputs 6 guesses was still more accurate.

![cover](figures/cover.png)

A self-driving car has to guess where everyone around it will be in the next few seconds, and one guess is never enough: the cyclist ahead may go straight or turn. In 2023 Waymo published MotionDiffuser, a model that draws many possible futures with diffusion, the technique behind image generators, instead of predicting a fixed set of paths. I rebuilt a small version on real Waymo data on one MacBook Pro and wrote six pass or fail rules before training anything. Three passed. Waymo's trick of compressing each path into 10 numbers worked well. A plain model with 6 learned guesses was still more accurate than diffusion at this scale, and steering predictions back onto the road helped less than I required.

## Why one guess is not enough

The key idea is that the future is a set of options, not an average. If a car at an intersection turns left half the time and goes straight the other half, a model trained to give one path learns the average of the two, which is a path through the corner of the block that nobody takes. Models in this field give 6 guesses, and they are scored on the best one.

There are two ways to get those 6. A regression model has 6 slots and learns to fill them. A diffusion model starts from random noise and removes it step by step, guided by the scene, until a plausible path appears. Run it 64 times and you get 64 different futures, which can then be grouped into 6.

## What Waymo did

Chiyu Max Jiang and colleagues at Waymo made two choices that matter here. First, they do not diffuse the raw path, which is 80 points with an x and a y each. They compress it with PCA, which finds the few patterns that explain most of the shapes paths take, and diffuse 10 numbers instead of 160. Second, because the model generates paths by gradually removing noise, they can nudge it during that process with any cost they write down, such as "stay on the road", without retraining. Their paper reports strong results on Waymo's own benchmark, mostly for predicting pairs of road users together.

## The setup

The data is real: the newest Waymo Open Motion Dataset, which has 9-second scenes recorded by Waymo cars with the map, traffic lights and every road user around. I trained on 67,283 road users from about 4% of the training files and tested once on 32,110 road users in 7,401 scenes the models never saw. All models share the same scene encoder and got the same 20,000 training steps, about two hours each on the laptop's GPU. Each was trained twice with different seeds, and I report the average. I committed the rules to the repository before downloading any data, made every tuning choice on five separate files, and scored the test files once at the end.

The main measure is the distance from the best of the 6 guesses to where the road user really was 8 seconds later. A constant-velocity guess, which just keeps going straight at the same speed, is off by 26 meters on average.

## What happened

Waymo's compression worked. Diffusing 10 PCA numbers instead of raw coordinates cut the error at 8 seconds from 6.14 m to 3.83 m. Ten components captured 99.998% of the variation in real paths, so the model loses almost nothing and has far less to learn. My rule on grouping also passed: merging 64 samples into 6 clusters was 0.94 m better than taking 6 samples at random, because random samples often land on top of each other.

![accuracy](figures/01_accuracy.png)

The comparison I cared about most went the other way. The regression model was off by 3.39 m and diffusion by 3.83 m, and regression missed less often too, 33.5% against 35.0%. A miss here follows Waymo's challenge definition: none of the 6 guesses lands within a few meters of the truth. Regression won for cars, pedestrians and cyclists, at 3, 5 and 8 seconds, and with each seed.

There was one exception. For road users moving faster than 5 m/s, diffusion missed less often, by 0.8 percentage points. Fast movers have the most spread-out futures, and that is where drawing many samples should help.

![miss gaps](figures/02_miss_gaps.png)

A check I added after seeing the results suggests why diffusion lost. Doubling the training data improved regression by 0.54 m and diffusion by only 0.18 m. Diffusion models usually need longer training than regression, and I gave both the same number of steps. My guess is that diffusion was undertrained, but I did not test it.

![data](figures/04_data.png)

## Keeping predictions on the road

Guidance was the part I found most interesting. The model sometimes predicts a car cutting across a sidewalk. During sampling, I pushed each path away from points more than 3 meters from any lane center. The rule I wrote picked the strongest push that cost less than 2% accuracy on a separate tuning set. On the test set it cut off-road predictions by 16% with no measurable loss in accuracy, short of the 30% I asked for. The next setting cut them by 36% but made car predictions 7% less accurate.

![guidance](figures/03_guidance.png)

My off-road measure is crude: real cars' own paths fail it 3.7% of the time, in driveways and parking lots. A cost that knows where driveways are would probably push less and help more.

## Running it on a laptop

The slow part was not training. Each model trained in about two hours, but scoring the test set took 11 hours in total, because every road user gets 64 sampled paths and each one takes 32 denoising steps. Guidance more than doubled that, since it measures the distance from every predicted point to thousands of lane points at every step: the guided model alone took 4.9 hours. My first test run crashed when one step tried to hold every road user's distances in memory at once, and the laptop fell asleep during one night of training. Both cost time, not results, because every finished model was saved as it went.

## What this can't show

This is a small model trained on a few percent of the data, so the numbers are far from the published benchmarks and are not a reproduction of Waymo's. I predicted one road user at a time, while the paper's main results are for pairs that interact. And speed matters for a car as much as accuracy: scoring the test set took the regression model 2 minutes and each unguided diffusion model about 36 times longer, because it runs its network 64 times per sample path.

## What I take from it

My opinion is that the PCA trick is worth copying whatever model sits on top of it, and that at small scale a plain multi-guess model is the better default. Diffusion earns its cost when you need what regression cannot give: many futures for the cases that really branch, and a way to steer predictions with rules after training.

If you build any model that outputs several guesses, you can run my cheapest test in an afternoon. Compare your top guesses with the same number of random samples from the model. If the gap is small, your model is not using its guesses well.

The viewer in the repo shows 40 test scenes with all 64 sampled futures and what really happened.

*Code, pre-registration and viewer: [github.com/ZFayFay/waymo-motion-diffusion](https://github.com/ZFayFay/waymo-motion-diffusion). Credit: Chiyu Max Jiang, Andre Cornman, Cheolho Park, Ben Sapp, Yin Zhou and Dragomir Anguelov, "MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion" (CVPR 2023); Waymo Open Motion Dataset (Ettinger et al., ICCV 2021), used under its non-commercial license; Tero Karras et al., "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022); Balakrishnan Varadarajan et al., "MultiPath++" (ICRA 2022).*
