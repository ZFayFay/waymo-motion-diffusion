"""Charts from results.json, results/dev_choices.json and viewer/scenes.js. Usage: python src/make_figures.py"""
import json
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
BLUE, ORANGE, PURPLE, PINK, GREEN, INK, GREY, LIGHT = "#2f6fdb", "#d9822b", "#8a4fd6", "#c2417a", "#1a9a50", "#191919", "#666666", "#c9d4e3"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "font.family": "DejaVu Sans"})
NAMES = {"regression": "Regression\n(6 learned guesses)", "diffusion_pca": "Diffusion,\nPCA (Waymo's trick)", "guided": "Diffusion, PCA,\nroad guidance",
         "random6": "Diffusion, PCA,\n6 random samples", "diffusion_raw": "Diffusion,\nraw coordinates"}
COLORS = {"regression": ORANGE, "diffusion_pca": BLUE, "guided": PURPLE, "random6": LIGHT, "diffusion_raw": PINK}


def foot(fig, text):
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(text, 110)), color=GREY, fontsize=11.5)


def bars(ax, items, fmt):
    for i, (lab, e, c) in enumerate(items):
        ax.barh(i, e["value"], color=c, height=0.62)
        ax.errorbar(e["value"], i, xerr=[[e["value"] - e["ci95"][0]], [e["ci95"][1] - e["value"]]], color=INK, capsize=4, lw=1.4)
        ax.text(e["ci95"][1] + ax.get_xlim()[1] * 0.015, i, fmt(e["value"]), va="center", fontsize=14, fontweight="bold")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([x[0] for x in items])
    ax.invert_yaxis()


def fig_accuracy(r):
    m = r["main_table"]
    order = ["regression", "diffusion_pca", "guided", "random6", "diffusion_raw"]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 7.2)
    bars(ax, [(NAMES[k], m[k]["minFDE_8s"], COLORS[k]) for k in order], lambda v: f"{v:.2f} m")
    ax.set_xlabel("Closest of 6 guesses to the true position at 8 s (minFDE, meters)")
    ax.set_title("The plain regression model was the most accurate")
    foot(fig, f"{r['n_agents']:,} road users in {r['n_scenarios']:,} test scenes of the Waymo Open Motion Dataset; "
              f"{m['regression']['minFDE_8s']['n_agents']:,} have a known position at 8 s. Constant velocity: {m['constvel']['minFDE_8s']['value']:.1f} m. "
              "Lines: 95% intervals, resampling scenes. Each model is the average of two training seeds.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "01_accuracy.png", dpi=160)


def fig_gaps(r):
    c = r["checks"]
    rows = [("All, 3 s", c["by_horizon_diffusion_minus_regression"]["3s"]["miss"]),
            ("All, 5 s", c["by_horizon_diffusion_minus_regression"]["5s"]["miss"]),
            ("All, 8 s", c["by_horizon_diffusion_minus_regression"]["8s"]["miss"]),
            ("Moving faster than 5 m/s, 8 s", c["by_speed_diffusion_minus_regression"]["above_5_m_s"]["miss_8"]),
            ("Slower than 5 m/s, 8 s", c["by_speed_diffusion_minus_regression"]["below_5_m_s"]["miss_8"])]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for i, (lab, e) in enumerate(rows):
        col = BLUE if e["ci95"][1] < 0 else ORANGE
        ax.plot([100 * e["ci95"][0], 100 * e["ci95"][1]], [i, i], color=col, lw=3)
        ax.plot(100 * e["value"], i, "o", color=col, ms=11)
        if e["value"] < 0:
            ax.text(100 * e["ci95"][0] - 0.25, i, f"{100 * e['value']:+.1f} pts", va="center", ha="right", fontsize=14)
        else:
            ax.text(100 * e["ci95"][1] + 0.25, i, f"{100 * e['value']:+.1f} pts", va="center", fontsize=14)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([x[0] for x in rows])
    ax.invert_yaxis()
    ax.set_xlim(-3.5, 6)
    ax.set_xlabel("Miss rate of diffusion minus miss rate of regression (percentage points)")
    ax.set_title("Diffusion missed less only for fast movers")
    foot(fig, "A miss: none of the 6 guesses is within the Waymo challenge's distance limits of the true position, scaled by speed. "
              "Left of zero (blue) favors diffusion. Lines: 95% intervals, resampling scenes.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "02_miss_gaps.png", dpi=160)


def fig_guidance(r, ch):
    dev = ch["guide_dev_table"]
    gw = r["checks"]["guidance_weights_seed0"]
    fig, ax = plt.subplots(figsize=(11, 6.4))
    near = [w for w in sorted(dev, key=float) if dev[w]["minADE_8_change"] < 0.12]
    far = [w for w in sorted(dev, key=float) if w not in near]
    ax.plot([100 * dev[w]["minADE_8_change"] for w in near], [-100 * dev[w]["offroad_change"] for w in near], "o", color=GREY, ms=9,
            label="Tuning set (accuracy over all road users)")
    for w in near:
        ax.annotate(f"w = {w}", (100 * dev[w]["minADE_8_change"], -100 * dev[w]["offroad_change"]), xytext=(-12, 10), textcoords="offset points",
                    fontsize=12, color=GREY, ha="right")
    for w, e in gw.items():
        x, y = e["minADE_8_relative_change"], e["offroad_relative_change"]
        ax.errorbar(100 * x["value"], -100 * y["value"], xerr=[[100 * (x["value"] - x["ci95"][0])], [100 * (x["ci95"][1] - x["value"])]],
                    yerr=[[100 * (y["ci95"][1] - y["value"])], [100 * (y["value"] - y["ci95"][0])]], fmt="o", color=PURPLE, ms=10, capsize=4,
                    label="Test set (cars, seed 0)" if w == list(gw)[0] else None)
        ax.annotate(f"w = {w}", (100 * x["value"], -100 * y["value"]), xytext=(10, -18), textcoords="offset points", fontsize=12, color=PURPLE)
    ax.axhline(30, color=INK, ls="--", lw=1.2)
    ax.axvline(5, color=INK, ls=":", lw=1.2)
    ax.text(9.8, 31.2, "pre-registered bar: 30% fewer off-road points", ha="right", fontsize=12)
    ax.text(5.15, 2, "5% accuracy limit", fontsize=12)
    note = "\n".join(f"w = {float(w):g}: minADE {100 * dev[w]['minADE_8_change']:+.0f}%, {-100 * dev[w]['offroad_change']:.0f}% fewer off-road" for w in far)
    ax.text(9.8, 48, f"Off the chart (tuning set)\n{note}", ha="right", va="top", fontsize=11.5, color=GREY)
    ax.set_xlim(-1, 10)
    ax.set_ylim(0, 50)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Change in minADE at 8 s (positive = less accurate)")
    ax.set_ylabel("Fewer predicted points off the road")
    ax.set_title("Guidance trades accuracy for staying on the road")
    ax.legend(frameon=False, loc="center right", fontsize=12.5)
    foot(fig, f"Off-road: a predicted point more than 3 m from any lane center. Real cars' own paths are off-road by this measure "
              f"{100 * r['checks']['truth_offroad_vehicles']['value']:.1f}% of the time. The rule picked w = {ch['guide_w']:g}, the largest weight within 2% accuracy on the tuning set.")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "03_guidance.png", dpi=160)


def fig_data(r):
    h = r["checks"]["half_data"]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    x = np.array([0, 1])
    for k, half, full, col, lab in (("regression", "regression_half", "regression_seed0_full", ORANGE, "Regression"),
                                     ("diffusion_pca", "diffusion_pca_half", "diffusion_pca_seed0_full", BLUE, "Diffusion, PCA")):
        v = [h[half]["value"], h[full]["value"]]
        lo = [h[half]["ci95"][0], h[full]["ci95"][0]]
        hi = [h[half]["ci95"][1], h[full]["ci95"][1]]
        ax.errorbar(x, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt="-o", color=col, lw=2.8, ms=10, capsize=5, label=lab)
        ax.text(1.05, v[1], f"{v[1]:.2f} m", va="center", color=col, fontsize=14, fontweight="bold")
        ax.text(-0.05, v[0], f"{v[0]:.2f} m", va="center", ha="right", color=col, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    n_half = json.load(open(ROOT / "runs" / "regression_s0_half" / "meta.json"))["train_agents"]
    n_full = json.load(open(ROOT / "runs" / "regression_s0" / "meta.json"))["train_agents"]
    ax.set_xticklabels([f"Half the training data\n({n_half:,} road users)", f"All of it\n({n_full:,})"])
    ax.set_xlim(-0.45, 1.4)
    ax.set_ylabel("minFDE at 8 s (m)")
    g = r["checks"]["data_gain_full_minus_half_minFDE_8"]
    ratio = g["regression"]["value"] / g["diffusion_pca"]["value"]
    assert 2.5 < ratio < 3.5, "the title says three times"
    ax.set_title("Regression gained three times as much from\ndoubling the data")
    ax.legend(frameon=False, loc="upper right")
    foot(fig, "Seed-0 models, same 20,000 training steps for every run. Lines: 95% intervals, resampling test scenes. The vertical axis does not start at zero.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "04_data.png", dpi=160)


def load_scenes():
    t = (ROOT / "viewer" / "scenes.js").read_text()
    return json.loads(t[t.index("=") + 1: t.rindex(";")])


def draw_scene(ax, s, show=("samples", "diffusion_pca", "regression"), lim=None):
    for m in s["map"]:
        p = np.array(m["p"])
        col = "#6f6f69" if m["t"] == "road_edge" else "#d9c79a" if m["t"] == "crosswalk" else "#c4c4bd"
        ax.plot(-p[:, 1], p[:, 0], color=col, lw=1.6 if m["t"] == "road_edge" else 1.0, ls="--" if m["t"] == "road_line" else "-", zorder=1)
    for n in s["neighbors"]:
        n = np.array(n)
        if len(n):
            ax.plot(-n[:, 1], n[:, 0], color="#9a9a93", lw=1.5, zorder=2)
            ax.plot(-n[-1, 1], n[-1, 0], "o", color="#9a9a93", ms=4, zorder=2)
    if "samples" in show:
        for t in s["samples"]:
            t = np.array([[0, 0]] + t)
            ax.plot(-t[:, 1], t[:, 0], color=BLUE, alpha=0.16, lw=1.1, zorder=3)
    for k, col in (("regression", ORANGE), ("diffusion_pca", BLUE), ("guided", PURPLE)):
        if k in show:
            for t in s["pred"][k]:
                t = np.array([[0, 0]] + t)
                ax.plot(-t[:, 1], t[:, 0], color=col, lw=2.2, zorder=4)
    tr = np.array([[0, 0]] + s["truth"])
    ax.plot(-tr[:, 1], tr[:, 0], color=GREEN, lw=3.4, zorder=5)
    h = np.array(s["history"])
    ax.plot(-h[:, 1], h[:, 0], color=INK, lw=3, zorder=5)
    ax.plot(0, 0, "o", color=INK, ms=7, zorder=6)
    pts = np.vstack([tr, *[np.array(t) for t in s["pred"]["diffusion_pca"]], *[np.array(t) for t in s["pred"]["regression"]]])
    r_ = lim or max(25, np.abs(pts).max() * 1.1)
    ax.set_xlim(-r_, r_)
    ax.set_ylim(-r_ * 0.3, r_ * 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def pick_examples(scenes, n=4):
    """Fixed rule, no looking at errors: the vehicles among the exported scenes whose true path turns the most."""
    def turn(s):
        tr = np.array(s["truth"])
        return abs(np.arctan2(tr[-1, 1], max(tr[-1, 0], 1e-3))) if len(tr) > 5 else 0
    veh = [s for s in scenes if s["type"] == "vehicle" and len(s["truth"]) > 70]
    return sorted(veh, key=turn, reverse=True)[:n]


def fig_examples(scenes):
    ex = pick_examples(scenes)
    fig, axes = plt.subplots(1, len(ex), figsize=(15, 5.4))
    for ax, s in zip(axes, ex):
        draw_scene(ax, s)
        ax.set_title(f"{s['speed']:.0f} m/s", fontsize=14, loc="center", fontweight="normal")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=INK, lw=3), Line2D([], [], color=GREEN, lw=3.4), Line2D([], [], color=BLUE, alpha=0.4, lw=1.5),
                Line2D([], [], color=BLUE, lw=2.2), Line2D([], [], color=ORANGE, lw=2.2)],
               ["Past 1 s", "What happened (8 s)", "64 diffusion samples", "Diffusion, 6 kept", "Regression, 6 guesses"],
               loc="upper center", ncol=5, frameon=False, fontsize=12.5)
    foot(fig, "Real test scenes, each road user in its own frame (driving up). Chosen by a fixed rule before looking at errors: "
              "the four exported vehicles whose real path turns the most. Gray: the 128 nearest map segments the model sees, and nearby road users. Scales differ by panel.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(FIG / "05_examples.png", dpi=160)


def fig_cover(scenes, r):
    s = pick_examples(scenes, 1)[0]
    fig = plt.figure(figsize=(16, 9), facecolor="#0f1724")
    ax = fig.add_axes([0.5, 0.02, 0.48, 0.96])
    ax.set_facecolor("#0f1724")
    for m in s["map"]:
        p = np.array(m["p"])
        ax.plot(-p[:, 1], p[:, 0], color="#3a4658" if m["t"] != "road_edge" else "#6b7a90", lw=1.4, zorder=1)
    for t in s["samples"]:
        t = np.array([[0, 0]] + t)
        ax.plot(-t[:, 1], t[:, 0], color="#6ea8ff", alpha=0.35, lw=1.4)
    tr = np.array([[0, 0]] + s["truth"])
    ax.plot(-tr[:, 1], tr[:, 0], color="#3fe08a", lw=4)
    h = np.array(s["history"])
    ax.plot(-h[:, 1], h[:, 0], color="white", lw=4)
    ax.plot(0, 0, "o", color="white", ms=10)
    pts = np.vstack([tr] + [np.array(t) for t in s["samples"]])
    rr = max(25, np.abs(pts).max() * 1.05)
    ax.set_xlim(-rr, rr)
    ax.set_ylim(-rr * 0.25, rr * 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.05, 0.70, "64 possible futures", color="white", fontsize=50, fontweight="bold")
    fig.text(0.05, 0.60, "for every car", color="white", fontsize=50, fontweight="bold")
    fig.text(0.05, 0.47, "A laptop rebuild of Waymo's MotionDiffuser\non real Waymo Open Motion Dataset scenes", color="#c9d4e3", fontsize=24)
    fig.text(0.05, 0.12, "Blue: what the diffusion model imagined.  Green: what happened.", color="#8fa0b8", fontsize=17)
    fig.savefig(FIG / "cover.png", dpi=100, facecolor=fig.get_facecolor())


def main():
    FIG.mkdir(exist_ok=True)
    tag = os.environ.get("EVAL_TAG", "_v2")            # the second evaluation is the default; EVAL_TAG="" redraws the first
    r = json.load(open(ROOT / f"results{tag}.json"))
    ch = json.load(open(ROOT / "results" / f"dev_choices{tag}.json"))
    fig_accuracy(r)
    fig_gaps(r)
    fig_guidance(r, ch)
    fig_data(r)
    if (ROOT / "viewer" / "scenes.js").exists():                 # the viewer scenes use the second evaluation's code and choices
        sc = load_scenes()
        fig_examples(sc)
        fig_cover(sc, r)
    print("figures written")


if __name__ == "__main__":
    main()
