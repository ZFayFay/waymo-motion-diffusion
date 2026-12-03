"""Write analysis.ipynb, which only reads results.json, results/ and figures/. Run it with
    jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# A laptop rebuild of Waymo's MotionDiffuser: results\n\nTraining and scoring ran on a MacBook Pro (`run_mac.sh`). This notebook reads what they wrote: `results/test_metrics.npz` (one row per test road user, one column per model and metric), `results.json` (from `src/analyze.py`) and the figures. All data is real (Waymo Open Motion Dataset v1.3.1); nothing is simulated."),
    code('import json\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import Image, display\n\nROOT = Path.cwd()\nr = json.load(open(ROOT / "results.json"))\nz = np.load(ROOT / "results" / "test_metrics.npz", allow_pickle=True)\nprint(r["n_agents"], "road users in", r["n_scenarios"], "test scenes;", r["agent_types"])\nprint("dev choices: tau =", r["dev_choices"]["tau"], "m, guidance weight =", r["dev_choices"]["guide_w"])'),
    md("## 1. Main table (mean over two seeds; 95% intervals resample scenes)"),
    code('def fmt(e, pct=False):\n    if e is None:\n        return ""\n    k = 100 if pct else 1\n    return f"{k * e[\'value\']:.2f} [{k * e[\'ci95\'][0]:.2f}, {k * e[\'ci95\'][1]:.2f}]"\n\nrows = {}\nfor m, t in r["main_table"].items():\n    rows[m] = {"minADE 8s (m)": fmt(t["minADE_8s"]), "minFDE 8s (m)": fmt(t["minFDE_8s"]), "miss 8s (%)": fmt(t["miss_8s"], True), "off-road cars (%)": fmt(t["offroad_vehicles"], True)}\npd.DataFrame(rows).T'),
    md("## 2. Pre-registered hypotheses"),
    code('pd.set_option("display.max_colwidth", None)\nH = r["hypotheses"]\npd.DataFrame([(k, v["claim"], "PASS" if v["pass"] else "FAIL") for k, v in H.items()], columns=["#", "claim", "verdict"]).set_index("#")'),
    code('def show(e):\n    return f"{e[\'value\']:+.3f} [{e[\'ci95\'][0]:+.3f}, {e[\'ci95\'][1]:+.3f}]"\n\nprint("H1 PCA minus raw, minFDE 8 s (m):", show(H["H1"]["pca_minus_raw_m"]))\nprint("H2 diffusion minus regression, minFDE 8 s (m):", show(H["H2"]["diffusion_minus_regression_m"]))\nprint("H3 diffusion minus regression, miss 8 s:", show(H["H3"]["diffusion_minus_regression"]))\nprint("H4 guided vs unguided, cars: off-road", show(H["H4"]["offroad_relative_change"]), " minADE", show(H["H4"]["minADE_8_relative_change"]))\nprint("H5 aggregated minus random 6, minFDE 8 s (m):", show(H["H5"]["aggregated_minus_random_m"]))\nfor k, v in H["H6"]["relative_to_constvel"].items():\n    print("H6", k, "relative to constant velocity:", show(v))'),
    md("## 3. A spot check straight from the per-road-user file\n\nRecomputing two numbers from `test_metrics.npz` without the analysis code (plain means over road users with a known position at 8 s)."),
    code('both = lambda a, b: ~np.isnan(a) & ~np.isnan(b)\nreg = np.mean([z[f"regression_s{s}:main__minFDE_8"] for s in (0, 1)], 0)\ndif = np.mean([z[f"diffusion_pca_s{s}:main__minFDE_8"] for s in (0, 1)], 0)\nok = both(reg, dif)\nprint("regression", reg[ok].mean().round(3), "diffusion", dif[ok].mean().round(3), "agents", ok.sum())'),
    md("## 4. Checks fixed in advance"),
    code('c = r["checks"]\nprint("diffusion minus regression, minFDE 8 s, by type:", {k: show(v) for k, v in c["by_type_diffusion_minus_regression_minFDE_8"].items()})\nprint("per seed:", {s: {h: show(e) for h, e in v.items()} for s, v in c["per_seed"].items()})\nprint("by speed:", {k: {m: show(e) for m, e in v.items()} for k, v in c["by_speed_diffusion_minus_regression"].items()})\nprint("by horizon:", {k: {m: show(e) for m, e in v.items()} for k, v in c["by_horizon_diffusion_minus_regression"].items()})\nprint("half data:", {k: show(v) for k, v in c["half_data"].items()})\nprint("data gain (added after the results):", {k: show(v) for k, v in c["data_gain_full_minus_half_minFDE_8"].items()})\nprint("guidance weights (seed 0):", {w: {k: show(e) for k, e in v.items()} for w, v in c["guidance_weights_seed0"].items()})\nprint("miss by type, diffusion minus regression:", {k: show(v) for k, v in c["by_type_diffusion_minus_regression_miss_8"].items()})\nprint("miss by type, aggregated minus random 6 (added after the results):", {k: show(v) for k, v in c["by_type_aggregated_minus_random6_miss_8"].items()})\nprint("real car paths off-road by my measure:", show(c["truth_offroad_vehicles"]))'),
    code('for f in ["01_accuracy", "02_miss_gaps", "03_guidance", "04_data", "05_examples"]:\n    p = ROOT / "figures" / f"{f}.png"\n    if p.exists():\n        display(Image(str(p), width=820))'),
    md("## 5. Limits\n\nLaptop scale (about 4% of training files, 128-dimension models, 20,000 steps each), one road user at a time, and my own off-road measure. See the README for deviations from the plan."),
]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}), ROOT / "analysis.ipynb")
print("notebook written")
