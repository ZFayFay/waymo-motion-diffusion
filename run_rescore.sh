#!/bin/bash
# Second evaluation (v2) with two fixes found in review (see prereg_v2.md). No retraining; first results are kept.
#     bash ~/Downloads/waymo-motion-diffusion/run_rescore.sh
# Safe to run again: finished models are cached in results/dev_v2_runs and results/test_v2_runs.
set -euo pipefail
cd "$(dirname "$0")"
exec > >(tee -a logs/run_rescore.log) 2>&1
echo "=== $(date) rescore start"
PY="$HOME/miniforge3/envs/waymo/bin/python"
export EVAL_TAG=_v2
"$PY" -m pytest -q tests -k "not results_file and not post_style" > logs/pytest_v2.txt 2>&1 || { tail -1 logs/pytest_v2.txt; echo "tests failed: details in logs/pytest_v2.txt"; exit 1; }
tail -1 logs/pytest_v2.txt
[ -f results/dev_choices_v2.json ] || (cd src && caffeinate -i "$PY" choose_on_dev.py tau)
TAU=$("$PY" -c "import json; print(json.load(open('results/dev_choices_v2.json'))['tau'])")
[ -f results/dev_v2_metrics.npz ] || caffeinate -i "$PY" src/evaluate.py --split dev --tag _v2 --tau "$TAU" --runs diffusion_pca_s0
[ -f results/dev_choices_v2.args ] || (cd src && caffeinate -i "$PY" choose_on_dev.py guide)
[ -f results/test_v2_metrics.npz ] || caffeinate -i "$PY" src/evaluate.py --split test --tag _v2 $(cat results/dev_choices_v2.args)
"$PY" src/analyze.py
echo "=== $(date) rescore done"
