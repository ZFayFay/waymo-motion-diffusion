#!/bin/bash
# One command to run everything on a Mac with Apple silicon:
#     bash ~/Downloads/waymo-motion-diffusion/run_mac.sh
# It is safe to run again: every stage skips work that is already done. Logs go to logs/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs data/raw/training data/raw/validation runs results
exec > >(tee -a logs/run_mac.log) 2>&1
echo "=== $(date) start"

# 1. Python environment (miniforge) with PyTorch and the Google Cloud CLI
CONDA="$HOME/miniforge3/bin/conda"
if ! "$CONDA" env list | grep -q "^waymo "; then
  "$CONDA" create -y -n waymo -c conda-forge python=3.12 google-cloud-sdk
fi
PY="$HOME/miniforge3/envs/waymo/bin/python"
GS="$HOME/miniforge3/envs/waymo/bin/gsutil"
"$PY" -m pip install -q torch numpy pandas matplotlib pytest "protobuf>=7.35"
"$PY" -m pip freeze > logs/pip_freeze.txt
"$PY" -c "import torch; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"

# 2. Sign in once with the Google account that accepted the Waymo Open Dataset license
if ! "$HOME/miniforge3/envs/waymo/bin/gcloud" auth list --format="value(account)" | grep -q "@"; then
  "$HOME/miniforge3/envs/waymo/bin/gcloud" auth login
fi

# 3. Download (bucket and shard counts are in config.sh, written after checking the download page)
source ./config.sh
for k in $(seq 0 $((N_TRAIN - 1))); do
  f=$(printf "training.tfrecord-%05d-of-%05d" "$k" "$TRAIN_TOTAL")
  [ -s "data/raw/training/$f" ] || "$GS" -q cp "$BUCKET/training/$f" data/raw/training/
done
for k in $(seq 0 $((N_VAL - 1))); do
  f=$(printf "validation.tfrecord-%05d-of-%05d" "$k" "$VAL_TOTAL")
  [ -s "data/raw/validation/$f" ] || "$GS" -q cp "$BUCKET/validation/$f" data/raw/validation/
done
du -sh data/raw/* | tee logs/download_size.txt

# 4. Arrays for every shard
caffeinate -i "$PY" src/prepare.py

# 5. Speed check, then wait for the go signal (the GO file) before training
caffeinate -i "$PY" src/train.py --model diffusion_pca --seed 99 --steps 300 > logs/speed_check.txt 2>&1 || true
caffeinate -i "$PY" src/train.py --model regression --seed 99 --steps 300 >> logs/speed_check.txt 2>&1 || true
rm -rf runs/diffusion_pca_s99 runs/regression_s99
echo "waiting for GO file"; while [ ! -f GO ]; do sleep 60; done
source ./config.sh

# 6. Train (same number of steps for every model), then evaluate
for spec in "regression 0" "diffusion_pca 0" "diffusion_raw 0" "regression 1" "diffusion_pca 1" "diffusion_raw 1"; do
  set -- $spec
  [ -f "runs/$1_s$2/model.pt" ] || caffeinate -i "$PY" src/train.py --model "$1" --seed "$2" --steps "$STEPS"
done
for m in regression diffusion_pca; do
  [ -f "runs/${m}_s0_half/model.pt" ] || caffeinate -i "$PY" src/train.py --model "$m" --seed 0 --steps "$STEPS" --half
done
[ -f results/dev_choices.json ] || (cd src && caffeinate -i "$PY" choose_on_dev.py tau)
TAU=$("$PY" -c "import json; print(json.load(open('results/dev_choices.json'))['tau'])")
[ -f results/dev_metrics.npz ] || caffeinate -i "$PY" src/evaluate.py --split dev --tau "$TAU"
[ -f results/dev_choices.args ] || (cd src && caffeinate -i "$PY" choose_on_dev.py guide)
[ -f results/test_metrics.npz ] || caffeinate -i "$PY" src/evaluate.py --split test $(cat results/dev_choices.args)
echo "=== $(date) done"
