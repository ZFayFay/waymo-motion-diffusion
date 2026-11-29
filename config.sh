# Settings read by run_mac.sh. Motion Dataset v1.3.1 (October 2025), scenario format.
BUCKET="gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario"
N_TRAIN_WANT=40          # first 40 training shards by index (about 4% of training)
N_VAL_WANT=30            # validation shards 0-4 = dev, 5-29 = test (prereg.md)

# Download by listing the bucket, so file names never have to be guessed. Already-downloaded files are skipped.
_gs="$HOME/miniforge3/envs/waymo/bin/gsutil"
_get() {   # $1 = split folder, $2 = how many
  local list
  list=$("$_gs" ls "$BUCKET/$1/" | grep -E 'tfrecord-[0-9]{5}-of-[0-9]{5}$' | sort | sed -n "1,${2}p") || {
    echo "Could not list $BUCKET/$1/ - is this Google account signed in and allowed?"; "$_gs" ls "$BUCKET/" || true; exit 1; }
  for f in $list; do
    [ -s "data/raw/$1/$(basename "$f")" ] || "$_gs" -q cp "$f" "data/raw/$1/"
  done
}
if [ -z "${_DOWNLOADED:-}" ]; then
  _get training "$N_TRAIN_WANT"
  _get validation "$N_VAL_WANT"
  _DOWNLOADED=1
fi
# run_mac.sh's own download loops are switched off: everything is fetched above.
N_TRAIN=0
N_VAL=0
TRAIN_TOTAL=1000
VAL_TOTAL=150

# Training length, fixed before any model is trained: the same number of steps for every model, set so the 8 training
# runs fit in about 16 hours at the slower of the two speeds measured in logs/speed_check.txt, rounded down to 1,000
# and capped at 60,000. If the speed check is missing, 60,000.
STEPS=60000
if [ -f logs/speed_check.txt ]; then
  _sec=$(grep -Eo 'step 300 loss [0-9.]+ [0-9]+s' logs/speed_check.txt | grep -Eo '[0-9]+s$' | tr -d s | sort -n | tail -1 || true)
  if [ -n "$_sec" ] && [ "$_sec" -gt 0 ]; then
    STEPS=$(( 16 * 3600 / 8 * 300 / _sec / 1000 * 1000 ))
    [ "$STEPS" -gt 60000 ] && STEPS=60000
    [ "$STEPS" -lt 5000 ] && STEPS=5000
  fi
fi
echo "STEPS=$STEPS" > logs/steps.txt
