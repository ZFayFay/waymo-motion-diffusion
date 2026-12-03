# Data source

- Waymo Open Motion Dataset v1.3.1 (October 2025), scenario format, `gs://waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario/`, downloaded November 29, 2026 under the Waymo Open Dataset license (non-commercial use). The data itself is not in this repository.
- Training: shards `training.tfrecord-00000` to `-00039` of 1,000 (the first 40 by index; 17 GB). 87,312 road users to predict; 67,283 with a known position at 8 s were used for training.
- Validation: shards `validation.tfrecord-00000` to `-00029` of 150 (7.7 GB). Shards 0 to 4 are the dev set (6,349 road users), shards 5 to 29 the test set (32,110 road users in 7,401 scenes).
- `src/data.py` turns each shard into arrays (`data/processed/`, not committed).
