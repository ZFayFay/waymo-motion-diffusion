"""Turn downloaded shards into arrays, one output file per shard, in parallel. Skips shards already done.
    python src/prepare.py
Split rule (prereg.md): validation shards 0-4 -> dev, 5-29 -> test. Training shards -> train.
"""
import glob
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def job(args):
    src, out = args
    import data
    try:
        n = data.process_files([src], out)
        return out, n, None
    except Exception as e:  # report, keep going
        return out, 0, repr(e)


def plan():
    jobs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "raw" / "*" / "*tfrecord*"))):
        split = Path(f).parent.name
        k = int(re.search(r"-(\d{5})-of-", f).group(1))
        if split == "training":
            name = f"train_{k:05d}"
        elif split == "validation":
            name = f"dev_{k:05d}" if k < 5 else f"test_{k:05d}"
        else:
            continue
        out = ROOT / "data" / "processed" / f"{name}.npz"
        if not out.exists():
            jobs.append((f, str(out)))
    return jobs


if __name__ == "__main__":
    jobs = plan()
    print(len(jobs), "shards to process", flush=True)
    with ProcessPoolExecutor() as ex:
        for out, n, err in ex.map(job, jobs):
            print(Path(out).name, n, err or "", flush=True)
