"""Read Waymo Open Motion Dataset scenario shards and turn each agent to predict into fixed-size arrays.

No TensorFlow needed: a TFRecord file is a sequence of [length uint64][crc uint32][bytes][crc uint32], and each record
is a serialized `Scenario` protocol buffer (protos in src/protos, compiled with grpcio-tools).

Everything is expressed in the target agent's frame: origin at its position at the current time (index 10), x axis
along its heading. Usage:
    python src/data.py <shard.tfrecord> [<shard2> ...] --out data/processed/<name>.npz
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "protos"))
from waymo_open_dataset.protos import scenario_pb2  # noqa: E402

HIST, FUT, CUR = 11, 80, 10                 # history steps incl. current, future steps, index of the current time
N_NEI, N_POLY, N_PTS, N_TL = 32, 128, 10, 16
N_LANE_PTS = 3000                            # lane-center points kept for the off-road measure and guidance
LANE_SPACING, LANE_RADIUS = 2.0, 200.0       # meters
POLY_RADIUS = 100.0
MAP_TYPES = ["lane_freeway", "lane_surface", "lane_bike", "road_line", "road_edge", "crosswalk", "speed_bump", "stop_sign"]


def read_tfrecord(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            f.read(4)
            yield data


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])      # world -> local for a frame rotated by theta


def track_array(track):
    """(91, 8): x, y, heading, vx, vy, length, width, valid."""
    return np.array([[s.center_x, s.center_y, s.heading, s.velocity_x, s.velocity_y, s.length, s.width, float(s.valid)]
                     for s in track.states], dtype=np.float64)


def map_polylines(scenario):
    """List of (points (n, 2), type index) for every map feature, plus lane-center points of driving lanes."""
    polys, lanes = [], []
    for f in scenario.map_features:
        kind = f.WhichOneof("feature_data")
        if kind == "lane":
            pts = np.array([[p.x, p.y] for p in f.lane.polyline])
            t = {1: 0, 2: 1, 3: 2}.get(f.lane.type, 1)
            if f.lane.type in (1, 2) and len(pts):
                lanes.append(pts)
        elif kind == "road_line":
            pts, t = np.array([[p.x, p.y] for p in f.road_line.polyline]), 3
        elif kind == "road_edge":
            pts, t = np.array([[p.x, p.y] for p in f.road_edge.polyline]), 4
        elif kind == "crosswalk":
            pts, t = np.array([[p.x, p.y] for p in f.crosswalk.polygon]), 5
        elif kind == "speed_bump":
            pts, t = np.array([[p.x, p.y] for p in f.speed_bump.polygon]), 6
        elif kind == "stop_sign":
            pts, t = np.array([[f.stop_sign.position.x, f.stop_sign.position.y]]), 7
        else:
            continue
        if len(pts):
            polys.append((pts, t))
    return polys, lanes


def resample(pts, spacing):
    """Points along a polyline every `spacing` meters (keeps the ends)."""
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return pts[:1]
    q = np.append(np.arange(0, s[-1], spacing), s[-1])
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def split_segments(pts, t):
    """Cut a polyline resampled at 1 m into segments of N_PTS points (about 9 m each)."""
    p = resample(pts, 1.0)
    out = []
    for i in range(0, max(len(p) - 1, 1), N_PTS - 1):
        seg = p[i:i + N_PTS]
        out.append((seg, t))
    return out


def agent_features(arr, origin, R, obj_type=None):
    """(HIST, 7): x, y, cos, sin, vx, vy, valid in the local frame (+3 type one-hot if obj_type given)."""
    h = arr[:HIST]
    xy = (h[:, :2] - origin) @ R.T
    v = h[:, 3:5] @ R.T
    ang = h[:, 2] - np.arctan2(R[0, 1], R[0, 0])
    f = np.concatenate([xy, np.cos(ang)[:, None], np.sin(ang)[:, None], v, h[:, 7:8]], 1)
    f[h[:, 7] == 0] = 0
    if obj_type is not None:
        oh = np.zeros((HIST, 3))
        if 1 <= obj_type <= 3:
            oh[:, obj_type - 1] = 1
        f = np.concatenate([f, oh], 1)
    return f


def process_scenario(sc):
    """Yield one dict of arrays per agent in tracks_to_predict."""
    tracks = [track_array(t) for t in sc.tracks]
    types = [t.object_type for t in sc.tracks]
    polys, lanes = map_polylines(sc)
    segs = [s for pts, t in polys for s in split_segments(pts, t)]
    seg_xy = [s[0] for s in segs]
    seg_t = np.array([s[1] for s in segs]) if segs else np.zeros(0, int)
    lane_pts = np.concatenate([resample(p, LANE_SPACING) for p in lanes]) if lanes else np.zeros((0, 2))
    tl = []
    if len(sc.dynamic_map_states) > CUR:
        for ls in sc.dynamic_map_states[CUR].lane_states:
            tl.append([ls.stop_point.x, ls.stop_point.y, ls.state])
    tl = np.array(tl, dtype=np.float64).reshape(-1, 3)

    for req in sc.tracks_to_predict:
        i = req.track_index
        a = tracks[i]
        if a[CUR, 7] == 0:
            continue
        origin, heading = a[CUR, :2].copy(), a[CUR, 2]
        R = rot(heading)
        hist = agent_features(a, origin, R)

        # neighbors: valid now, nearest first
        cand = [j for j in range(len(tracks)) if j != i and tracks[j][CUR, 7] > 0]
        d = np.array([np.linalg.norm(tracks[j][CUR, :2] - origin) for j in cand])
        nei = np.zeros((N_NEI, HIST, 10), np.float32)
        for k, j in enumerate(np.array(cand)[np.argsort(d)][:N_NEI] if cand else []):
            nei[k] = agent_features(tracks[j], origin, R, types[j])

        # map segments: nearest N_POLY within POLY_RADIUS
        poly = np.zeros((N_POLY, N_PTS, 4 + len(MAP_TYPES)), np.float32)
        if segs:
            dmin = np.array([np.min(np.linalg.norm(s - origin, axis=1)) for s in seg_xy])
            keep = [k for k in np.argsort(dmin) if dmin[k] < POLY_RADIUS][:N_POLY]
            for m, k in enumerate(keep):
                p = (seg_xy[k] - origin) @ R.T
                dirs = np.diff(p, axis=0, append=p[-1:]) if len(p) > 1 else np.zeros_like(p)
                if len(p) > 1:
                    dirs[-1] = dirs[-2]
                n = np.linalg.norm(dirs, axis=1, keepdims=True)
                dirs = np.divide(dirs, n, out=np.zeros_like(dirs), where=n > 0)
                poly[m, :len(p), :2] = p
                poly[m, :len(p), 2:4] = dirs
                poly[m, :len(p), 4 + seg_t[k]] = 1

        # lane-center points for the off-road measure
        lane = np.full((N_LANE_PTS, 2), 1e4, np.float32)          # far away = padding
        if len(lane_pts):
            dl = np.linalg.norm(lane_pts - origin, axis=1)
            sel = np.argsort(dl)[:N_LANE_PTS]
            sel = sel[dl[sel] < LANE_RADIUS]
            lane[:len(sel)] = (lane_pts[sel] - origin) @ R.T

        # traffic lights at the current time
        tls = np.zeros((N_TL, 2 + 9), np.float32)
        if len(tl):
            dt = np.linalg.norm(tl[:, :2] - origin, axis=1)
            for m, k in enumerate(np.argsort(dt)[:N_TL]):
                tls[m, :2] = (tl[k, :2] - origin) @ R.T
                tls[m, 2 + int(tl[k, 2]) % 9] = 1

        fut = a[HIST:HIST + FUT]
        fxy = (fut[:, :2] - origin) @ R.T
        fhead = fut[:, 2] - heading
        yield {
            "hist": hist.astype(np.float32), "nei": nei, "poly": poly.astype(np.float16), "lane": lane.astype(np.float16),
            "tl": tls, "fut": fxy.astype(np.float32), "fut_valid": fut[:, 7].astype(bool), "fut_head": fhead.astype(np.float32),
            "speed": np.float32(np.hypot(a[CUR, 3], a[CUR, 4])), "type": np.int8(types[i]),
            "scenario": sc.scenario_id, "track_id": np.int32(sc.tracks[i].id),
        }


def process_files(paths, out):
    rows = []
    for p in paths:
        for rec in read_tfrecord(p):
            sc = scenario_pb2.Scenario()
            sc.ParseFromString(rec)
            rows.extend(process_scenario(sc))
    keys = rows[0].keys()
    arrays = {k: np.stack([r[k] for r in rows]) for k in keys}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(a.out, process_files(a.files, a.out), "agents")
