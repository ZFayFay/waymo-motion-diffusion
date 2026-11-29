"""Write a toy scenario shard for tests: one car driving straight at 10 m/s along a lane, one neighbor."""
import struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "protos"))
from waymo_open_dataset.protos import scenario_pb2


def toy(heading=0.5, speed=10.0):
    sc = scenario_pb2.Scenario()
    sc.scenario_id = "toy"
    sc.current_time_index = 10
    sc.timestamps_seconds.extend([0.1 * t for t in range(91)])
    c, s = np.cos(heading), np.sin(heading)
    for tid, off in ((1, 0.0), (2, 8.0)):
        tr = sc.tracks.add(); tr.id = tid; tr.object_type = 1
        for t in range(91):
            st = tr.states.add()
            d = speed * 0.1 * (t - 10)
            st.center_x = 100 + d * c - off * s; st.center_y = 50 + d * s + off * c
            st.heading = heading; st.velocity_x = speed * c; st.velocity_y = speed * s
            st.length = 4.5; st.width = 2.0; st.valid = True
    lane = sc.map_features.add(); lane.id = 7; lane.lane.type = 2
    for d in np.arange(-50, 150, 0.5):
        p = lane.lane.polyline.add(); p.x = 100 + d * c; p.y = 50 + d * s
    rq = sc.tracks_to_predict.add(); rq.track_index = 0
    return sc


def write(path, scs):
    with open(path, "wb") as f:
        for sc in scs:
            b = sc.SerializeToString()
            f.write(struct.pack("<Q", len(b)) + b"\0" * 4 + b + b"\0" * 4)
