"""Run: python -m pytest -q tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import data  # noqa: E402
import make_toy  # noqa: E402
from evaluate import aggregate, const_vel, guide_fn, metrics, speed_scale  # noqa: E402
from model import Diffusion, Regressor, regression_loss  # noqa: E402
from train import encode, fill_gaps, fit_basis  # noqa: E402


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    p = tmp_path_factory.mktemp("toy")
    rng = np.random.default_rng(0)
    make_toy.write(p / "t.tfrecord", [make_toy.toy(heading=float(rng.uniform(-3, 3)), speed=float(rng.uniform(1, 15))) for _ in range(30)])
    data.process_files([p / "t.tfrecord"], p / "t.npz")
    return dict(np.load(p / "t.npz", allow_pickle=True))


def test_reader_puts_agent_at_origin_heading_x(toy):
    assert np.allclose(toy["hist"][:, -1, :2], 0, atol=1e-4)          # current position is the origin
    assert np.allclose(toy["hist"][:, -1, 2], 1, atol=1e-4)           # cos(heading) = 1 in its own frame
    fut = toy["fut"]
    assert np.allclose(fut[:, :, 1], 0, atol=1e-3)                    # toy cars drive straight along +x
    v = toy["speed"][:, None] * 0.1 * np.arange(1, 81)[None]
    assert np.allclose(fut[:, :, 0], v, rtol=1e-3, atol=1e-3)


def test_metrics_perfect_and_constant_velocity(toy):
    d = {k: toy[k] for k in toy}
    idx = np.arange(len(d["fut"]))
    perfect = np.repeat(d["fut"][:, None], 6, 1)
    m = metrics(perfect, d, idx)
    assert np.nanmax(m["minFDE_8"]) < 1e-6 and np.nanmax(m["miss_8"]) == 0
    cv = metrics(const_vel(d, idx), d, idx)                            # toy cars move at constant velocity
    assert np.nanmax(cv["minFDE_8"]) < 1e-3
    assert np.nanmax(cv["offroad"]) == 0                               # they stay on the lane


def test_miss_rate_thresholds_and_speed_scale():
    assert speed_scale(np.array([0.0, 1.4, 11.0, 30.0])).tolist() == [0.5, 0.5, 1.0, 1.0]
    d = {"fut": np.zeros((2, 80, 2), np.float32), "fut_valid": np.ones((2, 80), bool), "fut_head": np.zeros((2, 80), np.float32),
         "speed": np.array([20.0, 20.0], np.float32), "lane": np.zeros((2, 10, 2), np.float16), "type": np.array([1, 1])}
    pred = np.zeros((2, 6, 80, 2), np.float32)
    pred[0, :, :, 0] = 5.9                                              # 5.9 m ahead: inside the 6 m longitudinal limit
    pred[1, :, :, 1] = 3.1                                              # 3.1 m to the side: outside the 3 m lateral limit
    m = metrics(pred, d, np.arange(2))
    assert m["miss_8"].tolist() == [0.0, 1.0]


def test_aggregation_picks_dense_cluster():
    smp = torch.zeros(1, 64, 80, 2)
    smp[0, :40, -1, 0] = 10.0                                           # 40 samples end at x = 10
    smp[0, 40:, -1, 0] = torch.linspace(30, 90, 24)                     # 24 scattered samples
    tr, sc = aggregate(smp, 4.0)
    assert abs(tr[0, 0, -1, 0].item() - 10.0) < 1e-5 and abs(sc[0, 0].item() - 40 / 64) < 1e-6
    assert sc[0].sum().item() <= 1.0 + 1e-6


def test_pca_basis_round_trip(toy):
    fut = np.concatenate([toy["fut"]] * 20) + np.random.default_rng(0).normal(0, 0.1, (len(toy["fut"]) * 20, 80, 2)).astype(np.float32)
    b, info = fit_basis(fut, "pca")
    z = encode(b, fut)
    assert z.shape[1] == 10 and info["explained"] > 0.9
    rec = (z @ b["W"] + b["mean"]).reshape(fut.shape)
    assert np.sqrt(((rec - fut) ** 2).sum(-1).mean()) < info["recon_rmse_m"] + 0.05


def test_fill_gaps_interpolates():
    fut = np.stack([np.arange(80), np.zeros(80)], 1)[None].astype(np.float32)
    valid = np.ones((1, 80), bool)
    valid[0, 10:20] = False
    out = fill_gaps(fut.copy() * np.where(valid[..., None], 1, 0), valid)
    assert np.allclose(out, fut)


def test_models_run_and_regression_loss_prefers_best_mode(toy):
    b = {k: torch.as_tensor(toy[k][:4]) for k in ("hist", "nei", "poly", "tl", "type", "fut", "fut_valid")}
    traj, score = Regressor()(b)
    assert traj.shape == (4, 6, 80, 2) and score.shape == (4, 6)
    good = traj.detach().clone()
    good[:, 2] = b["fut"]
    assert regression_loss(good, torch.zeros(4, 6), b["fut"], b["fut_valid"]) < regression_loss(traj.detach(), torch.zeros(4, 6), b["fut"], b["fut_valid"])
    basis = {"mean": np.zeros(160, np.float32), "W": np.eye(10, 160, dtype=np.float32)}
    net = Diffusion(10, basis)
    out = net.sample(b, n=3, steps=4)
    assert out.shape == (4, 3, 80, 2) and torch.isfinite(out).all()


def test_guidance_only_for_vehicles(toy):
    d = {k: toy[k] for k in toy}
    d["type"] = d["type"].copy()
    d["type"][:2] = 2
    cost = guide_fn(d, np.arange(4), torch.device("cpu"), n=2)
    xy = torch.full((8, 80, 2), 50.0)
    xy[..., 1] = 50.0                                                    # far from the lane for everyone
    c = cost(xy)
    assert (c[:4] == 0).all() and (c[4:] > 0).all()


def test_results_file_matches_reported_verdicts():
    r = json.load(open(ROOT / "results.json"))
    H = r["hypotheses"]
    assert [H[k]["pass"] for k in ["H1", "H2", "H3", "H4", "H5", "H6"]] == [True, False, False, False, True, True]
    assert r["n_agents"] == 32110


def test_post_style():
    t = (ROOT / "medium_post.md").read_text()
    body = t.split("![cover]")[1].split("*Code, pre-registration")[0]
    assert 1200 <= len(body.split()) <= 1500
    for banned in ["—", "delve", "crucial", "landscape", "game-changer", "Here's why", "?", "That's not", "It isn't", "% points"]:
        assert banned not in body, banned


def test_v2_aggregate_gives_six_different_paths_when_samples_run_out():
    torch.manual_seed(0)
    smp = torch.zeros(1, 64, 80, 2)
    smp[0, :, :, 0] = torch.linspace(0, 1, 80)[None] * torch.linspace(0.0, 3.0, 64)[:, None]   # end points 0..3 m apart
    tr, sc = aggregate(smp, 4.0)                                         # one 4 m group absorbs all 64 samples
    ends = tr[0, :, -1, 0]
    assert len(torch.unique(ends.round(decimals=4))) == 6 and sc[0, 0] == 1 and sc[0, 1:].sum() == 0


def test_v2_offroad_ignores_points_beyond_the_stored_lane_map():
    from evaluate import coverage
    lane = np.zeros((1, 50, 2), np.float32)
    lane[0, :, 0] = np.linspace(0, 49, 50)                               # a full array (cap binds): the map ends at 49 m
    assert coverage(lane)[0] == 49
    fut = np.zeros((1, 80, 2), np.float32)
    fut[0, :, 0] = np.linspace(1, 80, 80)                                # drives straight along the lane to 80 m
    d = {"fut": fut, "fut_valid": np.ones((1, 80), bool), "fut_head": np.zeros((1, 80), np.float32),
         "speed": np.array([10.0], np.float32), "lane": lane, "type": np.array([1])}
    m = metrics(fut[:, None].repeat(6, 1), d, np.arange(1))
    assert m["offroad"][0] == 0 and 0 < m["offroad_covered"][0] < 1      # v1 called the part beyond 52 m off-road
