"""
Regression tests for the evaluation-dataset loading added around
RodentDiskDataset (scripts/README_datasets.md), on small synthetic datasets
written to a temporary directory. Runs with pytest or on its own:

    python -m pytest tests/
    python tests/test_datasets.py
"""

import json
import os
import shutil
import sys
import tempfile

import h5py
import numpy as np
import torch

from befound.data.constants import DATA_FPS, get_window_size
from befound.data.data import RodentDiskDataset
from befound.data.prepare import (
    SpikesWriter,
    bin_units,
    block_split,
    fill_holes,
    save_center_splits,
    write_block_splits,
    write_pose_h5,
)
from befound.data.train_utils import prepare_batch
from befound.get.get import collate_h5_dataset

SKELETONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "skeletons")
WINDOW = 51


def _write_dataset(data_path, name, n_sessions, session_length, n_keypts, agents=None, seed=0):
    """Synthetic <data_path>/<name>/ with a smooth random walk pose (mm or px),
    the dataset's skeleton.yaml and meta.csv. agents -> pose_a{i}.h5 files."""
    rng = np.random.default_rng(seed)
    out_dir = os.path.join(data_path, name)
    os.makedirs(out_dir, exist_ok=True)
    n_agents = agents or 1
    pose = np.cumsum(rng.normal(size=(n_sessions * session_length, n_agents, n_keypts, 3)), 0)
    pose[..., 1, :2] = pose[..., 0, :2] + [20.0, 0.0]  # forward keypoint ahead of the root
    pose[..., 2:, :] += 10.0 * rng.normal(size=(1, 1, n_keypts - 2, 3))
    if name in ("calms21", "mabe22", "masmanidis"):
        pose[..., 2] = 0.0
    ids = np.repeat(np.arange(n_sessions), session_length)
    if agents:
        for a in range(n_agents):
            write_pose_h5(os.path.join(out_dir, f"pose_a{a + 1}.h5"), pose[:, a], ids)
    else:
        write_pose_h5(os.path.join(out_dir, "pose.h5"), pose[:, 0], ids)
    shutil.copy(os.path.join(SKELETONS, f"{name}.yaml"), os.path.join(out_dir, "skeleton.yaml"))
    with open(os.path.join(out_dir, "meta.csv"), "w") as f:
        f.write("session_id,session_name,session_offset,session_length\n")
        for s in range(n_sessions):
            f.write(f"{s},s{s},{s * session_length},{session_length}\n")
    return out_dir, pose, ids


def _dataset(data_path, name, split="train", **kwargs):
    kwargs = {
        "stride": 1,
        "use_pe_indices": True,
        "use_default_seg_len": True,
        "model_window": WINDOW,
        "min_interp_fps": None,
        "balanced_sampling": False,
        "scale_body": True,
        **kwargs,
    }
    return RodentDiskDataset(
        data_path=data_path, dataset_names=[name], train_val_test=split, **kwargs
    )


def test_block_split_isolation():
    window_size, block_size, gap = 103, 3000, 25
    finite = np.ones(2 * 18000, dtype=bool)  # 2 sessions x 6 blocks
    finite[4000:4010] = False
    splits = block_split(
        finite, np.array([0, 18000]), np.array([18000, 18000]), window_size, block_size, gap
    )
    half = window_size // 2
    frames = {
        k: np.unique((v[:, None] + np.arange(-half, half + 1)).ravel()) for k, v in splits.items()
    }
    assert all(len(v) for v in splits.values())
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert np.intersect1d(frames[a], frames[b]).size == 0
    # windows of different splits are at least gap frames apart
    centers = np.concatenate(
        [np.stack([v, np.full(len(v), i)], 1) for i, v in enumerate(splits.values())]
    )
    centers = centers[np.argsort(centers[:, 0])]
    change = np.flatnonzero(np.diff(centers[:, 1]) != 0)
    assert (centers[change + 1, 0] - centers[change, 0] - window_size).min() >= gap
    # no window touches the non-finite frames
    for v in frames.values():
        assert not np.isin(np.arange(4000, 4010), v).any()


def test_window_and_edge_pad_checks(tmp_path):
    data_path = str(tmp_path) + "/"
    out_dir, _, _ = _write_dataset(data_path, "kisn", n_sessions=2, session_length=6000, n_keypts=7)
    write_block_splits(out_dir, "kisn", model_window=WINDOW, min_interp_fps=25)
    assert _dataset(data_path, "kisn", min_interp_fps=25).window_size["kisn"] == 103
    assert len(_dataset(data_path, "kisn", min_interp_fps=None)) > 0
    try:
        _dataset(data_path, "kisn", min_interp_fps=20)
        raise AssertionError("129-frame windows must be rejected")
    except ValueError as e:
        assert "split files" in str(e)
    # every-frame splits require edge_pad
    out_dir, _, _ = _write_dataset(
        data_path, "mabe22", n_sessions=2, session_length=1800, n_keypts=10, agents=3
    )
    save_center_splits(out_dir, {"train": np.arange(3600)}, suffix="_social", window_size=None)
    try:
        _dataset(data_path, "mabe22")
        raise AssertionError("every-frame splits must require edge_pad=True")
    except ValueError as e:
        assert "edge_pad" in str(e)
    ds = _dataset(data_path, "mabe22", edge_pad=True)
    assert len(ds) == 3 * 3600


def test_2d_encode_only_with_untracked_mouse(tmp_path):
    data_path = str(tmp_path) + "/"
    out_dir, pose, ids = _write_dataset(
        data_path, "mabe22", n_sessions=1, session_length=600, n_keypts=10, agents=3
    )
    with h5py.File(os.path.join(out_dir, "pose_a1.h5"), "r+") as f:
        f["pose"][300:330] = 0.0  # untracked mouse: every keypoint at (0, 0)
    save_center_splits(out_dir, {"train": np.arange(600)}, suffix="_social", window_size=None)
    ds = _dataset(data_path, "mabe22", edge_pad=True)
    rows = [
        i
        for i, (key, local) in enumerate(ds._entries)
        if key == "mabe22_a1" and ds.indices[key][local] in (0, 310, 599)
    ]
    batch = collate_h5_dataset([ds[i] for i in rows])
    try:
        prepare_batch(
            batch,
            ds,
            augment_dict={},
            model_window=WINDOW,
            device="cpu",
            scrub_features=["2d_project"],
        )
        raise AssertionError("2D datasets must require encode_only=True")
    except ValueError as e:
        assert "encode_only" in str(e)
    data = prepare_batch(
        batch,
        ds,
        augment_dict={},
        model_window=WINDOW,
        device="cpu",
        scrub_features=["2d_project"],
        encode_only=True,
    )
    for key in ("x3d", "root", "x6d", "target_pose"):
        assert torch.isfinite(data[key]).all(), key
    assert (data["x6d"] == 0).all() and (data["target_pose"] == 0).all()
    assert (data["2d_project"] == 1).all()
    assert (data["x3d"][..., 2] == 0).all()


def test_eval_fps_coverage(tmp_path):
    data_path = str(tmp_path) + "/"
    out_dir, _, _ = _write_dataset(
        data_path, "masmanidis", n_sessions=1, session_length=6000, n_keypts=7
    )
    write_block_splits(out_dir, "masmanidis", model_window=WINDOW, min_interp_fps=25)
    ds = _dataset(data_path, "masmanidis", min_interp_fps=30)
    batch = collate_h5_dataset([ds[0], ds[1]])
    data = prepare_batch(
        batch,
        ds,
        augment_dict={},
        model_window=WINDOW,
        device="cpu",
        eval_fps={"masmanidis": 30},
        encode_only=True,
    )
    assert data["x3d"].shape[1] == WINDOW and torch.isfinite(data["x3d"]).all()
    ds_native = _dataset(data_path, "masmanidis", min_interp_fps=None)  # 51-frame window
    batch = collate_h5_dataset([ds_native[0]])
    for bad in (30, 0, float("inf")):
        try:
            prepare_batch(
                batch,
                ds_native,
                augment_dict={},
                model_window=WINDOW,
                device="cpu",
                eval_fps={"masmanidis": bad},
                encode_only=True,
            )
            raise AssertionError(f"eval_fps {bad} must be rejected for a {WINDOW}-frame window")
        except ValueError as e:
            assert "eval_fps" in str(e)


def test_spikes_and_empty_units(tmp_path):
    data_path = str(tmp_path) + "/"
    out_dir, _, ids = _write_dataset(
        data_path, "kisn", n_sessions=2, session_length=3000, n_keypts=7
    )
    write_block_splits(out_dir, "kisn", model_window=WINDOW, min_interp_fps=None)
    edges = np.arange(3001) * 0.02
    assert bin_units([], edges).shape == (3000, 0)
    counts = bin_units([np.array([0.005, 0.015, 0.035]), np.array([59.99])], edges)
    assert (
        counts[0].tolist() == [2, 0]
        and counts[1].tolist() == [1, 0]
        and counts[2999].tolist() == [0, 1]
    )
    with SpikesWriter(os.path.join(out_dir, "spikes.h5"), bin_rows=1, bin_ms=20) as w:
        w.add_session(
            0, counts.astype(np.uint8), row_start=0, unit_ids=[7, 9], unit_area=["M1", "S1"]
        )
        w.add_session(1, np.zeros((3000, 0), np.uint8), row_start=3000)  # no units: no group
    ds = _dataset(data_path, "kisn", load_neural=True)
    assert ds.max_n_units == 2 and ds.get_unit_info("kisn", 1) == {}
    assert ds.get_unit_info("kisn", 0)["unit_area"].tolist() == ["M1", "S1"]
    rows = np.asarray(ds.indices["kisn"])
    sample_s0 = ds[int(np.flatnonzero(rows < 3000)[0])]
    sample_s1 = ds[int(np.flatnonzero(rows >= 3000)[0])]
    assert sample_s0["n_units"] == 2 and sample_s0["spikes"].shape == (2,)
    assert sample_s1["n_units"] == 0 and (sample_s1["spikes"] == 0).all()
    center = int(rows[np.flatnonzero(rows < 3000)[0]])
    assert sample_s0["spikes"].tolist() == counts[center].tolist()


def test_failed_write_keeps_existing_output(tmp_path):
    path = os.path.join(str(tmp_path), "spikes.h5")
    with SpikesWriter(path, bin_rows=1, bin_ms=20) as w:
        w.add_session(0, np.ones((10, 1), np.uint8), row_start=0, unit_ids=[1])
    try:
        with SpikesWriter(path, bin_rows=1, bin_ms=20) as w:
            raise RuntimeError("input broke half way")
    except RuntimeError:
        pass
    assert not os.path.exists(path + ".tmp")
    with h5py.File(path, "r") as f:
        assert list(f.keys()) == ["0"]  # the complete first file is untouched
    # prepare scripts refuse an empty raw directory before touching any output
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    import prepare_kisn
    import prepare_masmanidis

    out_dir = os.path.join(str(tmp_path), "out")
    os.makedirs(out_dir)
    for mod in (prepare_kisn, prepare_masmanidis):
        try:
            mod.prepare(os.path.join(str(tmp_path), "missing"), out_dir)
            raise AssertionError("missing raw data must raise")
        except FileNotFoundError:
            pass
    assert os.listdir(out_dir) == []


def test_fill_holes(tmp_path):
    ids = np.repeat([0, 1], 5)
    pose = np.ones((10, 2, 3), np.float32) * np.arange(1, 11)[:, None, None]
    pose[..., 2] = 0.0
    pose[0, 0, :2] = 0.0  # leading hole -> first later value (frame 1)
    pose[2:4, 0, :2] = 0.0  # middle hole -> frame 1's value
    pose[5:, 1, :2] = 0.0  # keypoint 1 never tracked in session 1 -> stays (0, 0)
    pose[5, 0, :2] = 0.0  # hole at a session start must not read session 0
    out = fill_holes(pose, ids)
    assert out[0, 0, 0] == 2 and (out[2:4, 0, 0] == 2).all()
    assert (out[5:, 1, :2] == 0).all()
    assert out[5, 0, 0] == 7
    assert out[1, 0, 0] == 2 and out[4, 0, 0] == 5 and (out[..., 2] == 0).all()
    # loader: fill_holes=True reads pose_a{i}_filled.h5 (and needs it)
    data_path = str(tmp_path) + "/"
    out_dir, pose, ids = _write_dataset(
        data_path, "mabe22", n_sessions=1, session_length=600, n_keypts=10, agents=3
    )
    save_center_splits(out_dir, {"train": np.arange(600)}, suffix="_social", window_size=None)
    try:
        _dataset(data_path, "mabe22", edge_pad=True, fill_holes=True)
        raise AssertionError("fill_holes=True must require pose_a{i}_filled.h5")
    except FileNotFoundError as e:
        assert "fill-holes" in str(e)
    with h5py.File(os.path.join(out_dir, "pose_a2.h5"), "r+") as f:
        f["pose"][100:110, 3, :] = 0.0
    for a in range(1, 4):
        with h5py.File(os.path.join(out_dir, f"pose_a{a}.h5")) as f:
            write_pose_h5(
                os.path.join(out_dir, f"pose_a{a}_filled.h5"), fill_holes(f["pose"][:], ids), ids
            )
    raw = _dataset(data_path, "mabe22", edge_pad=True)
    filled = _dataset(data_path, "mabe22", edge_pad=True, fill_holes=True)
    row = [
        i
        for i, (k, j) in enumerate(filled._entries)
        if k == "mabe22_a2" and filled.indices[k][j] == 105
    ][0]
    assert (raw[row]["pose"][WINDOW // 2, 3, :2] == 0).all()
    assert (filled[row]["pose"][WINDOW // 2, 3, :2] != 0).all()
    assert torch.equal(filled[row]["pose"][WINDOW // 2, 3], raw[row]["pose"][WINDOW // 2 - 6, 3])
    # datasets without holes (calms21) ignore the flag: no _filled file needed
    out_dir, _, _ = _write_dataset(
        data_path, "calms21", n_sessions=1, session_length=600, n_keypts=8, agents=2
    )
    save_center_splits(out_dir, {"train": np.arange(600)}, suffix="_social", window_size=None)
    ds = _dataset(data_path, "calms21", edge_pad=True, fill_holes=True)
    assert all(not p.endswith("_filled.h5") for p in ds.h5_paths.values())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                d = os.path.join(tmp, name)
                os.makedirs(d)
                fn(d) if fn.__code__.co_argcount else fn()
                print(f"{name}: ok")
