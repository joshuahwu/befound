"""
Helpers shared by the scripts/prepare_*.py scripts that convert a raw dataset
(pose and, optionally, spikes) into the on-disk layout RodentDiskDataset
reads:

    <data_path>/<name>/pose.h5            "pose" (n_frames, n_keypoints, 3) float32,
                                          "ids" (n_frames,) int16 session id
    <data_path>/<name>/spikes.h5          per session: spike counts per pose frame
    <data_path>/<name>/skeleton.yaml
    <data_path>/<name>/meta.csv           one row per session
    <data_path>/<name>/{split}_inds_2s.npy  window *center* frame of every window
    <data_path>/<name>/split_info.json    window size the split files were built
                                          for (checked by RodentDiskDataset)

Kept separate from befound.data.datasets, whose legacy in-memory
preprocess_* loaders these do not use.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np

SPLITS = ["train", "val", "test"]
SPLIT_INFO = "split_info.json"


def resample_pose(
    pose: np.ndarray, frame_times: np.ndarray, sample_times: np.ndarray
) -> np.ndarray:
    """
    Linearly interpolate a pose sequence to new sample times.

    Parameters
    ----------
    pose : np.ndarray
        (T, K, D) pose recorded at frame_times.
    frame_times : np.ndarray
        (T,) increasing frame times (s).
    sample_times : np.ndarray
        (S,) times to sample at, within [frame_times[0], frame_times[-1]].

    Returns
    -------
    np.ndarray
        (S, K, D) float64. A sample is NaN whenever either of its two
        bracketing frames has a NaN (np.interp propagates them), so a stored
        window is finite exactly when every recorded frame it was
        interpolated from is.
    """
    out = np.empty((len(sample_times),) + pose.shape[1:], dtype=np.float64)
    for k in range(pose.shape[1]):
        for d in range(pose.shape[2]):
            out[:, k, d] = np.interp(sample_times, frame_times, pose[:, k, d])
    return out


def bin_spike_times(spike_times: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """
    Spike counts of one unit.

    Parameters
    ----------
    spike_times : np.ndarray
        (n_spikes,) spike times (s), any order.
    bin_edges : np.ndarray
        (n_bins + 1,) increasing bin edges (s).

    Returns
    -------
    np.ndarray
        (n_bins,) int64, the number of spikes in [bin_edges[i], bin_edges[i + 1]).
    """
    return np.diff(np.searchsorted(np.sort(spike_times), bin_edges)).astype(np.int64)


def bin_units(unit_spike_times: Sequence[np.ndarray], bin_edges: np.ndarray) -> np.ndarray:
    """
    Spike counts of several units (bin_spike_times per unit).

    Parameters
    ----------
    unit_spike_times : Sequence[np.ndarray]
        One array of spike times (s) per unit; may be empty.
    bin_edges : np.ndarray
        (n_bins + 1,) increasing bin edges (s).

    Returns
    -------
    np.ndarray
        (n_bins, n_units) int64; (n_bins, 0) when there are no units.
    """
    counts = np.zeros((len(bin_edges) - 1, len(unit_spike_times)), dtype=np.int64)
    for u, spike_times in enumerate(unit_spike_times):
        counts[:, u] = bin_spike_times(spike_times, bin_edges)
    return counts


def to_uint8_counts(counts: np.ndarray, name: str = "") -> np.ndarray:
    """
    Clip spike counts to uint8 (spikes.h5's dtype), reporting any clipping.

    Parameters
    ----------
    counts : np.ndarray
        Integer spike counts.
    name : str
        Label for the report.

    Returns
    -------
    np.ndarray
        counts as uint8, values above 255 set to 255.
    """
    n_clipped = int((counts > 255).sum())
    if n_clipped:
        print(f"[{name}] {n_clipped} spike counts > 255 clipped to 255")
    return np.minimum(counts, 255).astype(np.uint8)


def fill_holes(pose: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """
    Forward-fill untracked keypoints within each session.

    A keypoint stored at the origin (x = y = 0, how MABe22 marks a missed
    detection) takes its value in the previous frame of the same session; a
    hole at the start of a session takes the first later valid value. A
    keypoint that is never tracked in a session stays at the origin.

    Parameters
    ----------
    pose : np.ndarray
        (n_frames, n_keypoints, 3).
    ids : np.ndarray
        (n_frames,) session id per frame; each session is one contiguous run.

    Returns
    -------
    np.ndarray
        Filled copy of pose, same shape and dtype.
    """
    out = pose.copy()
    valid = (pose[..., 0] != 0) | (pose[..., 1] != 0)  # (n_frames, n_keypoints)
    bounds = np.flatnonzero(np.diff(ids)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(ids)]):
        v = valid[a:b]
        frame = np.where(v, np.arange(b - a)[:, None], -1)
        last = np.maximum.accumulate(frame, axis=0)  # last valid frame <= t, -1 if none yet
        first = np.argmax(v, axis=0)
        src = np.where(last < 0, first[None, :], last)
        filled = np.take_along_axis(pose[a:b], src[..., None], axis=0)
        out[a:b] = np.where(v.any(axis=0)[None, :, None], filled, pose[a:b])
    return out


def write_pose_h5(path, pose: np.ndarray, ids: np.ndarray):
    """
    Write pose.h5 as RodentDiskDataset reads it (neuroposelib.io.write.pose_h5
    layout), via a temporary file so an existing one is only replaced whole.

    Parameters
    ----------
    path : str or Path
        Output file.
    pose : np.ndarray
        (n_frames, n_keypoints, 3), written as float32 "pose".
    ids : np.ndarray
        (n_frames,) session id per frame, written as int16 "ids"; each
        session's frames must be contiguous.
    """
    assert pose.ndim == 3 and pose.shape[-1] == 3, pose.shape
    assert len(pose) == len(ids)
    assert np.abs(ids).max() < 2**15, "ids must fit in int16"
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("pose", data=pose.astype(np.float32))
        f.create_dataset("ids", data=ids.astype(np.int16))
    tmp_path.replace(path)


class SpikesWriter:
    """
    Writes spikes.h5, the per-session spike counts RodentDiskDataset loads
    with load_neural=True. Rows of each session's "counts" are the pose file's
    frames row_start, row_start + 1, ... (same file order), so a pose frame
    and its spike counts share one index.

    The file is written to "<path>.tmp" and renamed to path when the with
    block exits normally, so an existing spikes.h5 is replaced only by a
    complete one (the temporary file is removed on failure).

    Example:
        with SpikesWriter(path, bin_rows=1, bin_ms=20) as w:
            w.add_session(session_id, counts, row_start, unit_ids=..., unit_area=...)
    """

    def __init__(self, path, bin_rows: int, bin_ms: float, chunk_rows: int = 512):
        """
        Parameters
        ----------
        path : str or Path
            Output spikes.h5 (replaced on success).
        bin_rows : int
            Pose frames summed per neural sample (RodentDiskDataset sums rows
            center, ..., center + bin_rows - 1).
        bin_ms : float
            Duration of one neural sample (ms), for reference only.
        chunk_rows : int
            HDF5 chunk length of each "counts" dataset (rows).
        """
        self.path = Path(path)
        self.tmp_path = self.path.with_name(self.path.name + ".tmp")
        self.f = h5py.File(self.tmp_path, "w")
        self.f.attrs["bin_rows"] = int(bin_rows)
        self.f.attrs["bin_ms"] = float(bin_ms)
        self.chunk_rows = chunk_rows

    def add_session(
        self,
        session_id: int,
        counts: np.ndarray,
        row_start: int,
        **unit_info: Sequence,
    ):
        """
        Add one session.

        Parameters
        ----------
        session_id : int
            The session's id in the pose file's "ids".
        counts : np.ndarray
            (n_frames_in_session, n_units) uint8. A session with no units
            gets no group (RodentDiskDataset returns n_units = 0 for it).
        row_start : int
            Row of the session's first frame in the pose file.
        **unit_info : Sequence
            Per-unit metadata (e.g. unit_ids, unit_area), each of length n_units.
        """
        assert counts.dtype == np.uint8 and counts.ndim == 2
        if counts.shape[1] == 0:
            print(f"session {session_id}: no units, not written")
            return
        group = self.f.create_group(str(int(session_id)))
        group.attrs["row_start"] = int(row_start)
        group.create_dataset(
            "counts",
            data=counts,
            chunks=(min(self.chunk_rows, len(counts)), counts.shape[1]),
            compression="gzip",
            compression_opts=4,
        )
        for key, values in unit_info.items():
            values = np.asarray(values)
            assert len(values) == counts.shape[1], (key, len(values), counts.shape)
            if values.dtype.kind in "UO":
                values = values.astype("S")
            group.create_dataset(key, data=values)

    def close(self, success: bool = True):
        """Close the file; move it to its final path if success, else delete it."""
        self.f.close()
        if success:
            self.tmp_path.replace(self.path)
        else:
            self.tmp_path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        self.close(success=exc_type is None)


def block_split(
    finite: np.ndarray,
    session_starts: np.ndarray,
    session_lengths: np.ndarray,
    window_size: int,
    block_size: int,
    gap: int,
    cycle: Sequence[str] = ("train", "train", "train", "val", "test"),
) -> Dict[str, np.ndarray]:
    """
    Deterministic temporal train/val/test split of window centers.

    Each session is cut into block_size-frame blocks (counted from its first
    frame) and block b goes to cycle[b % len(cycle)] -- by default 60/20/20
    train/val/test, assigned train, train, train, val, test in turn so every
    split samples the whole session. As in
    befound.data.datasets.train_val_test_split, a window belongs to the block
    of its first frame and is kept only if it ends at least `gap` frames
    before that block ends, so windows of different blocks never share a
    frame and are at least `gap` frames apart. Windows touching a non-finite
    frame are dropped.

    Parameters
    ----------
    finite : np.ndarray
        (n_frames,) bool, True where every keypoint of the frame is finite.
    session_starts, session_lengths : np.ndarray
        First row and number of rows of each session in the pose file.
    window_size : int
        Odd window length (frames) the split is built for; RodentDiskDataset
        may load windows up to this size.
    block_size : int
        Frames per block.
    gap : int
        Minimum number of frames between a window's last frame and the end
        of its block.
    cycle : Sequence[str]
        Split of block b is cycle[b % len(cycle)].

    Returns
    -------
    Dict[str, np.ndarray]
        {split: sorted global center frames (int64)}.
    """
    half = window_size // 2
    out = {split: [] for split in SPLITS}
    for start, length in zip(session_starts, session_lengths):
        local = np.arange(half, length - half)  # window [c - half, c + half] inside the session
        bad = np.concatenate([[0], np.cumsum(~finite[start : start + length])])
        local = local[(bad[local + half + 1] - bad[local - half]) == 0]
        block = (local - half) // block_size
        block_end = np.minimum((block + 1) * block_size, length)
        keep = block_end - (local + half) - 1 >= gap
        local, block = local[keep], block[keep]
        for i, split in enumerate(cycle):
            out[split].append(start + local[block % len(cycle) == i])
    return {
        split: np.sort(np.concatenate(v)).astype(np.int64) if v else np.zeros(0, np.int64)
        for split, v in out.items()
    }


def save_center_splits(
    save_dir,
    splits: Dict[str, np.ndarray],
    suffix: str = "",
    window_size: Optional[int] = None,
    **split_info,
):
    """
    Write {split}_inds{suffix}_2s.npy center-only split files (the format
    generate_train_val_test_splits.py writes and RodentDiskDataset reads) and
    split_info.json describing them.

    Parameters
    ----------
    save_dir : str or Path
        Dataset directory.
    splits : Dict[str, np.ndarray]
        {split: center frames}; missing splits are written empty.
    suffix : str
        File name suffix (e.g. "_social").
    window_size : int, optional
        Largest window (frames) every center supports. None means every frame
        is a center and windows must be edge padded (RodentDiskDataset
        edge_pad=True).
    **split_info
        Other parameters to record (model_window, min_interp_fps, gap, ...).
    """
    save_dir = Path(save_dir)
    for split in SPLITS:
        inds = np.asarray(splits.get(split, np.zeros(0)), dtype=np.int64)
        np.save(save_dir / f"{split}_inds{suffix}_2s.npy", inds)
        print(f"  {split}{suffix}: {len(inds)} windows")
    info = dict(window_size=window_size, edge_pad_required=window_size is None, **split_info)
    with open(save_dir / SPLIT_INFO, "w") as f:
        json.dump(info, f, indent=2)


def finite_frames(pose_dataset, chunk_size: int = 1_000_000) -> np.ndarray:
    """
    Per-frame finiteness of an h5py pose Dataset, read in sequential chunks
    so memory stays bounded (as befound.data.datasets._has_any_nan).

    Parameters
    ----------
    pose_dataset : h5py.Dataset
        (n_frames, n_keypoints, 3).
    chunk_size : int
        Frames per read.

    Returns
    -------
    np.ndarray
        (n_frames,) bool, True where every coordinate of the frame is finite.
    """
    n_frames = pose_dataset.shape[0]
    finite = np.empty(n_frames, dtype=bool)
    for start in range(0, n_frames, chunk_size):
        end = min(start + chunk_size, n_frames)
        finite[start:end] = np.isfinite(pose_dataset[start:end]).all(axis=(1, 2))
    return finite


def write_block_splits(
    dataset_dir,
    name: str,
    model_window: int = 51,
    min_interp_fps: Optional[int] = 25,
    block_seconds: float = 60,
    gap_seconds: float = 0.5,
):
    """
    block_split a prepared dataset (pose.h5 + meta.csv with session_offset /
    session_length) and save its center-only split files + split_info.json.

    Parameters
    ----------
    dataset_dir : str or Path
        <data_path>/<name>/.
    name : str
        Dataset name (befound.data.constants.DATA_FPS key).
    model_window, min_interp_fps : int, int or None
        Window the splits must support, as befound.data.constants.get_window_size
        (the RodentDiskDataset arguments of the same names); the defaults
        match DEFAULT_AUGMENTATIONS["fps"]["min_fps"] = 25, the largest window
        any of those loaders use.
    block_seconds, gap_seconds : float
        Block length and minimum gap (s), converted with DATA_FPS[name] -- as
        scripts/generate_train_val_test_splits.py (BLOCK_SECONDS, GAP_SECONDS).
    """
    import pandas as pd

    from befound.data.constants import DATA_FPS, get_window_size

    dataset_dir = Path(dataset_dir)
    with h5py.File(dataset_dir / "pose.h5", "r") as f:
        finite = finite_frames(f["pose"])
    meta = pd.read_csv(dataset_dir / "meta.csv")
    window_size = get_window_size(name, model_window, min_interp_fps)
    block_size = round(block_seconds * DATA_FPS[name])
    gap = round(gap_seconds * DATA_FPS[name])
    splits = block_split(
        finite,
        meta.session_offset.values,
        meta.session_length.values,
        window_size=window_size,
        block_size=block_size,
        gap=gap,
    )
    print(f"[{name}] splits ({window_size}-frame windows, {block_size}-frame blocks, gap {gap}):")
    save_center_splits(
        dataset_dir,
        splits,
        window_size=window_size,
        model_window=model_window,
        min_interp_fps=min_interp_fps,
        block_size=block_size,
        gap=gap,
    )


def session_table(ids: np.ndarray) -> List[tuple]:
    """
    Contiguous sessions of a pose file.

    Parameters
    ----------
    ids : np.ndarray
        (n_frames,) session id per frame.

    Returns
    -------
    List[tuple]
        (session id, first row, number of rows) of each contiguous run of ids.
    """
    change = np.flatnonzero(np.diff(ids) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(ids)]])
    return [(int(ids[s]), int(s), int(e - s)) for s, e in zip(starts, ends)]
