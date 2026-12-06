"""
Prepare the Yang & Masmanidis dorsal striatum dataset (Yang et al. 2024, eLife,
"Dopamine lesions alter the striatal encoding of single-limb gait") for
RodentDiskDataset.

Raw (data.zip, one eMouse.mat per mouse at <group>/<line>/<mouse>/tagging/eMouse.mat,
group = CT healthy / HL sham / PD 6-OHDA, line = D1 / D2):
  mouse2D.{nose, lf, rf, lr, rr, tail}  (T, 2) bottom-view SLEAP keypoints, pixels
  mouse2D.params.fr                     camera rate (80 fps)
  stimuli.camTimes[0]                   time of camera frame 0 (s); frame i at + i / fr
  ephys.{spikeTimes, spikeCluster}      spike times (s, same clock) and their cluster
  ephys.{clusterID, clusterName, tagging}  one entry per unit

Writes to <data-path>/masmanidis/:
  pose.h5        root = (nose + tail) / 2 prepended, then nose, lf, rf, lr, rr, tail
                 (scripts/skeletons/masmanidis.yaml), image pixels with z = 0,
                 linearly resampled to a 50 Hz grid of 20-ms spike-count bin centers
                 t_k = camTimes[0] + 0.01 + 0.02 k (DATA_FPS["masmanidis"] = 50);
                 ids = session id (one session per mouse, sorted paths; unreadable
                 files are skipped -- CT/D2/M3068's eMouse.mat in data.zip is corrupt,
                 leaving 32 of 33 mice)
  spikes.h5      per session: "counts" (n_frames, n_units) uint8 = spikes in
                 [t_k - 10 ms, t_k + 10 ms) of every cluster; unit_ids (clusterID),
                 unit_name, unit_tagging, unit_area ("DS", dorsal striatum)
  meta.csv, skeleton.yaml
  {split}_inds_2s.npy, split_info.json  befound.data.prepare.write_block_splits:
                 60-s blocks of each session assigned train, train, train, val, test
                 in turn; a window is kept if it is all finite and ends >= 0.5 s before
                 its block does. Windows sized for --model-window frames at
                 --min-interp-fps (default 51 at 25 fps = 103 frames). Load with
                 min_interp_fps=30 and prepare_batch(eval_fps={"masmanidis": 30},
                 encode_only=True) for 51 frames at 30 fps (1.7 s, as the 2D
                 benchmarks), or min_interp_fps=None for 51 frames at 50 Hz.

    python prepare_masmanidis.py --raw-path /path/to/unzipped/data --data-path /path/to/data \
        [--splits-only]
"""

import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd
import scipy.io as sio

from befound.data.prepare import (
    SpikesWriter,
    bin_units,
    resample_pose,
    to_uint8_counts,
    write_block_splits,
    write_pose_h5,
)

NAME = "masmanidis"
SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skeletons", "masmanidis.yaml")

KEYPOINTS = ["nose", "lf", "rf", "lr", "rr", "tail"]
BIN_S = 0.02  # spike-count bin = pose frame spacing (50 Hz)


def prepare(raw_path, out_dir):
    """Write pose.h5, spikes.h5, meta.csv and skeleton.yaml to out_dir."""
    files = sorted(glob.glob(os.path.join(raw_path, "*/*/*/tagging/eMouse.mat")))
    if not files:
        raise FileNotFoundError(f"no */*/*/tagging/eMouse.mat under {raw_path}")
    print(f"[{NAME}] {len(files)} sessions")

    poses, ids, meta = [], [], []
    row = 0
    with SpikesWriter(
        os.path.join(out_dir, "spikes.h5"), bin_rows=1, bin_ms=BIN_S * 1000
    ) as spikes:
        for path in files:
            group, line, mouse = path.split("/")[-5:-2]
            try:
                e = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["eMouse"]
            except Exception as ex:  # CT/D2/M3068's eMouse.mat in data.zip is corrupt
                print(f"[{NAME}] skipping unreadable {path}: {type(ex).__name__}: {ex}")
                continue
            session_id = len(meta)
            m = e.mouse2D
            xy = np.stack([np.asarray(getattr(m, k), np.float64) for k in KEYPOINTS], 1)
            xy = np.concatenate([0.5 * (xy[:, :1] + xy[:, 5:6]), xy], 1)
            pose = np.concatenate([xy, np.zeros_like(xy[..., :1])], -1)

            fps = float(m.params.fr)
            t0 = float(e.stimuli.camTimes[0])
            frame_times = t0 + np.arange(len(pose)) / fps
            n_bins = int(np.floor((frame_times[-1] - t0 - BIN_S / 2) / BIN_S)) + 1
            bin_times = t0 + BIN_S / 2 + BIN_S * np.arange(n_bins)
            pose = resample_pose(pose, frame_times, bin_times)

            spike_times = np.asarray(e.ephys.spikeTimes, float)
            spike_cluster = np.asarray(e.ephys.spikeCluster)
            cluster_ids = np.atleast_1d(np.asarray(e.ephys.clusterID))
            edges = np.concatenate([bin_times - BIN_S / 2, [bin_times[-1] + BIN_S / 2]])
            counts = bin_units([spike_times[spike_cluster == u] for u in cluster_ids], edges)
            spikes.add_session(
                session_id,
                to_uint8_counts(counts, f"{group}_{line}_{mouse}"),
                row_start=row,
                unit_ids=cluster_ids.astype(np.int64),
                unit_name=[str(x) for x in np.atleast_1d(e.ephys.clusterName)],
                unit_tagging=np.atleast_1d(np.asarray(e.ephys.tagging)).astype(np.int64),
                unit_area=["DS"] * len(cluster_ids),
            )

            poses.append(pose.astype(np.float32))
            ids.append(np.full(n_bins, session_id))
            meta.append(
                dict(
                    session_id=session_id,
                    session_name=f"{group}_{line}_{mouse}",
                    group=group,
                    line=line,
                    mouse=mouse,
                    session_offset=row,
                    session_length=n_bins,
                    native_fps=fps,
                    t_start=bin_times[0],
                    n_units=len(cluster_ids),
                )
            )
            print(
                f"[{NAME}] {session_id} {group}_{line}_{mouse}: {n_bins} frames, "
                f"{len(cluster_ids)} units"
            )
            row += n_bins

    write_pose_h5(os.path.join(out_dir, "pose.h5"), np.concatenate(poses), np.concatenate(ids))
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    shutil.copy(SKELETON, os.path.join(out_dir, "skeleton.yaml"))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--raw-path",
        help="directory with <group>/<line>/<mouse>/tagging/eMouse.mat "
        "(not needed with --splits-only)",
    )
    ap.add_argument(
        "--data-path", required=True, help="output root; writes <data-path>/masmanidis/"
    )
    ap.add_argument("--model-window", type=int, default=51)
    ap.add_argument("--min-interp-fps", type=int, default=25)
    ap.add_argument("--splits-only", action="store_true", help="only rebuild the split files")
    args = ap.parse_args()

    out_dir = os.path.join(args.data_path, NAME)
    os.makedirs(out_dir, exist_ok=True)
    if not args.splits_only:
        if args.raw_path is None:
            ap.error("--raw-path is required unless --splits-only")
        prepare(args.raw_path, out_dir)
    write_block_splits(out_dir, NAME, args.model_window, args.min_interp_fps)


if __name__ == "__main__":
    main()
