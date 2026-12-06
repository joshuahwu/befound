"""
Prepare CalMS21 task 1 (Sun et al. 2021, "The Multi-Agent Behavior Dataset: Mouse
Dyadic Social Interactions") for RodentDiskDataset.

Raw: task1_classic_classification.zip from https://data.caltech.edu/records/s0vdx-0k302
  calms21_task1_{train,test}.json  {group: {sequence: {"keypoints": (T, 2 mice, 2 xy, 7),
                                   "annotations": (T,), ...}}}, pixels, 30 fps,
                                   keypoints nose, left ear, right ear, neck, left hip,
                                   right hip, tail base

Writes to <data-path>/calms21/:
  pose_a1.h5, pose_a2.h5  resident / intruder mouse, keypoints in skeleton.yaml order
                 (scripts/skeletons/calms21.yaml: synthetic root center_back =
                 (neck + left_hip + right_hip) / 3, then neck, nose, ears, hips, tail
                 base), raw image pixels with z = 0; train sequences first, then test;
                 ids = sequence index (identical in both files)
  annotations.npy  (n_frames,) int8 behavior label per frame (0 attack,
                 1 investigation, 2 mount, 3 other)
  meta.csv       one row per sequence: session_id, session_name (json sequence key),
                 split, session_offset, session_length
  skeleton.yaml
  {split}_inds_social_2s.npy  EVERY frame of the official train / test sequences as a
                 window center (val is empty) -- load with edge_pad=True, which
                 repeats a clip's first / last frame for windows reaching past it,
                 so each frame gets an embedding (the benchmark protocol).

    python prepare_calms21.py --raw-zip /path/to/task1_classic_classification.zip \
        --data-path /path/to/data
"""

import argparse
import json
import os
import shutil
import zipfile

import numpy as np
import pandas as pd

from befound.data.prepare import save_center_splits, write_pose_h5

NAME = "calms21"
SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skeletons", "calms21.yaml")

RAW_LABELS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
LABELS = [
    "center_back",
    "neck",
    "nose",
    "left_ear",
    "right_ear",
    "left_hip",
    "right_hip",
    "tail_base",
]
ROOT_FROM = ["neck", "left_hip", "right_hip"]


def to_skeleton_order(kp):
    """(..., 7, 2) raw order -> (..., 8, 3) skeleton.yaml order, z = 0."""
    root = np.mean([kp[..., RAW_LABELS.index(n), :] for n in ROOT_FROM], axis=0)
    xy = np.stack(
        [root if n == "center_back" else kp[..., RAW_LABELS.index(n), :] for n in LABELS], -2
    )
    return np.concatenate([xy, np.zeros_like(xy[..., :1])], -1)


def read_split(zf, split):
    """[(sequence key, keypoints (T, 2, 7, 2), annotations (T,))] in json order."""
    member = f"task1_classic_classification/calms21_task1_{split}.json"
    print(f"[{NAME}] reading {member}")
    with zf.open(member) as f:
        data = json.load(f)
    out = []
    for group in data.values():
        for sequence, d in group.items():
            kp = np.asarray(d["keypoints"], dtype=np.float32).transpose(0, 1, 3, 2)
            out.append((sequence, kp, np.asarray(d["annotations"], dtype=np.int8)))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw-zip", required=True, help="task1_classic_classification.zip")
    ap.add_argument("--data-path", required=True, help="output root; writes <data-path>/calms21/")
    args = ap.parse_args()

    out_dir = os.path.join(args.data_path, NAME)
    os.makedirs(out_dir, exist_ok=True)

    poses, ids, annotations, meta = [], [], [], []
    splits = {"train": [], "val": [], "test": []}
    row = 0
    with zipfile.ZipFile(args.raw_zip) as zf:
        for split in ["train", "test"]:
            for sequence, kp, ann in read_split(zf, split):
                session_id = len(meta)
                poses.append(to_skeleton_order(kp))
                ids.append(np.full(len(kp), session_id))
                annotations.append(ann)
                splits[split].append(np.arange(row, row + len(kp)))
                meta.append(
                    dict(
                        session_id=session_id,
                        session_name=sequence,
                        split=split,
                        session_offset=row,
                        session_length=len(kp),
                    )
                )
                row += len(kp)

    pose = np.concatenate(poses)  # (n_frames, 2 mice, 8, 3)
    ids = np.concatenate(ids)
    for agent in range(pose.shape[1]):
        write_pose_h5(os.path.join(out_dir, f"pose_a{agent + 1}.h5"), pose[:, agent], ids)
    np.save(os.path.join(out_dir, "annotations.npy"), np.concatenate(annotations))
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    shutil.copy(SKELETON, os.path.join(out_dir, "skeleton.yaml"))
    print(f"[{NAME}] {len(meta)} sequences, {len(ids)} frames")
    save_center_splits(
        out_dir,
        {k: np.concatenate(v) if v else np.zeros(0) for k, v in splits.items()},
        suffix="_social",
        window_size=None,  # every frame is a center -> edge_pad=True
    )


if __name__ == "__main__":
    main()
