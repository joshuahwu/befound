"""
Prepare the MABe22 mouse triplets (Sun et al. 2023, "MABe22: A Multi-Species
Multi-Task Benchmark for Learned Representations of Behavior") for RodentDiskDataset.

Raw (AIcrowd MABe 2022 Mouse Triplets):
  mouse_triplet_train.npy, mouse_triplet_test.npy  dict {"sequences": {clip: {"keypoints":
      (1800, 3 mice, 12, 2)}}}, 1-min clips, pixels, 30 fps; keypoints nose, left ear,
      right ear, neck, left forepaw, right forepaw, center back, left hindpaw, right
      hindpaw, tail base, tail middle, tail tip; missing keypoints are (0, 0)

Writes to <data-path>/mabe22/:
  pose_a1.h5, pose_a2.h5, pose_a3.h5  one file per mouse, keypoints in skeleton.yaml
                 order (scripts/skeletons/mabe22.yaml: center back, neck, nose, ears,
                 paws, tail base -- tail middle / tail tip dropped), raw pixels with
                 z = 0, missing keypoints left at (0, 0); train clips first, then
                 test (submission) clips in file order; ids = clip index
  meta.csv       one row per clip: session_id, session_name (clip key), split,
                 session_offset, session_length
  skeleton.yaml
  {split}_inds_social_2s.npy  EVERY frame of the train / test clips as a window center
                 (val is empty) -- load with edge_pad=True (see prepare_calms21.py).
  pose_a{i}_filled.h5  with --fill-holes: the same poses with missing keypoints
                 forward-filled within each clip (befound.data.prepare.fill_holes);
                 RodentDiskDataset(..., fill_holes=True) reads these instead.

    python prepare_mabe22.py --raw-path /path/to/mabe --data-path /path/to/data
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd

from befound.data.prepare import fill_holes, save_center_splits, write_pose_h5

NAME = "mabe22"
SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skeletons", "mabe22.yaml")

RAW_LABELS = [
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_forepaw",
    "right_forepaw",
    "center_back",
    "left_hindpaw",
    "right_hindpaw",
    "tail_base",
    "tail_middle",
    "tail_tip",
]
LABELS = [
    "center_back",
    "neck",
    "nose",
    "left_ear",
    "right_ear",
    "left_forepaw",
    "right_forepaw",
    "left_hindpaw",
    "right_hindpaw",
    "tail_base",
]
ORDER = [RAW_LABELS.index(n) for n in LABELS]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--raw-path", required=True, help="directory with mouse_triplet_{train,test}.npy"
    )
    ap.add_argument("--data-path", required=True, help="output root; writes <data-path>/mabe22/")
    ap.add_argument(
        "--fill-holes", action="store_true", help="also write hole-filled pose_a{i}_filled.h5"
    )
    args = ap.parse_args()

    out_dir = os.path.join(args.data_path, NAME)
    os.makedirs(out_dir, exist_ok=True)

    poses, ids, meta = [], [], []
    splits = {"train": [], "val": [], "test": []}
    row = 0
    for split in ["train", "test"]:
        path = os.path.join(args.raw_path, f"mouse_triplet_{split}.npy")
        print(f"[{NAME}] reading {path}")
        sequences = np.load(path, allow_pickle=True).item()["sequences"]
        for clip, d in sequences.items():
            kp = np.asarray(d["keypoints"], dtype=np.float32)[:, :, ORDER]  # (T, 3, 10, 2)
            session_id = len(meta)
            poses.append(np.concatenate([kp, np.zeros_like(kp[..., :1])], -1))
            ids.append(np.full(len(kp), session_id))
            splits[split].append(np.arange(row, row + len(kp)))
            meta.append(
                dict(
                    session_id=session_id,
                    session_name=clip,
                    split=split,
                    session_offset=row,
                    session_length=len(kp),
                )
            )
            row += len(kp)

    pose = np.concatenate(poses)  # (n_frames, 3 mice, 10, 3)
    ids = np.concatenate(ids)
    for agent in range(pose.shape[1]):
        write_pose_h5(os.path.join(out_dir, f"pose_a{agent + 1}.h5"), pose[:, agent], ids)
        if args.fill_holes:
            write_pose_h5(
                os.path.join(out_dir, f"pose_a{agent + 1}_filled.h5"),
                fill_holes(pose[:, agent], ids),
                ids,
            )
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    shutil.copy(SKELETON, os.path.join(out_dir, "skeleton.yaml"))
    print(f"[{NAME}] {len(meta)} clips, {len(ids)} frames")
    save_center_splits(
        out_dir,
        {k: np.concatenate(v) if v else np.zeros(0) for k, v in splits.items()},
        suffix="_social",
        window_size=None,  # every frame is a center -> edge_pad=True
    )


if __name__ == "__main__":
    main()
