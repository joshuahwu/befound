"""
Prepare the Whitlock lab KISN 2020 rat dataset (Mimica et al. 2023, Nat Commun,
"Behavioral decomposition reveals rich encoding structure employed across
neocortex in rats"; figshare 17903834) for RodentDiskDataset.

Raw (figshare "Rat 3D Tracking & E-Phys KISN 2020 Dataset"):
  data_files/<animal>_<date>_<bank>_s<n>_light.pkl (29 sessions with the light on)
    sorted_point_data (T, 7, 3)  OptiTrack markers head1-4, neck, back, tail root (m)
    framerate, tracking_ts       ~120 fps; frame i at tracking_ts[0] + i / framerate (s)
    cell_names, cell_activities  Neuropixels units imec0_cl<cluster>_ch<peak channel> and
                                 their spike times (s, same clock as tracking_ts)
  cluster_group_identity_files/<animal>_<date>_<bank>.json  {"imec0": {"good": [...]}}
  data_description.pdf         brain region of each (animal, bank, channel range)

Writes to <data-path>/kisn/:
  pose.h5        markers reordered to back (root), neck (forward), head1-4, tail root,
                 in mm, linearly resampled to a 50 Hz grid of 20-ms spike-count bin
                 centers t_k = tracking_ts[0] + 0.01 + 0.02 k (DATA_FPS["kisn"] = 50);
                 ids = session id (0..28, sorted file names)
  spikes.h5      per session: "counts" (n_frames, n_units) uint8 = spikes in
                 [t_k - 10 ms, t_k + 10 ms) of each "good" unit (all units when a
                 session has no cluster_group_identity file); unit_ids (cluster
                 number), unit_name, unit_channel, unit_area (data_description.pdf
                 region), unit_area_group (M1 / S1 / PPC / CaPu / AUD / VIS)
  meta.csv, skeleton.yaml (scripts/skeletons/kisn.yaml)
  {split}_inds_2s.npy, split_info.json  befound.data.prepare.write_block_splits:
                 60-s blocks of each session assigned train, train, train, val, test
                 in turn; a window is kept if it is all finite and ends >= 0.5 s before
                 its block does. Windows sized for --model-window frames at
                 --min-interp-fps (default 51 at 25 fps = 103 frames, enough for any
                 RodentDiskDataset min_interp_fps >= 25 or None).

Only plain numpy arrays / builtin containers are unpickled (restricted
Unpickler): the .pkl files are downloaded data.

    python prepare_kisn.py --raw-path "/path/to/Rat 3D Tracking & E-Phys KISN 2020 Dataset" \
        --data-path /path/to/data [--splits-only]
"""

import argparse
import glob
import json
import os
import pickle
import re
import shutil

import numpy as np
import pandas as pd

from befound.data.prepare import (
    SpikesWriter,
    bin_units,
    resample_pose,
    to_uint8_counts,
    write_block_splits,
    write_pose_h5,
)

NAME = "kisn"
SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skeletons", "kisn.yaml")

MARKER_ORDER = [5, 4, 0, 1, 2, 3, 6]  # back (root), neck (forward), head1-4, tail root
BIN_S = 0.02  # spike-count bin = pose frame spacing (50 Hz)

# data_description.pdf: (animal, bank) -> [(region, first channel, end channel)];
# a channel belongs to the region with first <= channel < end.
# fmt: off
REGIONS = {
    ("26148", "bank0"): [("CaPu", 0, 20), ("S1HL", 49, 277), ("S1Tr", 277, 348),
                         ("M1", 348, 362), ("PPC", 362, 385)],
    ("26471", "bank0"): [("A1", 0, 44), ("A2D", 44, 93), ("V2L", 93, 233),
                         ("V1D", 233, 361), ("V1s", 361, 385)],
    ("26471", "bank1"): [("V1s", 0, 126), ("V2M", 126, 188)],
    ("26472", "bank0"): [("M1", 0, 385)],
    ("26472", "bank1"): [("M1", 0, 17), ("S1HL", 17, 147), ("S1Tr", 147, 217),
                         ("M1", 217, 230), ("PPC", 230, 243)],
    ("26473", "bank0"): [("A1", 0, 47), ("A2D", 47, 97), ("V2L", 97, 235), ("V1d", 235, 385)],
    ("26473", "bank1"): [("V1d", 0, 52), ("V1s", 52, 90), ("V2M", 90, 195)],
    ("26504", "bank0"): [("M1", 0, 314), ("S1HL", 314, 385)],
    ("26504", "bank1"): [("S1HL", 0, 182), ("S1Tr", 182, 248), ("M1", 248, 274), ("PPC", 274, 300)],
    ("26507", "bank0"): [("M1", 0, 369), ("S1HL", 369, 385)],
    ("26507", "bank1"): [("S1HL", 0, 273), ("S1Tr", 273, 338)],
    ("26525", "bank0"): [("A1", 0, 110), ("A2D", 110, 166), ("V2L", 166, 334), ("V1d", 334, 385)],
    ("26525", "bank1"): [("V1d", 0, 147), ("V1s", 147, 221), ("V2M", 221, 291)],
}
AREA_GROUP = {
    "M1": "M1", "S1HL": "S1", "S1Tr": "S1", "PPC": "PPC", "CaPu": "CaPu",
    "A1": "AUD", "A2D": "AUD",
    "V1D": "VIS", "V1d": "VIS", "V1s": "VIS", "V2L": "VIS", "V2M": "VIS",
}
# fmt: on

# fmt: off
_ALLOWED_PICKLE_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("collections", "OrderedDict"), ("builtins", "dict"), ("builtins", "list"),
    ("builtins", "tuple"), ("builtins", "set"), ("builtins", "frozenset"),
    ("builtins", "complex"), ("builtins", "slice"), ("_codecs", "encode"),
}
# fmt: on


class _ArrayUnpickler(pickle.Unpickler):
    """Only numpy arrays/dtypes/scalars and builtin containers -- anything else raises."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED_PICKLE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_pkl(path):
    """Unpickle a KISN *_light.pkl with _ArrayUnpickler."""
    with open(path, "rb") as f:
        return _ArrayUnpickler(f, encoding="latin1").load()


def region(animal, bank, channel):
    """data_description.pdf region of a recording channel ("unknown" if unlisted)."""
    for name, lo, hi in REGIONS.get((animal, bank), []):
        if lo <= channel < hi:
            return name
    return "unknown"


def prepare(raw_path, out_dir):
    """Write pose.h5, spikes.h5, meta.csv and skeleton.yaml to out_dir."""
    files = sorted(glob.glob(os.path.join(raw_path, "data_files/*_light.pkl")))
    if not files:
        raise FileNotFoundError(f"no data_files/*_light.pkl under {raw_path}")
    good = {}
    for j in glob.glob(os.path.join(raw_path, "cluster_group_identity_files/*.json")):
        with open(j) as f:
            good[os.path.basename(j)[: -len(".json")]] = set(json.load(f)["imec0"]["good"])
    print(f"[{NAME}] {len(files)} sessions, good-unit lists for {len(good)} recordings")

    poses, ids, meta = [], [], []
    row = 0
    with SpikesWriter(
        os.path.join(out_dir, "spikes.h5"), bin_rows=1, bin_ms=BIN_S * 1000
    ) as spikes:
        for session_id, path in enumerate(files):
            stem = os.path.basename(path)[: -len(".pkl")]
            animal, date, bank = stem.split("_")[:3]
            d = load_pkl(path)

            pose = (
                np.asarray(d["sorted_point_data"], np.float64)[:, MARKER_ORDER] * 1000.0
            )  # m -> mm
            fps = float(d["framerate"])
            t0 = float(d["tracking_ts"][0])
            frame_times = t0 + np.arange(len(pose)) / fps
            n_bins = int(np.floor((frame_times[-1] - t0 - BIN_S / 2) / BIN_S)) + 1
            bin_times = t0 + BIN_S / 2 + BIN_S * np.arange(n_bins)
            pose = resample_pose(pose, frame_times, bin_times)

            key = f"{animal}_{date}_{bank}"
            names = list(d["cell_names"])
            keep = [i for i, n in enumerate(names) if key not in good or n in good[key]]
            channels = [int(re.search(r"_ch(\d+)", names[i]).group(1)) for i in keep]
            areas = [region(animal, bank, c) for c in channels]
            edges = np.concatenate([bin_times - BIN_S / 2, [bin_times[-1] + BIN_S / 2]])
            counts = bin_units([np.asarray(d["cell_activities"][i], float) for i in keep], edges)
            spikes.add_session(
                session_id,
                to_uint8_counts(counts, stem),
                row_start=row,
                unit_ids=[int(re.search(r"_cl(\d+)", names[i]).group(1)) for i in keep],
                unit_name=[names[i] for i in keep],
                unit_channel=channels,
                unit_area=areas,
                unit_area_group=[AREA_GROUP.get(a, "unknown") for a in areas],
            )

            poses.append(pose.astype(np.float32))
            ids.append(np.full(n_bins, session_id))
            meta.append(
                dict(
                    session_id=session_id,
                    session_name=stem,
                    animal=animal,
                    date=date,
                    bank=bank,
                    session_offset=row,
                    session_length=n_bins,
                    native_fps=fps,
                    t_start=bin_times[0],
                    n_units=len(keep),
                    good_filter=key in good,
                )
            )
            print(f"[{NAME}] {session_id} {stem}: {n_bins} frames, {len(keep)} units")
            row += n_bins

    write_pose_h5(os.path.join(out_dir, "pose.h5"), np.concatenate(poses), np.concatenate(ids))
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "meta.csv"), index=False)
    shutil.copy(SKELETON, os.path.join(out_dir, "skeleton.yaml"))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--raw-path", help="unzipped figshare dataset directory (not needed with --splits-only)"
    )
    ap.add_argument("--data-path", required=True, help="output root; writes <data-path>/kisn/")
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
