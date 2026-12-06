"""
Write spikes.h5 for the neural datasets whose pose is already in RodentDiskDataset's
layout -- mouse_ephys and virtual_rodent -- so they can be loaded with
load_neural=True (spike counts per pose frame, see befound.data.prepare.SpikesWriter).

  mouse_ephys     pose.h5 (100 Hz) -> spikes.h5, bin_rows = 2 (20-ms counts):
                  per session (meta.csv), units with Include == 1 in
                  neuron_metadata.csv; row i of "counts" = spikes (spike_times.npy,
                  unit = spike_ptr.npy) in [time.npy[i], time.npy[i + 1]) -- a sample
                  centered on frame c gets the counts of frames c and c + 1.
                  unit_ids = NeuronID number, unit_area / unit_type from
                  neuron_metadata.csv.
  virtual_rodent  pose_{x_split}.h5 (50 Hz) -> spikes_{x_split}.h5, bin_rows = 1:
                  per session in that pose file, the session h5's
                  ephys/spike_counts columns flagged in its "active_units" attribute
                  (sessions without "ephys" are left out). unit_ids = column index,
                  unit_area = meta.csv recording_area.

If --out-path differs from --data-path, every other file of the dataset directory
(pose, skeleton.yaml, meta.csv, split files) is symlinked into
<out-path>/<dataset>/ so that one data_path serves both pose and spikes.

    python prepare_spikes.py --datasets mouse_ephys virtual_rodent \
        --data-path /path/to/data [--out-path /path/to/writable/data]
"""

import argparse
import os

import h5py
import numpy as np
import pandas as pd

from befound.data.prepare import SpikesWriter, bin_spike_times, session_table, to_uint8_counts

RAW_PREFIX = "/mnt/home/jwu10/working/ceph/data/"  # prefix of meta.csv's "path" column
VIRTUAL_RODENT_X_SPLITS = ["base", "xsession", "xsubject"]


def fix_path(path, data_path):
    """meta.csv session path, re-rooted from RAW_PREFIX to data_path."""
    return os.path.join(data_path, os.path.relpath(path, RAW_PREFIX))


def link_dataset_files(data_path, out_path, name):
    """Symlink everything in <data_path>/<name>/ except spikes*.h5 into
    <out_path>/<name>/ (absolute link targets)."""
    src_dir = os.path.realpath(os.path.join(data_path, name))
    dst_dir = os.path.join(out_path, name)
    os.makedirs(dst_dir, exist_ok=True)
    for f in sorted(os.listdir(src_dir)):
        dst = os.path.join(dst_dir, f)
        if f.startswith("spikes") or os.path.lexists(dst):
            continue
        os.symlink(os.path.join(src_dir, f), dst)


def prepare_mouse_ephys(data_path, out_path):
    """<out_path>/mouse_ephys/spikes.h5 from each session's spike_times.npy / spike_ptr.npy."""
    name = "mouse_ephys"
    meta = pd.read_csv(os.path.join(data_path, name, "meta.csv"))
    neurons = pd.read_csv(os.path.join(data_path, name, "neuron_metadata.csv"))
    with h5py.File(os.path.join(data_path, name, "pose.h5"), "r") as f:
        ids = np.asarray(f["ids"])
    sessions = {sid: (start, n) for sid, start, n in session_table(ids)}

    with SpikesWriter(os.path.join(out_path, name, "spikes.h5"), bin_rows=2, bin_ms=20) as spikes:
        for _, row in meta.iterrows():
            start, n = sessions[int(row.session_id)]
            assert (start, n) == (row.session_offset, row.session_length), row.session_name
            prefix = f"{row.session_name}_"
            units = neurons[neurons.NeuronID.str.startswith(prefix) & (neurons.Include == 1)]
            folder = fix_path(row.path, data_path)
            if len(units) == 0 or not os.path.exists(f"{folder}/spike_times.npy"):
                print(f"[{name}] {row.session_id} {row.session_name}: no units, skipped")
                continue
            unit_ids = units.NeuronID.str[len(prefix) :].astype(int).values  # 1-based
            order = np.argsort(unit_ids)
            unit_ids, units = unit_ids[order], units.iloc[order]

            t = np.load(f"{folder}/time.npy")[:, 0]
            assert len(t) == n, (row.session_name, len(t), n)
            edges = np.concatenate([t, [t[-1] + (t[-1] - t[-2])]])
            spike_times = np.load(f"{folder}/spike_times.npy")[:, 0]
            spike_unit = np.load(f"{folder}/spike_ptr.npy")[:, 0].astype(np.int64)  # 0-based
            counts = np.stack(
                [bin_spike_times(spike_times[spike_unit == u - 1], edges) for u in unit_ids], 1
            )
            spikes.add_session(
                row.session_id,
                to_uint8_counts(counts, row.session_name),
                row_start=start,
                unit_ids=unit_ids,
                unit_area=units.Area.values.astype(str),
                unit_type=units.Type.values.astype(str),
            )
            print(f"[{name}] {row.session_id} {row.session_name}: {len(unit_ids)} units")


def prepare_virtual_rodent(data_path, out_path):
    """<out_path>/virtual_rodent/spikes_{x_split}.h5 from each session h5's ephys/spike_counts."""
    name = "virtual_rodent"
    meta = pd.read_csv(os.path.join(data_path, name, "meta.csv")).set_index(
        "session_id", drop=False
    )
    for x_split in VIRTUAL_RODENT_X_SPLITS:
        with h5py.File(os.path.join(data_path, name, f"pose_{x_split}.h5"), "r") as f:
            ids = np.asarray(f["ids"])
        with SpikesWriter(
            os.path.join(out_path, name, f"spikes_{x_split}.h5"), bin_rows=1, bin_ms=20
        ) as spikes:
            for sid, start, n in session_table(ids):
                row = meta.loc[sid]
                with h5py.File(fix_path(row.path, data_path), "r") as h:
                    if "ephys" not in h:
                        print(f"[{name}_{x_split}] {sid} {row.session_name}: no ephys, skipped")
                        continue
                    ds = h["ephys/spike_counts"]
                    active = np.asarray(ds.attrs["active_units"]).astype(bool)
                    counts = ds[:][:, active]
                assert len(counts) == n, (row.session_name, len(counts), n)
                spikes.add_session(
                    sid,
                    counts.astype(np.uint8),
                    row_start=start,
                    unit_ids=np.flatnonzero(active),
                    unit_area=[str(row.recording_area)] * int(active.sum()),
                )
                print(f"[{name}_{x_split}] {sid} {row.session_name}: {int(active.sum())} units")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["mouse_ephys", "virtual_rodent"],
        choices=["mouse_ephys", "virtual_rodent"],
    )
    ap.add_argument(
        "--data-path", required=True, help="root holding <dataset>/pose*.h5, meta.csv, ..."
    )
    ap.add_argument(
        "--out-path",
        default=None,
        help="where to write <dataset>/spikes*.h5 (default: --data-path)",
    )
    args = ap.parse_args()
    data_path = os.path.realpath(args.data_path)
    out_path = os.path.realpath(args.out_path or args.data_path)

    for name in args.datasets:
        os.makedirs(os.path.join(out_path, name), exist_ok=True)
        if out_path != data_path:
            link_dataset_files(data_path, out_path, name)
        if name == "mouse_ephys":
            prepare_mouse_ephys(data_path, out_path)
        else:
            prepare_virtual_rodent(data_path, out_path)


if __name__ == "__main__":
    main()
