# Evaluation datasets and spike counts

`scripts/prepare_*.py` convert each raw dataset into the layout `RodentDiskDataset`
reads (`<data_path>/<name>/pose*.h5`, `skeleton.yaml`, `meta.csv`, center-only
`{split}_inds*_2s.npy`, `split_info.json`, and for neural data `spikes*.h5`).
Shared code: `src/befound/data/prepare.py`.

| dataset | script | pose | rate stored | splits | spikes |
|---|---|---|---|---|---|
| `calms21` | `prepare_calms21.py --raw-zip --data-path` | 2D, `pose_a1/a2.h5` (resident, intruder), 8 kp | 30 Hz | official train / test, every frame a center, val empty | - |
| `mabe22` | `prepare_mabe22.py --raw-path --data-path [--fill-holes]` | 2D, `pose_a1/a2/a3.h5`, 10 kp (tail middle / tip dropped); `--fill-holes` adds `pose_a{i}_filled.h5` | 30 Hz | train / test (submission) clips, every frame a center, val empty | - |
| `masmanidis` | `prepare_masmanidis.py --raw-path --data-path` | 2D bottom view, 7 kp (root = nose / tail midpoint) | 50 Hz (from 80) | 60-s blocks, 3:1:1 | `spikes.h5`, 20 ms |
| `kisn` | `prepare_kisn.py --raw-path --data-path` | 3D, 7 markers, mm | 50 Hz (from ~120) | 60-s blocks, 3:1:1 | `spikes.h5`, 20 ms, unit areas |
| `mouse_ephys` | `prepare_spikes.py --data-path [--out-path]` | existing | 100 Hz | existing | `spikes.h5`, `bin_rows` 2 (20 ms) |
| `virtual_rodent` | `prepare_spikes.py --data-path [--out-path]` | existing | 50 Hz | existing | `spikes_{base,xsession,xsubject}.h5` |

Then add `OFFSETS_3D` with `compute_seg_lengths.py --data-path ... --datasets ...`
(already in `constants.py` for these four datasets, as are `DATA_FPS` and `BODY_SCALE`).

## Loading

Encoding every window of a dataset with a trained model (CPU example; 2D datasets need
`encode_only=True`, see below):

```python
import torch
from torch.utils.data import DataLoader

from befound.data.data import RodentDiskDataset
from befound.data.train_utils import prepare_batch
from befound.get.get import collate_h5_dataset

dataset = RodentDiskDataset(
    data_path="/path/to/data/",       # trailing "/"
    dataset_names=["masmanidis"],
    train_val_test="test",
    model_window=51,
    min_interp_fps=30,                # loaded window covers 51 frames at 30 fps
    use_pe_indices=True,
    balanced_sampling=False,
    scale_body=True,
    load_neural=True,                 # + "spikes", "n_units" per sample
)
loader = DataLoader(dataset, batch_size=512, shuffle=False, collate_fn=collate_h5_dataset)
with torch.no_grad():
    for batch in loader:
        data = prepare_batch(
            batch, dataset, augment_dict={}, model_window=51, device="cpu",
            scrub_features=model.scrub_features, eval_fps={"masmanidis": 30},
            encode_only=True,
        )
        mu = model.encode({"x3d": data["x3d"], "pe_indices": data["pe_indices"]})["mu"]
```

Other datasets: `RodentDiskDataset(..., ["calms21"], "train", edge_pad=True)` (every frame
is a window, clip edges repeated) and `RodentDiskDataset(..., ["kisn", "mouse_ephys"],
"val", load_neural=True)` (3D, no `encode_only` needed).

- **Window sizes.** Masmanidis / KISN splits are built for 51 frames at 25 fps
  (103 stored frames; `--model-window`, `--min-interp-fps` to change). A loader whose
  `model_window` / `min_interp_fps` needs a longer window raises a `ValueError`
  (`split_info.json`). calms21 / mabe22 list every frame and require `edge_pad=True`.
- **Fixed evaluation fps.** `prepare_batch(..., eval_fps={"masmanidis": 30})` resamples a
  dataset to a fixed fps when the fps augmentation is off; the loaded window must cover
  51 frames at that fps (`min_interp_fps <= 30`), otherwise `prepare_batch` raises a
  `ValueError`. `eval_fps={"mabe22": 15}` with `min_interp_fps=15` gives the 15-Hz MABe22
  windows; near clip edges they repeat the clip's first / last 30-Hz frame.
- **Hole filling (MABe22).** Missed detections are stored at (0, 0). `prepare_mabe22.py
  --fill-holes` also writes `pose_a{i}_filled.h5`, where each missing keypoint is
  forward-filled within its clip (a hole at the clip start takes the first later value; a
  keypoint never tracked in a clip stays at the origin). `RodentDiskDataset(...,
  fill_holes=True)` reads those files instead; ids and splits are shared, so
  `eval_fps={"mabe22": 15}` and `fill_holes` combine freely. The flag only applies to
  `DATASETS_WITH_HOLES` (mabe22); calms21 has no missed detections and ignores it.
- **2D datasets are encode-only.** For `DATASETS_2D` (calms21, mabe22, masmanidis)
  `prepare_batch` must be called with `encode_only=True`: it builds `x3d` / `x2d` and
  `root` directly, without inverse kinematics (degenerate for planar poses, NaN for
  MABe22's missing keypoints stored at (0, 0)), and sets `2d_project = 1` whenever that
  field exists (i.e. when `"2d_project"` is in `scrub_features` or the augmentation is
  on, as before). `x6d` and `target_pose` stay zero, so these samples must not enter
  reconstruction losses: `befound.train.trainer` does not pass `encode_only`, so the 2D
  datasets are for separate encoding / evaluation pipelines, not for the training or
  reconstruction-evaluation configs.
- **Spikes.** With `load_neural=True` each sample also has `spikes` (counts of the
  session's units over `bin_rows` frames starting at the window's center frame,
  zero-padded to the largest unit count) and `n_units`; per-unit metadata via
  `dataset.get_unit_info(h5_key, session_id)`. Every dataset loaded together must
  have a spikes file.

## Tests

`tests/test_datasets.py` builds small synthetic datasets in a temporary directory and
checks the split isolation, the window / `edge_pad` checks, the `eval_fps` check, the
2D encode-only path on an untracked MABe22 mouse, empty unit sets and that a failed
prepare run leaves existing output files intact: `python -m pytest tests/` or
`python tests/test_datasets.py`.
