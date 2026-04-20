# Fork Changes

This document describes all additions this fork makes on top of the upstream
[Any-4D/Any4D](https://github.com/Any-4D/Any4D) repository. **No upstream
source file is modified** — every change is an additive file under `scripts/`,
`output/`, or at the repo root.

## Summary

Goal: run the pretrained Any4D model on a custom mcap-format robot-manipulation
dataset (static multi-cam + GT depth + GT intrinsics + GT camera pose) to
extract **3D point trajectories** for moving objects (manipulator / gripper)
and render them in a Rerun-based interactive viewer comparable to the
HuggingFace Space demo.

The fork does **not** retrain or modify the model. It only wires up a new
inference pipeline that feeds Any4D's public forward API
(`loss_of_one_batch_multi_view` + `preprocess_input_views_for_inference`) with
GT conditioning from our dataset, consumes its `pts3d` and `scene_flow`
outputs, and exports per-segment trajectories.

## Files added

| Path                                    | Purpose |
| --------------------------------------- | ------- |
| `scripts/any4d_mcap_trajectory.py`      | End-to-end inference + export pipeline (main deliverable) |
| `PROGRESS.md`                           | Running log of the effort: goals, dataset, findings, open issues |
| `CLAUDE.md`                             | Pointer instructing Claude-Code sessions to read `PROGRESS.md` first |
| `CHANGES.md`                            | This document |
| `output/` (gitignored recommended)      | Generated artifacts: `.rrd` recordings, per-segment `.npz` files, run logs |

No change to `any4d/`, `configs/`, `pyproject.toml`, or the upstream
`scripts/*.py`.

## Pipeline overview (`scripts/any4d_mcap_trajectory.py`)

A single CLI that given a dataset root and a camera name:

1. **Loads frames** — RGB jpg, float32 z-depth (meters, clipped 5 m), and a
   per-frame 3×3 intrinsics + 4×4 world-to-camera extrinsics from
   `trajectory_valid.h5`.
2. **Builds views** — resizes 1280×720 → 518×294 (Any4D's internal resolution
   at `patch_size=14`), scales intrinsics accordingly, converts z-depth to
   `depth_along_ray`, sets `camera_poses = identity(4)` for every view (our
   cameras are physically static, so world frame = frame-0 camera frame), and
   sets `is_metric_scale = True`.
3. **Runs per-window inference** — slides non-overlapping windows of
   `V = views_per_segment` frames at stride `view_stride`. Each segment gets a
   **fresh query grid** on its reference (view 0) at `query_stride_px` pixel
   spacing and a single model forward pass. Model used: `any4d_4v_combined.pth`
   with task config `pass_through` (all of `ray_directions_cam`,
   `depth_along_ray`, `camera_pose_quats`, `camera_pose_trans` enabled) and
   `++model.task.doppler_prob=0` to skip the Doppler branch that otherwise
   demands fields we don't produce.
4. **Extracts 3D trajectories** — per-segment, per-query:
   `xyz_ref[v] = ref_pts3d[query_uv] + scene_flow_v[query_uv]`
   in the model's reference frame. At export time this is transformed to the
   GT world via the static `c2w`. A below-threshold flow gate
   (`per_seg_flow_gate_m = 0.01 m`) zeros out sub-noise scene-flow to prevent
   static background from drifting. **UV** is computed by reprojecting the 3D
   (for the 2D overlay and the npz `traj_uvz` field) but never feeds back into
   the 3D trajectory.
5. **Dynamic/static classification** — per-query max UV displacement in
   original image pixels; threshold `motion_threshold_px = 30 px`.
6. **Exports**:
   - `output/<cam>.rrd` — Rerun recording with world frame
     `RIGHT_HAND_Z_UP` (MuJoCo convention), `/camera` at GT `c2w`, a point
     cloud built from **GT-depth** at model resolution (per-view, configurable
     stride), and per-segment `LineStrips3D` under `/scene/trajectories/seg_XX`
     colored by segment displacement. Past segments are not cleared, giving a
     visual "residue" of the whole episode's motion.
   - `output/npz_<cam>/seg_XXX.npz` — dataset-compatible per-segment trajectory
     files matching the upstream `trajectory/<cam>/samples/*.npz` schema:

     | field                   | shape       | meaning                                |
     | ----------------------- | ----------- | -------------------------------------- |
     | `traj_uvz`              | (N, V, 3)   | (u, v, z-depth) in original image pixels |
     | `keypoints`             | (N, 2)      | initial UV at segment ref frame        |
     | `query_frame_index`     | (1,)        | absolute frame index of ref            |
     | `segment_frame_indices` | (V,)        | all view frame indices                 |
     | `dense_query_count`     | (1,)        | N                                      |
     | `tracked_query_count`   | (1,)        | valid count                            |
     | `traj_valid_mask`       | (N,)        | all-views-valid                        |

## CLI reference

Typical run:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/any4d_mcap_trajectory.py \
    --dataset_root /path/to/wipe_the_table_gs/00000 \
    --camera env0_cam \
    --start_frame 0 --end_frame 250 \
    --views_per_segment 7 --view_stride 4 --query_stride_px 8 \
    --export_npz_dir output/npz_env0 \
    --export_rrd output/env0.rrd \
    --pointcloud_mode per_view --pc_sub_stride 1 --pc_match_model_res \
    --fps 30
```

Relevant flags:

- `--views_per_segment`, `--view_stride` — temporal context per segment.
- `--query_stride_px` — UV-grid density for queries (8 px → ~2405 points at
  518×294).
- `--per_seg_flow_gate_m` — scene-flow magnitude below which a point is held
  static in that view (default 0.01 m).
- `--motion_threshold_px` — UV-displacement gate for dynamic classification
  (default 30 px, in original image pixels).
- `--pc_match_model_res` — emit the point cloud at Any4D's internal resolution
  so it aligns exactly with the trajectories.
- `--pc_sub_stride` — sub-sampling stride for the point-cloud export.

## Design notes

- **Why per-window resets (no cross-segment chaining):** each segment's query
  IDs are independent; there is no long-range identity. This trades long-term
  tracking for robustness — accumulated scene-flow drifts rapidly on this OOD
  setting (MuJoCo render, perfectly static cameras, identity poses), so we
  rebuild the grid every 24 frames. Short ≤V-frame trails accumulate in the
  Rerun viewer without being cleared, so the episode-long gripper path is
  visible as a residue of overlapping short segments.
- **Why scene-flow direct 3D (no UV→depth roundtrip):** earlier variants that
  derived 3D from GT-depth or model-depth at the tracked UV showed
  "jump-to-background" artifacts near the gripper edge, because a few pixels
  of UV drift crossed a sharp depth step. Taking `ref_pts3d + scene_flow`
  directly removes UV drift from the loop — though the artifact persists in
  weaker form, suggesting `ref_pts3d` itself over-smooths small foreground
  objects. See `PROGRESS.md` §8 for the full diagnostic trail.
- **Why `is_metric_scale = True`:** dataset depths are in meters; we want the
  model's metric-scale conditioning path active so the output scale matches
  the input.
- **Why `doppler_prob = 0`:** the `pass_through` task in upstream enables a
  Doppler scene-flow input branch that expects `pts3d_cam` + `valid_mask`
  fields our dataset does not provide. Disabling it sidesteps the check.

## Reproduction

Environment setup (Python 3.12, uv):

```bash
cd <fork-root>
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[all]"
uv pip install socksio h5py imageio imageio-ffmpeg

mkdir -p checkpoints
wget -P checkpoints \
  https://huggingface.co/airlabshare/any4d-checkpoint/resolve/main/any4d_4v_combined.pth
```

Then invoke the CLI above for each camera.

## What is NOT changed

- No modification to `any4d/` package — the forward API, model code, task
  configs, and prediction heads are all upstream.
- No modification to upstream `scripts/demo_inference.py` or
  `scripts/any4d_gradio.py`.
- No modification to `configs/` — the `pass_through` task is an upstream
  preset; `doppler_prob=0` is a CLI-level hydra override, not a config change.
- No change to checkpoints.

## Status

See `PROGRESS.md` for the living log — current open issues (notably the
"trajectory jumps to background" artifact), what has been tried, and what is
worth trying next.
