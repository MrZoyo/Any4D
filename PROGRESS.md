# Any4D on mcap_compat dataset — progress log

Working dir: `/DATA/disk1/zoyo/Any4D`

Primary script: `scripts/any4d_mcap_trajectory.py`
Secondary assets: `output/`

## 1. Goal

Use the open-source Any4D model (https://github.com/Any-4D/Any4D) on our
own mcap-format dataset to **visualize 3D trajectories of moving objects**
(manipulator / gripper) during a manipulation episode, then render them in
an interactive 3D viewer similar to the HuggingFace Space demo
(https://huggingface.co/spaces/theairlabcmu/Any4D).

## 2. Dataset

- Location: `/DATA/disk1/zoyo/mcap/wipe_the_table_gs/00000`
- Task: `wipe_the_table` simulated, gaussian-rendered (MuJoCo scene)
- 251 frames @ 30 fps, three cameras: `env0_cam`, `env1_cam`, `wrist_cam`
- Only the two environment cameras are used here.
- Each camera:
  - `rgb/<cam>/NNNNN.jpg`  1280×720
  - `depth/<cam>/NNNNN.npy` float32 z-depth in meters, clipped to 5 m
  - `trajectory_valid.h5` — per-frame intrinsics (3×3) and extrinsics (w2c 4×4)
- Intrinsics: `fx=fy=905.44, cx=640, cy=360` (constant)
- Extrinsics are **constant** across the episode (static cameras); verified
  `max |extr[t] - extr[0]| = 0`
- World frame: MuJoCo convention, Z-up
- Dataset also bundles "ground-truth" trajectories under
  `trajectory/<cam>/samples/*.npz` — we mimic this format when exporting
  (see §6).

## 3. Environment setup (done)

```bash
cd /DATA/disk1/zoyo/Any4D
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[all]"
uv pip install socksio h5py imageio imageio-ffmpeg
```

- Repo was cloned via ssh (`git@github.com:Any-4D/Any4D.git`).
- Checkpoint: `checkpoints/any4d_4v_combined.pth` (7.2 GB) downloaded from
  `https://huggingface.co/airlabshare/any4d-checkpoint/resolve/main/any4d_4v_combined.pth`.
  Required 3 `wget -c` resumes due to proxy drops.
- CUDA: torch 2.6.0+cu124, H200 143 GB. GPU 1 is free, GPU 0/2 busy — run
  with `CUDA_VISIBLE_DEVICES=1`.

## 4. Key Any4D facts (learned from code + paper)

- Model architecture: `aat_ifr_24_layers` — 24-layer alternating-attention
  info-sharing transformer (paper says 12 blocks; code has 24 layers; same
  thing, different counting). No hard cap on number of views in this config
  (other configs have `max_num_views=1000`).
- Training: **4 views per batch** (fixed); paper explicitly notes 4-view
  training is what enables multi-view generalization.
- Inference: paper validated stable behaviour up to ~64 views; our setup
  uses 7 views/segment.
- Forward API (`any4d.models.any4d.model.Any4D.forward`) accepts
  per-view optional conditioning:
  - `ray_directions_cam` (B, H, W, 3)
  - `depth_along_ray` (B, H, W, 1)
  - `camera_pose_quats` (B, 4)  — cam2world RDF
  - `camera_pose_trans` (B, 3)
  - `is_metric_scale` (B, 1)
- Public inference entry: `any4d.utils.inference.{validate,preprocess}_input_views_for_inference`
  + `loss_of_one_batch_multi_view`. Allowed view keys:
  `img, data_norm_type, depth_z, intrinsics|ray_directions, camera_poses,
  is_metric_scale, true_shape, idx, instance`.
- Task configs: `configs/model/task/*.yaml` — 27 presets controlling which
  conditioning gets fed in. We use **`pass_through`** (all three: rays +
  depth + pose) but with `++model.task.doppler_prob=0` to skip the Doppler
  scene-flow input path that otherwise demands a `pts3d_cam` / `valid_mask`
  field we don't have.
- Per-pixel outputs are dense at the model's internal resolution **518×294**
  (patch_size=14 → 37×21 tokens); outputs include `pts3d` (in ref frame),
  `pts3d_cam`, `depth_along_ray`, `ray_directions`, `cam_quats`, `cam_trans`,
  and `scene_flow` (per-view allo-centric, relative to ref view 0).
- `RESOLUTION_MAPPINGS[518]` picks 518×294 for our 16:9 aspect ratio.

## 5. Inference pipeline (`per_window_tracking`)

Implemented in `scripts/any4d_mcap_trajectory.py`.

### 5.1 View construction

- Images resized 1280×720 → 518×294 (bilinear), depth → same with nearest
  neighbor (no blur into neighbors), intrinsics scaled by (518/1280, 294/720)
  (slightly non-equal scale ⇒ fx≠fy, but Any4D uses per-pixel ray dirs so it
  doesn't matter).
- Cameras are physically static, so every view's `camera_poses` is set to
  identity(4) — world frame = frame-0 camera frame.
- `is_metric_scale=True` always; GT depth is metric.

### 5.2 Per-window protocol (sliding grid reset)

Each segment:

- `views = [k, k+4, k+8, k+12, k+16, k+20, k+24]` — **7 views, stride 4, span 24 frames**.
- Fresh query grid at the ref view, `query_stride_px=8` ⇒ 2405 query points
  per segment on a ~64×37 grid in target resolution.
- Segments are non-overlapping (next starts at `k + view_stride*(V-1) = k+24`).
- Inside each segment, per-view flow-gate: if `||scene_flow|| < 0.01 m` in a
  given segment, force that point's UV identical to ref UV (prevents static
  background from drifting due to sub-threshold noise flow accumulating
  across views — this was critical: without it, median UV displacement was
  ~280 px at the end of the episode).
- Segments share no query IDs (no chaining).
- 12 segments cover the 251-frame episode (last segment is truncated).

Parameter choice justification: 7 views is near the training distribution
(4 views per batch), stride 4 gives dense enough coverage for scene flow
to stay accurate, and 24-frame span matches a typical sub-action length
(pick / place / wipe-stroke). Paper verified model stability at much
larger view counts so going wider is an option.

### 5.3 3D position of each track

Direct from model: `xyz_ref[i] = ref_pts3d[query_uv] + scene_flow_i[query_uv]`,
in the model's ref/world frame (= view 0 cam frame because input poses are
identity). At export time we transform to the GT world via the static
camera's `c2w`. **No GT-depth or model-depth reprojection is involved.**

UV is still computed (by reprojecting the 3D back through `intr_scaled`) for
two reasons: it drives the dynamic/static mask (max-UV-displacement gate)
and it goes into the npz `traj_uvz` field with a GT-depth lookup at that
UV. Neither feeds back into the rrd 3D trajectories.

### 5.4 Dynamic/static classification

- For each segment: `max UV displacement in original pixels > 30 px`
  ⇒ dynamic; else static.
- Dynamic points per segment (env0): 80, 63, 97, 0, 61, 103, 127, 22, 0, 0, 1, 6.
  Segments with 0 dynamic points correspond to "gripper idle" phases
  (frames 72–96, 192–240) — matches ground truth.
- env1 similar but fewer dynamic points per segment (top-down view has
  smaller gripper footprint).

## 6. Outputs

```
output/
├── env0.rrd                  Rerun recording (interactive 3D view)
├── env1.rrd                  Same for env1_cam
├── npz_env0/                 12 × seg_XXX.npz dataset-compatible
│   └── seg_000.npz           traj_uvz (2405,7,3), keypoints, …
├── npz_env1/                 Same for env1
```

### 6.1 NPZ format (dataset-compatible, core fields)

For each of the 12 segments per camera:

| field                    | shape      | dtype   | meaning                              |
| ------------------------ | ---------- | ------- | ------------------------------------ |
| `traj_uvz`               | (2405,7,3) | float32 | (u, v, z-depth) in original pixels   |
| `keypoints`              | (2405,2)   | float32 | initial UV at segment ref frame      |
| `query_frame_index`      | (1,)       | int32   | absolute frame index of ref          |
| `segment_frame_indices`  | (7,)       | int32   | all view frame indices               |
| `dense_query_count`      | (1,)       | int32   | N = 2405                             |
| `tracked_query_count`    | (1,)       | int32   | valid count                          |
| `traj_valid_mask`        | (2405,)    | bool    | all-views-valid (UV in bounds + z>0) |

### 6.2 Rerun .rrd

- World coordinates `RIGHT_HAND_Z_UP` (matches MuJoCo).
- `/camera` at GT `c2w = inv(w2c)`, pinhole with scaled intrinsics.
- **Point cloud** built from RGB+GT-depth at model resolution 518×294 with
  `pc_sub_stride=1`, sampled at every unique view frame
  (`pointcloud_mode=per_view`). Depth < 5 m kept.
- **Trajectories**: per-segment `LineStrips3D` under
  `/scene/trajectories/seg_XX`, with 3D from `ref_pts3d + scene_flow`
  (see §5.3). Tick on each view frame so the trail grows with the time
  cursor. **No `rr.Clear` at segment end** — past segments' final strips
  stay in the scene (each on its own entity path). As the time cursor
  advances, earlier segments' trails accumulate, giving a visual "residue"
  of the whole episode's motion rather than a 24-frame rolling window.
- RGB stream is **not** logged (saved ~280 MB).
- Trajectory color: rainbow by that segment's `max_uv_disp_px`.

Because the point cloud comes from GT depth and the trajectories come
from model `pts3d + scene_flow`, mismatches between the two surface
directly: a track that floats above the table or stretches into space
indicates the model placed `ref_pts3d` (or the cumulative flow) somewhere
the GT geometry isn't.

### 6.3 Rerun serving (SSH + browser)

```bash
# on server, for env0:
.venv/bin/rerun --serve-web --bind 127.0.0.1 \
  --port 9876 --web-viewer-port 9090 output/env0.rrd

# for env1: ports 9877 + 9091
```

Local SSH port forwarding:
```bash
ssh -L 9090:127.0.0.1:9090 \
    -L 9091:127.0.0.1:9091 \
    -L 9876:127.0.0.1:9876 \
    -L 9877:127.0.0.1:9877 \
    <user>@<host>
```

Browser URLs (rerun prints these at startup):
- `http://localhost:9090?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Fproxy`
- `http://localhost:9091?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9877%2Fproxy`

Currently active background tasks:
- `ba51rxepl` — env0 rerun server (port 9876 / web 9090)
- `btdw9l7e3` — env1 rerun server (port 9877 / web 9091)

File sizes:
- `env0.rrd` = 122.8 MB
- `env1.rrd` = 130.7 MB

## 7. Command reference

Re-run inference + export both npz and .rrd for env0:
```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/any4d_mcap_trajectory.py \
  --dataset_root /DATA/disk1/zoyo/mcap/wipe_the_table_gs/00000 \
  --camera env0_cam \
  --start_frame 0 --end_frame 250 \
  --views_per_segment 7 --view_stride 4 --query_stride_px 8 \
  --export_npz_dir output/npz_env0 \
  --export_rrd output/env0.rrd \
  --pointcloud_mode per_view --pc_sub_stride 1 --pc_match_model_res \
  --fps 30
```

Same for env1_cam with the obvious substitutions.

Useful flags:
- `--window_span` / `--view_stride` / `--views_per_segment` — temporal context
- `--query_stride_px` — UV grid density for queries (8 → 2405 points)
- `--per_seg_flow_gate_m` — below-threshold flow gets forced to 0 (default 0.01 m)
- `--motion_threshold_px` — UV displacement gate for dynamic classification (default 30 px)
- `--pc_match_model_res` — use model's 518×294 for the point cloud
- `--pc_sub_stride` — sub-sampling stride for the point cloud

## 8. Open problems

### 8.1 Trajectories "jump to background" in 3D (PRIMARY ISSUE)

- 2D overlay on RGB looks reasonable: dynamic UV tracks follow the gripper.
- All three 3D-reconstruction paths show the same "jump to background"
  artifact in the rerun viewer:
  1. **GT depth at tracked UV** — UV drifts a few px off the gripper edge,
     GT depth at the drifted UV is the table/wall (sharp depth step) ⇒
     3D leaps to background. (Original implementation.)
  2. **Model pts3d at tracked UV** (`--traj_depth_source model`, since
     removed) — Same artifact even though model depth is smooth at edges.
     Tells us the issue isn't the depth-edge sharpness; the **UV itself
     is on background**, so any depth source produces a background point.
  3. **scene_flow direct** (current, only path) — Skip UV→depth roundtrip
     entirely: 3D = `ref_pts3d[query_uv] + scene_flow[query_uv]`,
     transformed to world via static `c2w`. Still jumps. **This rules out
     UV drift as the sole cause** — even with no UV in the loop, the
     model's own `ref_pts3d + flow` lands on background.
- Remaining hypotheses (in likelihood order):
  - **`ref_pts3d` over-smooths small objects.** DPT head has a wide
    receptive field; gripper is only a few px wide and sits in front of a
    large flat table. Predicted ref pts3d at the gripper's query pixels is
    likely already on the table plane (depth ~table, not ~gripper). With a
    wrong starting 3D, scene_flow can't recover.
  - **scene_flow magnitude is under-estimated** on this OOD setting
    (MuJoCo render + perfectly static cameras + identity input poses).
    Flow predicts roughly the right *direction* but not the right amount,
    so 3D stays glued to the background plane.
  - Training-distribution mismatch: Any4D never saw "static double cam
    watching a small metal gripper sweep". Both ref pts3d and scene_flow
    quality degrade together.
- **Diagnostic still TODO**: print `ref_3d` z at known-gripper segment
  ref UVs (e.g. seg 7 around frame 144). If z is closer to table z than
  gripper z, hypothesis #1 is confirmed.

### 8.2 Dataset may have sub-pixel RGB↔depth offset (UNVERIFIED)

User observation: at pixel scale, the RGB edge of the gripper and the
depth-discontinuity edge appear off by roughly 1 px. If confirmed, this
compounds problem 8.1 because any UV drift hops across a depth boundary
at tight tolerances.

Not investigated yet. To verify: sample a known gripper edge pixel,
compare depth left of edge vs right of edge vs RGB intensity.

### 8.3 Known tradeoff of the per-window design

Because each segment has its own query grid and no chaining, there is no
true long-range cross-segment identity — a given query id in segment 1
has no counterpart in segment 2. Each individual trail is ≤24 frames.
Since **2026-04-20** we no longer Clear past segments, so the rrd now
accumulates all short trails; the overall gripper path is visible as a
"residue" of overlapping short segments rather than a single continuous
line. For a true single long trail, a chain-mode implementation on top
of scene-flow direct 3D would be needed (see §9).

## 9. Not yet attempted

- Print/diagnose `ref_pts3d` z values at gripper-region query UVs to
  confirm/reject hypothesis 8.1.#1 (ref pts3d already on background).
- Quantify RGB↔depth sub-pixel alignment on this dataset (8.2).
- Use `motion_mask` from model output to restrict query seeding to
  scene-flow > threshold regions (reduces population of tracks that can
  drift onto background; doesn't fix root cause).
- Compare against dataset-bundled GT trajectories in
  `trajectory/<cam>/samples/*.npz` (generated by a separate tracker; a
  sanity check for both export format and Any4D's accuracy here).
