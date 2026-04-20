"""
Run Any4D on mcap_compat dataset with GT depth + intrinsics + (identity) pose,
extract point tracks, and render 2D trajectory overlay on original RGB → mp4.

Usage:
    python scripts/any4d_mcap_trajectory.py \
        --dataset_root /path/to/wipe_the_table_gs/00000 \
        --camera env0_cam \
        --ref_frame 0 --start_frame 0 --end_frame 31 \
        --checkpoint checkpoints/any4d_4v_combined.pth \
        --out output/env0_tracks.mp4
"""

import argparse
import os
from pathlib import Path

import cv2
import h5py
import hydra
import imageio.v2 as imageio
import numpy as np
import torch
import torchvision.transforms as tvf
from PIL import Image

from any4d.models import init_model
from any4d.utils.inference import (
    loss_of_one_batch_multi_view,
    preprocess_input_views_for_inference,
    validate_input_views_for_inference,
)
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT


# ---------- hydra cfg ----------


def init_hydra_config(config_path, overrides=None):
    config_dir = os.path.dirname(config_path)
    config_name = os.path.basename(config_path).rsplit(".", 1)[0]
    relative = os.path.relpath(config_dir, os.path.dirname(os.path.abspath(__file__)))
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize(version_base=None, config_path=relative)
    if overrides is not None:
        return hydra.compose(config_name=config_name, overrides=overrides)
    return hydra.compose(config_name=config_name)


def build_model(checkpoint_path: str, device: torch.device):
    cfg = init_hydra_config(
        "configs/train.yaml",
        overrides=[
            "machine=local",
            "+machine.external_benchmark_data_root_data_dir=/tmp",
            "model=any4d",
            "model.encoder.uses_torch_hub=false",
            "model/task=pass_through",
            "++model.task.doppler_prob=0",
        ],
    )
    model = init_model(cfg.model.model_str, cfg.model.model_config)
    model.to(device)
    print(f"Loading checkpoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"  missing: {len(missing)}, unexpected: {len(unexpected)}")
    model.eval()
    return model, cfg.model.data_norm_type


# ---------- dataset I/O ----------


def load_dataset_frames(dataset_root: Path, camera: str, frame_indices: list):
    rgb_dir = dataset_root / "rgb" / camera
    depth_dir = dataset_root / "depth" / camera
    imgs = [np.array(Image.open(rgb_dir / f"{i:05d}.jpg").convert("RGB")) for i in frame_indices]
    depths = [np.load(depth_dir / f"{i:05d}.npy") for i in frame_indices]
    with h5py.File(dataset_root / "trajectory_valid.h5", "r") as f:
        intr = f[f"observation/camera/intrinsics/{camera}"][frame_indices[0]].astype(np.float32)
        w2c = f[f"observation/camera/extrinsics/{camera}"][frame_indices[0]].astype(np.float32)
    return imgs, depths, intr, w2c


# target resolution from aspect ratio (matches Any4D's RESOLUTION_MAPPINGS 518 set)
RESOLUTION_518 = {
    1.000: (518, 518),
    1.321: (518, 392),
    1.542: (518, 336),
    1.762: (518, 294),
    2.056: (518, 252),
    3.083: (518, 168),
    0.757: (392, 518),
    0.649: (336, 518),
    0.567: (294, 518),
    0.486: (252, 518),
}


def choose_target_wh(w: int, h: int):
    ar = w / h
    key = min(RESOLUTION_518.keys(), key=lambda k: abs(k - ar))
    return RESOLUTION_518[key]


def resize_intrinsics(intr: np.ndarray, src_wh, dst_wh):
    sw, sh = src_wh
    dw, dh = dst_wh
    sx, sy = dw / sw, dh / sh
    out = intr.copy()
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


# ---------- view construction ----------


def build_views(imgs, depths, intr_orig, target_wh, norm_type: str):
    H0, W0 = imgs[0].shape[:2]
    intr_scaled = resize_intrinsics(intr_orig, (W0, H0), target_wh)
    norm = IMAGE_NORMALIZATION_DICT[norm_type]
    transform = tvf.Compose([tvf.ToTensor(), tvf.Normalize(mean=norm.mean, std=norm.std)])
    tw, th = target_wh

    views = []
    for idx, (rgb, depth) in enumerate(zip(imgs, depths)):
        rgb_r = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        depth_r = cv2.resize(depth, (tw, th), interpolation=cv2.INTER_NEAREST)
        img_t = transform(rgb_r).unsqueeze(0)  # (1, 3, th, tw)
        depth_t = torch.from_numpy(depth_r.astype(np.float32)).unsqueeze(0).unsqueeze(-1)  # (1, th, tw, 1)
        intr_t = torch.from_numpy(intr_scaled).unsqueeze(0).float()  # (1, 3, 3)
        pose_t = torch.eye(4).unsqueeze(0).float()  # (1, 4, 4) - cam2world = I for static cam
        views.append(
            {
                "img": img_t,
                "data_norm_type": [norm_type],
                "depth_z": depth_t,
                "intrinsics": intr_t,
                "camera_poses": pose_t,
                "is_metric_scale": torch.ones(1, dtype=torch.bool),
                "idx": idx,
                "instance": str(idx),
                "true_shape": np.int32([[th, tw]]),
            }
        )
    return views, intr_scaled


# ---------- inference + point tracks ----------


@torch.no_grad()
def run_inference(model, views, device, use_amp=True):
    views = validate_input_views_for_inference(views)
    views = preprocess_input_views_for_inference(views)
    result = loss_of_one_batch_multi_view(views, model, None, device, use_amp=use_amp)
    return result


def sample_query_pixels(non_amb_mask: np.ndarray, stride_px: int = 20):
    """Sample a grid of query pixels inside the valid (non-ambiguous) mask."""
    H, W = non_amb_mask.shape
    vs = np.arange(stride_px // 2, H, stride_px)
    us = np.arange(stride_px // 2, W, stride_px)
    uu, vv = np.meshgrid(us, vs)
    uv = np.stack([uu.ravel(), vv.ravel()], axis=-1)  # (N, 2)
    keep = non_amb_mask[uv[:, 1], uv[:, 0]] > 0
    return uv[keep]


def bilinear_sample_xyz(arr: np.ndarray, uv: np.ndarray):
    """arr: (H, W, 3); uv: (N, 2) float. Returns (N, 3) bilinearly interpolated."""
    H, W = arr.shape[:2]
    u = uv[:, 0]
    v = uv[:, 1]
    u0 = np.clip(np.floor(u).astype(np.int32), 0, W - 1)
    u1 = np.clip(u0 + 1, 0, W - 1)
    v0 = np.clip(np.floor(v).astype(np.int32), 0, H - 1)
    v1 = np.clip(v0 + 1, 0, H - 1)
    fu = (u - np.floor(u))[:, None]
    fv = (v - np.floor(v))[:, None]
    return (arr[v0, u0] * (1 - fu) * (1 - fv)
            + arr[v0, u1] * fu * (1 - fv)
            + arr[v1, u0] * (1 - fu) * fv
            + arr[v1, u1] * fu * fv)


@torch.no_grad()
def per_window_tracking(
    model, imgs, depths, intr_orig, target_wh, norm_type,
    views_per_segment: int, view_stride: int, query_stride_px: int,
    device, use_amp: bool,
    per_seg_flow_gate_m: float = 0.01,
    motion_threshold_px: float = 30.0,
):
    """
    Independent per-window tracking (no chain across segments).

    Each segment samples `views_per_segment` views at `view_stride` frame
    intervals starting at k: views = [k, k+d, k+2d, ..., k+(V-1)d].
    A fresh grid of query pixels is placed on the reference (view 0) of each
    segment. A single forward pass produces UV positions at every non-ref view.

    Segments are non-overlapping (next seg starts at k + (V-1)*d), so each
    segment's query IDs are independent.

    Returns:
        segments: list[dict] with keys
            - view_frames: list of global frame indices (length up to V)
            - tracks_uv_orig: (len(view_frames), N, 2) in original image pixels
            - dynamic_mask: (N,) bool
            - max_disp_px: (N,) float, total UV displacement
    """
    H0, W0 = imgs[0].shape[:2]
    tw, th = target_wh
    intr_scaled = resize_intrinsics(intr_orig, (W0, H0), target_wh)
    depths_target = [cv2.resize(d, target_wh, interpolation=cv2.INTER_NEAREST)
                     for d in depths]

    segment_span = view_stride * (views_per_segment - 1)  # e.g. 4 * 6 = 24
    n_frames = len(imgs)

    # Query grid (same for every segment — platter reset)
    us = np.arange(query_stride_px // 2, tw, query_stride_px)
    vs = np.arange(query_stride_px // 2, th, query_stride_px)
    uu, vv = np.meshgrid(us, vs)
    query_uv_template = np.stack([uu.ravel(), vv.ravel()], axis=-1).astype(np.float32)
    N = len(query_uv_template)
    print(f"Per-window tracking: V={views_per_segment}, d={view_stride}, "
          f"span={segment_span} frames, {N} query points/segment")

    segments = []
    k = 0
    while k < n_frames - 1:
        # Build view frame list; truncate at episode end
        view_frames = []
        for i in range(views_per_segment):
            f = k + i * view_stride
            if f >= n_frames:
                break
            view_frames.append(f)
        # If we ran out with <2 views, try to append the last frame
        if len(view_frames) < 2:
            if n_frames - 1 > view_frames[0]:
                view_frames.append(n_frames - 1)
            else:
                break

        query_uv = query_uv_template.copy()
        views, _ = build_views(
            [imgs[f] for f in view_frames],
            [depths[f] for f in view_frames],
            intr_orig, target_wh, norm_type,
        )
        result = run_inference(model, views, device, use_amp=use_amp)

        ref_pts3d = result["pred1"]["pts3d"][0].detach().cpu().float().numpy()
        ref_3d = bilinear_sample_xyz(ref_pts3d, query_uv).astype(np.float32)

        # Direct scene-flow 3D trajectory: ref_3d + flow at each view, no
        # UV→depth roundtrip. UV is still computed (by reprojection) for the
        # dynamic-mask classifier and for the npz UV field, but it has no
        # effect on the 3D position.
        xyz_traj = [ref_3d]
        seg_uv_target = [query_uv.copy()]
        n_moved_total = 0
        for i in range(1, len(view_frames)):
            sf = result[f"pred{i+1}"]["scene_flow"][0].detach().cpu().float().numpy()
            flow = bilinear_sample_xyz(sf, query_uv)

            flow_mag = np.linalg.norm(flow, axis=-1)
            static_in_view = flow_mag < per_seg_flow_gate_m
            flow[static_in_view] = 0.0

            new_3d = (ref_3d + flow).astype(np.float32)
            xyz_traj.append(new_3d)

            z = np.clip(new_3d[:, 2], 1e-6, None)
            u_new = intr_scaled[0, 0] * new_3d[:, 0] / z + intr_scaled[0, 2]
            v_new = intr_scaled[1, 1] * new_3d[:, 1] / z + intr_scaled[1, 2]
            new_uv = np.stack([u_new, v_new], axis=-1).astype(np.float32)
            new_uv = np.where(static_in_view[:, None], query_uv, new_uv)
            seg_uv_target.append(new_uv)
            n_moved_total += int((~static_in_view).sum())

        seg_uv_target = np.stack(seg_uv_target, axis=0)  # (V_actual, N, 2)
        seg_xyz_ref = np.stack(xyz_traj, axis=0)         # (V_actual, N, 3) in ref/world frame

        # Scale to original image pixels
        sx = W0 / tw
        sy = H0 / th
        seg_uv_orig = seg_uv_target.copy()
        seg_uv_orig[..., 0] *= sx
        seg_uv_orig[..., 1] *= sy

        # Dynamic classification (UV displacement in original pixels)
        uv_disp = np.linalg.norm(seg_uv_orig - seg_uv_orig[0:1], axis=-1)
        max_disp_px = uv_disp.max(axis=0)
        dynamic_mask = max_disp_px > motion_threshold_px

        segments.append({
            "view_frames": view_frames,
            "tracks_uv_orig": seg_uv_orig,
            "tracks_xyz_ref": seg_xyz_ref,
            "dynamic_mask": dynamic_mask,
            "max_disp_px": max_disp_px,
        })

        print(f"  seg {len(segments):2d}: views {view_frames}  "
              f"dyn={int(dynamic_mask.sum()):4d}/{N}  "
              f"max_disp={max_disp_px.max():6.1f}px  "
              f"total_moves={n_moved_total}")

        # Next segment starts at end of this one (non-overlapping)
        if view_frames[-1] >= n_frames - 1:
            break
        k = view_frames[-1]

    return segments


def render_per_window_frames(
    imgs, segments,
    static_color_bgr, static_alpha, trail_len,
):
    """Render full-episode mp4; each frame looks up its active segment."""
    H, W = imgs[0].shape[:2]
    frames = []
    # Assign frames to segments: each segment i "owns" frames
    # [view_frames[0], view_frames[-1]]; overlap at boundary goes to the later seg.
    frame_to_seg = [None] * len(imgs)
    for si, seg in enumerate(segments):
        start, end = seg["view_frames"][0], seg["view_frames"][-1]
        for t in range(start, end + 1):
            frame_to_seg[t] = si  # later seg overwrites overlap boundary

    for t in range(len(imgs)):
        bgr_canvas = cv2.cvtColor(imgs[t], cv2.COLOR_RGB2BGR)
        seg_i = frame_to_seg[t]
        if seg_i is None:
            frames.append(cv2.cvtColor(bgr_canvas, cv2.COLOR_BGR2RGB))
            continue
        seg = segments[seg_i]
        vf = np.asarray(seg["view_frames"])
        tracks = seg["tracks_uv_orig"]  # (V, N, 2)
        N = tracks.shape[1]
        dynamic_mask = seg["dynamic_mask"]
        colors = rainbow_colors(N, by=seg["max_disp_px"])
        colors[~dynamic_mask] = np.array(static_color_bgr, dtype=np.uint8)

        def uv_at(tt):
            if tt <= vf[0]:
                return tracks[0]
            if tt >= vf[-1]:
                return tracks[-1]
            idx = int(np.searchsorted(vf, tt, side="right") - 1)
            a = (tt - vf[idx]) / max(vf[idx + 1] - vf[idx], 1)
            return (1 - a) * tracks[idx] + a * tracks[idx + 1]

        # Static dots
        static_idx = np.where(~dynamic_mask)[0]
        if static_idx.size > 0:
            pos_s = np.round(uv_at(t)[static_idx]).astype(np.int32)
            valid = ((pos_s[:, 0] >= 0) & (pos_s[:, 0] < W)
                     & (pos_s[:, 1] >= 0) & (pos_s[:, 1] < H))
            col_s = tuple(int(c) for c in static_color_bgr)
            if static_alpha < 1.0:
                overlay = bgr_canvas.copy()
                for px, py in pos_s[valid]:
                    cv2.circle(overlay, (int(px), int(py)), 2, col_s,
                               -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, static_alpha,
                                bgr_canvas, 1 - static_alpha, 0, bgr_canvas)
            else:
                for px, py in pos_s[valid]:
                    cv2.circle(bgr_canvas, (int(px), int(py)), 2, col_s,
                               -1, cv2.LINE_AA)

        # Dynamic trails — interpolate UV at each frame in [t-trail_len, t]
        trail_start = max(vf[0], t - trail_len)
        trail_frames = list(range(trail_start, t + 1))
        trail_uv = np.stack([uv_at(tt) for tt in trail_frames], axis=0)  # (Tt, N, 2)
        for n in np.where(dynamic_mask)[0]:
            pts = trail_uv[:, n]
            pts_int = np.round(pts).astype(np.int32)
            px, py = pts_int[-1]
            if not (0 <= px < W and 0 <= py < H):
                continue
            col = tuple(int(c) for c in colors[n])
            cv2.polylines(bgr_canvas, [pts_int], False, col,
                          thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(bgr_canvas, (int(px), int(py)), 4, col,
                       -1, cv2.LINE_AA)
        frames.append(cv2.cvtColor(bgr_canvas, cv2.COLOR_BGR2RGB))

    return frames


# ---------- rendering ----------


def rainbow_colors(n: int, by: np.ndarray):
    """Map scalar array to rainbow colors (uint8 BGR for cv2)."""
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    norm = mcolors.Normalize(vmin=by.min(), vmax=by.max() + 1e-6)
    cmap = cm.get_cmap("rainbow")
    rgba = cmap(norm(by))
    rgb = (rgba[:, :3] * 255).astype(np.uint8)
    bgr = rgb[:, ::-1].copy()
    return bgr


# ---------- npz + rerun exports ----------


def export_npz_segments(segments, imgs, depths, out_dir: str):
    """Save one .npz per segment in mcap dataset-compatible format."""
    os.makedirs(out_dir, exist_ok=True)
    H, W = imgs[0].shape[:2]
    for si, seg in enumerate(segments):
        vf = seg["view_frames"]
        tracks = seg["tracks_uv_orig"]  # (V, N, 2) original pixels
        V, N, _ = tracks.shape
        traj_uvz = np.zeros((N, V, 3), dtype=np.float32)
        valid_per_frame = np.zeros((N, V), dtype=bool)
        for vi, f in enumerate(vf):
            u = tracks[vi, :, 0]
            v = tracks[vi, :, 1]
            ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
            vi_idx = np.clip(np.round(v).astype(np.int32), 0, H - 1)
            z = depths[f][vi_idx, ui]
            traj_uvz[:, vi, 0] = u
            traj_uvz[:, vi, 1] = v
            traj_uvz[:, vi, 2] = z
            valid_per_frame[:, vi] = (
                (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
            )
        valid_all = valid_per_frame.all(axis=1)
        keypoints = tracks[0].astype(np.float32)  # initial UV @ first view
        path = os.path.join(out_dir, f"seg_{si:03d}.npz")
        np.savez_compressed(
            path,
            traj_uvz=traj_uvz,
            keypoints=keypoints,
            query_frame_index=np.array([vf[0]], dtype=np.int32),
            segment_frame_indices=np.array(vf, dtype=np.int32),
            dense_query_count=np.array([N], dtype=np.int32),
            tracked_query_count=np.array([int(valid_all.sum())], dtype=np.int32),
            traj_valid_mask=valid_all,
        )
    print(f"Wrote {len(segments)} npz segments to {out_dir}")


def export_rrd(
    rrd_path: str, imgs, depths, intr_orig, extr_w2c, segments, fps: int,
    point_sub_stride: int = 4, depth_z_max: float = 5.0,
    log_rgb_keyframes_stride: int = 0,   # 0 = no RGB images at all
    pointcloud_mode: str = "static_ref",  # static_ref | per_view
    pc_target_wh=None,        # if set, resize RGB+depth+intr for the cloud
):
    """Write a single .rrd recording with 3D point cloud + per-view trajectories.

    Trajectory 3D positions come directly from Any4D's scene flow:
    `ref_pts3d + scene_flow` per view, transformed to GT world via static c2w.
    No GT-depth or post-hoc model-depth reprojection.
    """
    import rerun as rr

    os.makedirs(os.path.dirname(rrd_path) or ".", exist_ok=True)
    rr.init("any4d_mcap_trajectory", spawn=False)
    rr.save(rrd_path)

    H, W = imgs[0].shape[:2]
    c2w = np.linalg.inv(extr_w2c).astype(np.float32)
    R = c2w[:3, :3]
    t_cam = c2w[:3, 3]
    fx, fy = float(intr_orig[0, 0]), float(intr_orig[1, 1])
    cx, cy = float(intr_orig[0, 2]), float(intr_orig[1, 2])

    # Optionally resize RGB+depth+intrinsics for the point cloud (e.g. to
    # match the model's internal 518x294 — 1:1 pixel↔query alignment, smaller).
    if pc_target_wh is not None:
        tw, th = pc_target_wh
        imgs_pc = [cv2.resize(im, (tw, th), interpolation=cv2.INTER_LINEAR)
                   for im in imgs]
        depths_pc = [cv2.resize(d, (tw, th), interpolation=cv2.INTER_NEAREST)
                     for d in depths]
        intr_pc = resize_intrinsics(intr_orig, (W, H), pc_target_wh)
        H_pc, W_pc = th, tw
    else:
        imgs_pc = imgs
        depths_pc = depths
        intr_pc = intr_orig
        H_pc, W_pc = H, W
    fx_pc, fy_pc = float(intr_pc[0, 0]), float(intr_pc[1, 1])
    cx_pc, cy_pc = float(intr_pc[0, 2]), float(intr_pc[1, 2])

    # World is Z-up (MuJoCo convention), handed right.
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Camera in world (static extrinsics), pinhole uses OpenCV RDF locally.
    rr.log("/camera",
           rr.Transform3D(translation=t_cam, mat3x3=R, from_parent=False),
           static=True)
    rr.log("/camera/pinhole",
           rr.Pinhole(image_from_camera=intr_orig.astype(np.float32),
                      width=W, height=H,
                      camera_xyz=rr.ViewCoordinates.RDF),
           static=True)

    u_grid, v_grid = np.meshgrid(np.arange(W_pc), np.arange(H_pc))
    u_flat = u_grid.ravel().astype(np.float32)
    v_flat = v_grid.ravel().astype(np.float32)

    def unproject_frame(rgb, depth):
        z = depth.ravel()
        x = (u_flat - cx_pc) * z / fx_pc
        y = (v_flat - cy_pc) * z / fy_pc
        pts_cam = np.stack([x, y, z], axis=-1)
        pts_world = pts_cam @ R.T + t_cam
        colors = rgb.reshape(-1, 3)
        valid = (z > 0) & (z < depth_z_max)
        sub = np.where(valid)[0][::point_sub_stride]
        return pts_world[sub].astype(np.float32), colors[sub].astype(np.uint8)

    # Collect the set of view-frame timestamps we will tick on.
    view_frame_set = set()
    for seg in segments:
        for f in seg["view_frames"]:
            view_frame_set.add(int(f))
    view_frames_sorted = sorted(view_frame_set)

    # Point cloud.
    if pointcloud_mode == "static_ref":
        rr.reset_time()
        pts, cols = unproject_frame(imgs_pc[0], depths_pc[0])
        rr.log("/scene/pointcloud",
               rr.Points3D(positions=pts, colors=cols, radii=0.004),
               static=True)
    elif pointcloud_mode == "per_view":
        for f in view_frames_sorted:
            rr.set_time_seconds("time", f / fps)
            pts, cols = unproject_frame(imgs_pc[f], depths_pc[f])
            rr.log("/scene/pointcloud",
                   rr.Points3D(positions=pts, colors=cols, radii=0.004))
    else:
        raise ValueError(f"unknown pointcloud_mode: {pointcloud_mode}")

    # Optional RGB keyframes
    if log_rgb_keyframes_stride > 0:
        for f in range(0, len(imgs), log_rgb_keyframes_stride):
            rr.set_time_seconds("time", f / fps)
            rr.log("/camera/pinhole/rgb", rr.Image(imgs[f]))

    # 3D trajectories per segment, ticking on each view frame inside the segment.
    # Each segment uses its own entity path so neighboring segments don't clash.
    n_kept_total = 0
    n_dyn_total = 0
    for si, seg in enumerate(segments):
        vf = seg["view_frames"]
        tracks = seg["tracks_uv_orig"]
        dynamic = seg["dynamic_mask"]
        max_disp = seg["max_disp_px"]
        V, N, _ = tracks.shape

        # ref_pts3d + scene_flow is in the model's ref (= view 0 cam) frame.
        # Transform to GT world via the static camera's c2w.
        xyz_ref = seg["tracks_xyz_ref"]  # (V, N, 3)
        traj_world = (xyz_ref @ R.T + t_cam).astype(np.float32)
        valid_all = np.isfinite(traj_world).all(axis=(0, 2)) & (xyz_ref[:, :, 2] > 0).all(axis=0)

        colors_bgr = rainbow_colors(N, by=max_disp)
        colors_rgb = colors_bgr[:, ::-1]
        keep = np.where(dynamic & valid_all)[0]
        n_dyn_total += int(dynamic.sum())
        n_kept_total += int(keep.size)

        path = f"/scene/trajectories/seg_{si:02d}"
        # Tick 1: segment starts — show just the starting dots (no line yet).
        rr.set_time_seconds("time", vf[0] / fps)
        if keep.size > 0:
            rr.log(
                path,
                rr.Points3D(positions=traj_world[0, keep],
                            colors=colors_rgb[keep].astype(np.uint8),
                            radii=0.006),
            )
        # Grow the trail at each subsequent view frame.
        for vi in range(1, V):
            rr.set_time_seconds("time", vf[vi] / fps)
            if keep.size == 0:
                continue
            strips = [traj_world[:vi + 1, n, :] for n in keep]
            rr.log(
                path,
                rr.LineStrips3D(strips=strips,
                                colors=colors_rgb[keep].astype(np.uint8),
                                radii=0.003),
            )
    rr.disconnect()
    print(f"Wrote {rrd_path} ({os.path.getsize(rrd_path)/1024/1024:.1f} MB)")
    print(f"  trajectories: {n_kept_total}/{n_dyn_total} dynamic logged "
          f"(rest dropped on validity)")


# ---------- viewer export ----------


VIEWER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Any4D trajectory viewer</title>
<style>
  html, body { margin: 0; padding: 0; background: #101010; color: #ddd;
    font-family: -apple-system, Segoe UI, sans-serif; }
  .wrap { display: flex; gap: 18px; padding: 18px; align-items: flex-start;
          flex-wrap: wrap; }
  .viewer { position: relative; background: #000; max-width: 1280px; }
  video { display: block; width: 100%; height: auto; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%;
           pointer-events: none; }
  .controls { flex: 0 0 300px; font-size: 13px; line-height: 1.4; }
  .controls h1 { font-size: 16px; margin: 0 0 10px; }
  .row { margin: 10px 0; }
  .row label { display: block; opacity: 0.8; font-size: 12px;
               margin-bottom: 4px; }
  input[type=range] { width: 100%; }
  .stats { font-family: ui-monospace, monospace; font-size: 12px;
           background: #1c1c1c; padding: 8px; border-radius: 4px;
           margin-top: 10px; white-space: pre-wrap; word-break: break-word; }
  .stats.err { color: #f88; background: #3a1a1a; }
  .seg-strip { display: flex; flex-wrap: wrap; gap: 2px; margin-top: 6px; }
  .seg-strip div { width: 18px; height: 18px; font-size: 10px; line-height: 18px;
                   text-align: center; border-radius: 2px; color: #000;
                   cursor: pointer; user-select: none; }
  .kbd { background: #333; padding: 1px 5px; border-radius: 3px; font-size: 11px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="viewer">
    <video id="video" controls playsinline muted></video>
    <canvas id="canvas"></canvas>
  </div>
  <div class="controls">
    <h1>Any4D trajectory viewer</h1>
    <div class="row">
      <label>Trail length: <span id="trail-val">60</span> frames</label>
      <input type="range" id="trail" min="1" max="120" value="60">
    </div>
    <div class="row">
      <label>Dynamic dot radius: <span id="dot-val">4</span></label>
      <input type="range" id="dot-radius" min="1" max="10" value="4">
    </div>
    <div class="row">
      <label>Static dot radius: <span id="sdot-val">2</span></label>
      <input type="range" id="sdot-radius" min="0" max="6" value="2">
    </div>
    <div class="row">
      <label>Line width: <span id="lw-val">2</span></label>
      <input type="range" id="lw" min="1" max="6" value="2">
    </div>
    <div class="row">
      <label><input type="checkbox" id="show-static" checked> Show static points</label>
      <label><input type="checkbox" id="show-dynamic" checked> Show dynamic trails</label>
      <label><input type="checkbox" id="show-endpoints" checked> Show endpoint dots</label>
    </div>
    <div class="row">
      <label>Playback speed</label>
      <select id="speed">
        <option value="0.125">0.125x</option>
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
      </select>
    </div>
    <div class="stats" id="stats">Loading tracks.json ...</div>
    <div class="row">
      <label>Segments (click to seek)</label>
      <div class="seg-strip" id="seg-strip"></div>
    </div>
    <div class="row" style="opacity:0.6; font-size:11px">
      keys: <span class="kbd">Space</span> play/pause ·
      <span class="kbd">&larr;</span>/<span class="kbd">&rarr;</span> step 1 frame
    </div>
  </div>
</div>

<script>
(function () {
  var video = document.getElementById('video');
  var canvas = document.getElementById('canvas');
  var ctx = canvas.getContext('2d');
  var statsEl = document.getElementById('stats');
  function $(id) { return document.getElementById(id); }
  function setStatus(msg, isErr) {
    statsEl.textContent = msg;
    statsEl.classList.toggle('err', !!isErr);
  }

  var data = null;
  var frameToSeg = null;

  function init() {
    setStatus('Fetching tracks.json ...');
    fetch('tracks.json', { cache: 'no-store' })
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status + ' loading tracks.json');
        return r.json();
      })
      .then(onData)
      .catch(function (e) { setStatus('ERROR: ' + e.message, true); console.error(e); });
  }

  function onData(d) {
    data = d;
    canvas.width = d.width;
    canvas.height = d.height;
    video.src = d.rgb_url || 'rgb.mp4';

    frameToSeg = new Int32Array(d.n_frames);
    for (var i = 0; i < d.n_frames; i++) frameToSeg[i] = -1;
    for (var si = 0; si < d.segments.length; si++) {
      var vf = d.segments[si].view_frames;
      var s = vf[0], e = vf[vf.length - 1];
      for (var t = s; t <= e; t++) frameToSeg[t] = si;
    }

    buildSegStrip();
    wireControls();
    setStatus('Ready. Video loading ...');
    scheduleRender();
  }

  function buildSegStrip() {
    var strip = $('seg-strip');
    strip.innerHTML = '';
    for (var si = 0; si < data.segments.length; si++) {
      (function (si) {
        var seg = data.segments[si];
        var vf = seg.view_frames;
        var ratio = seg.n_dynamic / Math.max(seg.n_total, 1);
        var hue = Math.round(120 * (1 - ratio));
        var d = document.createElement('div');
        d.style.background = 'hsl(' + hue + ', 70%, 55%)';
        d.textContent = (si + 1);
        d.title = 'Seg ' + (si + 1) + ': frames ' + vf[0] + '-' + vf[vf.length - 1] +
                  '  dyn=' + seg.n_dynamic + '/' + seg.n_total +
                  '  max=' + seg.max_disp_px_max.toFixed(0) + 'px';
        d.onclick = function () { video.currentTime = vf[0] / data.fps; };
        strip.appendChild(d);
      })(si);
    }
  }

  function wireControls() {
    var sliderMap = { 'trail': 'trail-val', 'dot-radius': 'dot-val',
                      'sdot-radius': 'sdot-val', 'lw': 'lw-val' };
    Object.keys(sliderMap).forEach(function (id) {
      $(id).addEventListener('input', function (e) {
        $(sliderMap[id]).textContent = e.target.value;
        scheduleRender();
      });
    });
    ['show-static', 'show-dynamic', 'show-endpoints'].forEach(function (id) {
      $(id).addEventListener('change', scheduleRender);
    });
    $('speed').addEventListener('change', function (e) {
      video.playbackRate = parseFloat(e.target.value);
    });

    video.addEventListener('timeupdate', scheduleRender);
    video.addEventListener('seeked', scheduleRender);
    video.addEventListener('play', startLoop);
    video.addEventListener('pause', stopLoop);
    video.addEventListener('loadedmetadata', scheduleRender);
    video.addEventListener('error', function () {
      setStatus('Video failed to load (rgb.mp4)', true);
    });

    document.addEventListener('keydown', function (e) {
      var tag = e.target && e.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.code === 'Space') {
        e.preventDefault();
        if (video.paused) video.play(); else video.pause();
      } else if (e.code === 'ArrowLeft') {
        video.currentTime = Math.max(0, video.currentTime - 1 / data.fps);
      } else if (e.code === 'ArrowRight') {
        video.currentTime = Math.min(video.duration || 1e9,
                                      video.currentTime + 1 / data.fps);
      }
    });
  }

  var animHandle = null;
  function startLoop() {
    if (animHandle) return;
    var step = function () {
      if (video.paused) { animHandle = null; return; }
      render();
      animHandle = requestAnimationFrame(step);
    };
    animHandle = requestAnimationFrame(step);
  }
  function stopLoop() {
    if (animHandle) cancelAnimationFrame(animHandle);
    animHandle = null;
  }

  var renderPending = false;
  function scheduleRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(function () { renderPending = false; render(); });
  }

  function uvAt(seg, t) {
    var vf = seg.view_frames;
    var tracks = seg.tracks_uv;
    var N = tracks[0].length;
    if (t <= vf[0]) return tracks[0];
    if (t >= vf[vf.length - 1]) return tracks[tracks.length - 1];
    var idx = 0;
    for (var i = 0; i < vf.length - 1; i++) {
      if (vf[i] <= t && t < vf[i + 1]) { idx = i; break; }
    }
    var a = (t - vf[idx]) / (vf[idx + 1] - vf[idx]);
    var A = tracks[idx], B = tracks[idx + 1];
    var out = new Array(N);
    for (var n = 0; n < N; n++) {
      out[n] = [A[n][0] * (1 - a) + B[n][0] * a,
                A[n][1] * (1 - a) + B[n][1] * a];
    }
    return out;
  }

  function render() {
    if (!data) return;
    var t = Math.max(0, Math.min(data.n_frames - 1,
      Math.round(video.currentTime * data.fps)));
    var segIdx = frameToSeg[t];
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (segIdx < 0) { updateStats(t, -1); return; }

    var seg = data.segments[segIdx];
    var dynamic = seg.dynamic_mask;
    var colors = seg.colors_rgb;
    var N = dynamic.length;
    var trailLen = parseInt($('trail').value, 10);
    var dotR = parseFloat($('dot-radius').value);
    var sdotR = parseFloat($('sdot-radius').value);
    var lw = parseFloat($('lw').value);
    var showStatic = $('show-static').checked;
    var showDyn = $('show-dynamic').checked;
    var showEnd = $('show-endpoints').checked;

    var uv = uvAt(seg, t);

    if (showStatic && sdotR > 0) {
      ctx.fillStyle = 'rgb(160,160,160)';
      for (var n = 0; n < N; n++) {
        if (dynamic[n]) continue;
        ctx.beginPath();
        ctx.arc(uv[n][0], uv[n][1], sdotR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (showDyn) {
      var vf = seg.view_frames;
      var trailStart = Math.max(vf[0], t - trailLen);
      var trail = [];
      for (var tt = trailStart; tt <= t; tt++) trail.push(uvAt(seg, tt));
      ctx.lineWidth = lw;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (var n2 = 0; n2 < N; n2++) {
        if (!dynamic[n2]) continue;
        var c = colors[n2];
        var col = 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
        ctx.strokeStyle = col;
        ctx.beginPath();
        ctx.moveTo(trail[0][n2][0], trail[0][n2][1]);
        for (var i = 1; i < trail.length; i++) {
          ctx.lineTo(trail[i][n2][0], trail[i][n2][1]);
        }
        ctx.stroke();
        if (showEnd) {
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(uv[n2][0], uv[n2][1], dotR, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    updateStats(t, segIdx);
  }

  function updateStats(t, segIdx) {
    var lines = ['frame ' + t + '/' + (data.n_frames - 1) +
                 '  (' + (t / data.fps).toFixed(2) + 's)'];
    if (segIdx >= 0) {
      var s = data.segments[segIdx];
      var vf = s.view_frames;
      lines.push('segment ' + (segIdx + 1) + '/' + data.segments.length);
      lines.push('views: [' + vf.join(', ') + ']');
      lines.push('dynamic/total: ' + s.n_dynamic + '/' + s.n_total);
      lines.push('max disp: ' + s.max_disp_px_max.toFixed(1) + ' px');
    }
    setStatus(lines.join('\n'), false);
  }

  // Kick off; also catch any runtime error that escapes.
  window.addEventListener('error', function (e) {
    setStatus('JS ERROR: ' + (e.message || e.error || 'unknown'), true);
  });
  try { init(); }
  catch (e) { setStatus('INIT ERROR: ' + e.message, true); console.error(e); }
})();
</script>
</body>
</html>
"""


def export_viewer(
    imgs: list, segments: list, out_dir: str, fps: int,
    motion_threshold_px: float, static_color_bgr,
):
    """Write rgb.mp4 + tracks.json + viewer.html to out_dir for browser viewing."""
    import json
    os.makedirs(out_dir, exist_ok=True)
    H, W = imgs[0].shape[:2]

    # 1) Plain RGB video
    rgb_path = os.path.join(out_dir, "rgb.mp4")
    print(f"Writing {rgb_path} ({len(imgs)} frames @ {fps} fps)")
    with imageio.get_writer(rgb_path, fps=fps, codec="libx264",
                            quality=8, macro_block_size=1) as w:
        for f in imgs:
            w.append_data(f)

    # 2) tracks.json
    segs_json = []
    for seg in segments:
        dynamic = seg["dynamic_mask"]
        max_disp = seg["max_disp_px"].astype(np.float32)
        colors_bgr = rainbow_colors(len(dynamic), by=max_disp)
        colors_bgr[~dynamic] = np.asarray(static_color_bgr, dtype=np.uint8)
        colors_rgb = colors_bgr[:, ::-1]  # BGR → RGB
        segs_json.append({
            "view_frames": [int(f) for f in seg["view_frames"]],
            "tracks_uv": np.round(seg["tracks_uv_orig"], 2).tolist(),
            "dynamic_mask": [bool(x) for x in dynamic],
            "max_disp_px": [float(round(x, 2)) for x in max_disp],
            "max_disp_px_max": float(round(max_disp.max(), 2)),
            "n_dynamic": int(dynamic.sum()),
            "n_total": int(dynamic.size),
            "colors_rgb": colors_rgb.tolist(),
        })
    data = {
        "rgb_url": "rgb.mp4",
        "width": int(W),
        "height": int(H),
        "fps": int(fps),
        "n_frames": int(len(imgs)),
        "motion_threshold_px": float(motion_threshold_px),
        "segments": segs_json,
    }
    tracks_path = os.path.join(out_dir, "tracks.json")
    with open(tracks_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    json_mb = os.path.getsize(tracks_path) / 1024 / 1024
    print(f"Writing {tracks_path} ({json_mb:.1f} MB)")

    # 3) viewer.html
    html_path = os.path.join(out_dir, "viewer.html")
    with open(html_path, "w") as f:
        f.write(VIEWER_HTML)
    print(f"Writing {html_path}")
    print(f"\nOpen  file://{os.path.abspath(html_path)}  in a browser.")


# ---------- main ----------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True)
    ap.add_argument("--camera", type=str, default="env0_cam")
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int, default=250,
                    help="inclusive last frame of the episode")
    ap.add_argument("--views_per_segment", type=int, default=7,
                    help="Views per segment (includes the reference view).")
    ap.add_argument("--view_stride", type=int, default=4,
                    help="Frame interval between adjacent views in a segment.")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/any4d_4v_combined.pth")
    ap.add_argument("--out", type=str, default=None,
                    help="Output mp4 path (baked overlay). Omit if using --export_viewer_dir.")
    ap.add_argument("--export_viewer_dir", type=str, default=None,
                    help="Write rgb.mp4 + tracks.json + viewer.html to this dir "
                         "for interactive browser viewing.")
    ap.add_argument("--export_npz_dir", type=str, default=None,
                    help="Write per-segment .npz files (dataset-compatible) to this dir.")
    ap.add_argument("--export_rrd", type=str, default=None,
                    help="Write a Rerun .rrd recording (3D point cloud + trajectories) "
                         "to this path. Open with `rerun --serve-web <path>`.")
    ap.add_argument("--pointcloud_mode", choices=["static_ref", "per_view"],
                    default="static_ref",
                    help="static_ref = single frame-0 cloud; per_view = log a fresh "
                         "cloud at each view-frame tick (animates with time cursor).")
    ap.add_argument("--pc_sub_stride", type=int, default=4,
                    help="Pixel subsampling stride for the point cloud "
                         "(per axis). Higher = fewer points = smaller .rrd.")
    ap.add_argument("--pc_depth_max", type=float, default=5.0,
                    help="Drop point cloud points farther than this many meters.")
    ap.add_argument("--pc_match_model_res", action="store_true",
                    help="Resize RGB+depth+intrinsics to model's internal "
                         "resolution (518x294) for the point cloud, so points "
                         "and trajectories are 1:1 pixel-aligned.")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--query_stride_px", type=int, default=8)
    ap.add_argument("--trail_len", type=int, default=60,
                    help="trail length in *output* frames (not nodes)")
    ap.add_argument("--motion_threshold_px", type=float, default=30.0,
                    help="UV (pixel) displacement threshold for dynamic classification. "
                         "Measured in original-image pixels.")
    ap.add_argument("--per_seg_flow_gate_m", type=float, default=0.01,
                    help="Per-segment scene-flow magnitude gate (meters). "
                         "Points whose single-segment flow is below this are held "
                         "fixed (no drift) through that segment — suppresses "
                         "chain noise accumulation for static background.")
    ap.add_argument("--motion_threshold_m", type=float, default=None,
                    help="Optional 3D displacement gate (meters). If set, point must "
                         "exceed both this AND motion_threshold_px to be dynamic.")
    ap.add_argument("--static_alpha", type=float, default=0.35,
                    help="opacity of gray static dots.")
    ap.add_argument("--static_color_bgr", type=int, nargs=3, default=[128, 128, 128])
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_root = Path(args.dataset_root)

    frame_indices = list(range(args.start_frame, args.end_frame + 1))
    print(f"Loading {len(frame_indices)} frames from {args.camera}...")

    # ---- Load data ----
    imgs, depths, intr_orig, extr_w2c = load_dataset_frames(dataset_root, args.camera, frame_indices)
    H0, W0 = imgs[0].shape[:2]
    target_wh = choose_target_wh(W0, H0)
    print(f"Source {W0}x{H0} → target {target_wh[0]}x{target_wh[1]}")

    # ---- Build model ----
    model, norm_type = build_model(args.checkpoint, device)

    # ---- Per-window tracking ----
    segments = per_window_tracking(
        model, imgs, depths, intr_orig, target_wh, norm_type,
        views_per_segment=args.views_per_segment,
        view_stride=args.view_stride,
        query_stride_px=args.query_stride_px,
        device=device, use_amp=not args.no_amp,
        per_seg_flow_gate_m=args.per_seg_flow_gate_m,
        motion_threshold_px=args.motion_threshold_px,
    )
    total_dyn = sum(int(s["dynamic_mask"].sum()) for s in segments)
    total_pts = sum(s["dynamic_mask"].size for s in segments)
    print(f"segments: {len(segments)}  total query pts: {total_pts}  "
          f"total dynamic: {total_dyn}")

    # ---- Output ----
    if args.export_npz_dir:
        export_npz_segments(segments, imgs, depths, args.export_npz_dir)

    if args.export_rrd:
        print("Writing rerun .rrd (this may take a moment for pointclouds)...")
        export_rrd(
            args.export_rrd, imgs, depths, intr_orig, extr_w2c, segments,
            fps=args.fps,
            pointcloud_mode=args.pointcloud_mode,
            point_sub_stride=args.pc_sub_stride,
            depth_z_max=args.pc_depth_max,
            pc_target_wh=target_wh if args.pc_match_model_res else None,
        )

    if args.export_viewer_dir:
        export_viewer(
            imgs, segments,
            out_dir=args.export_viewer_dir,
            fps=args.fps,
            motion_threshold_px=args.motion_threshold_px,
            static_color_bgr=args.static_color_bgr,
        )

    if args.out:
        print("Rendering baked-overlay frames...")
        frames = render_per_window_frames(
            imgs, segments,
            static_color_bgr=args.static_color_bgr,
            static_alpha=args.static_alpha,
            trail_len=args.trail_len,
        )
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        print(f"Writing {args.out} ({len(frames)} frames @ {args.fps} fps)")
        with imageio.get_writer(args.out, fps=args.fps, codec="libx264",
                                quality=8, macro_block_size=1) as w:
            for f in frames:
                w.append_data(f)

    if not any([args.out, args.export_viewer_dir, args.export_npz_dir,
                args.export_rrd]):
        print("No output flag given; nothing written.")
    print("Done.")


if __name__ == "__main__":
    main()
