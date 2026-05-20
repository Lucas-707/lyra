# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Interactive viser-based anchor trajectory builder.

Usage:
    python scripts/build_custom_traj_viser.py ./assets/scenes/<scene_name> [flags]

The scene directory must contain `input.png`. The script writes `camera.npz`
to the same directory, in the format consumed by lyra2_custom_traj_inference.py.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

# Make the repo root importable so `from lyra_2._src...` works when this
# script is invoked directly (python scripts/build_custom_traj_viser.py).
# The existing inference scripts run via `python -m`, which doesn't apply
# here.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np


# Coordinate convention: viser and Lyra both use OpenCV cameras
# (+X right, +Y down, +Z forward). Confirmed by viser source — see
# CameraHandle.wxyz.setter in viser/_viser.py: "We're following OpenCV
# conventions: look_direction is +Z, up_direction is -Y, right_direction is +X."
# Lyra's inference pipeline uses the same convention: standard image-frame K
# (v increases down), depth>0 along +Z, w2c maps world->cam with OpenCV axes.
#
# The two frames are identical, so the bridge from a viser client c2w to a
# Lyra w2c is just the matrix inverse — no axis flip, no reflection.
# We still call set_up_direction("-y") in run_viser_app so navigation gravity
# matches OpenCV's +Y down (scene "up" = world -Y).


def _wxyz_to_R(wxyz: np.ndarray) -> np.ndarray:
    """Convert (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    w, x, y, z = wxyz
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z),     s * (x * y - z * w),     s * (x * z + y * w)],
        [    s * (x * y + z * w), 1 - s * (x * x + z * z),     s * (y * z - x * w)],
        [    s * (x * z - y * w),     s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ], dtype=np.float64)


def viser_camera_to_lyra_w2c(position: np.ndarray, wxyz: np.ndarray) -> np.ndarray:
    """Convert a viser client camera (position, wxyz) to a Lyra w2c (4,4).

    Args:
        position: shape (3,), viser camera origin in world coords.
        wxyz: shape (4,), viser camera orientation as (w, x, y, z) quaternion.

    Returns:
        np.ndarray of shape (4, 4), Lyra-convention world-to-camera matrix.
        Identity input yields identity output.
    """
    R = _wxyz_to_R(np.asarray(wxyz, dtype=np.float64))
    t = np.asarray(position, dtype=np.float64).reshape(3)
    C = np.eye(4)
    C[:3, :3] = R
    C[:3, 3] = t
    return np.linalg.inv(C)


from typing import List, Sequence

from scipy.spatial.transform import Rotation as _Rot
from scipy.spatial.transform import Slerp as _Slerp


def interpolate_trajectory(
    anchors_w2c: Sequence[np.ndarray],
    intervals: Sequence[int],
    K: np.ndarray,
    rot_mode: str = "slerp",
    pos_mode: str = "cubic",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-segment interpolation between anchor w2cs.

    Each segment is interpolated independently from only its two endpoint
    anchors — neighboring segments never influence each other. This avoids
    the over/undershoot a global spline would introduce when anchors change
    direction sharply (the original motivation for going per-segment).

    Interval semantics: total N = sum(intervals) + 1. Each ``intervals[i]``
    is the count of frames in segment i that includes anchor i and excludes
    anchor i+1; the final frame (= last anchor) is appended so anchor n-1
    lands at index N-1.

    Args:
        anchors_w2c: list of (4,4) np.ndarray, length n >= 2.
        intervals:   list of int, length n-1, each >= 1.
        K:           (3,3) np.ndarray; repeated to every output frame.
        rot_mode:    "slerp" or "squad". Per-segment, both reduce to slerp
                     (only two endpoints), so the flag is effectively a
                     compatibility no-op kept for the existing CLI.
        pos_mode:    "linear" or "cubic". Per-segment with two endpoints
                     also collapses to linear; flag kept for compatibility.

    Returns:
        w2cs: (N, 4, 4) float32
        Ks:   (N, 3, 3) float32
    """
    if len(anchors_w2c) < 2:
        raise ValueError("Need at least 2 anchors.")
    if len(intervals) != len(anchors_w2c) - 1:
        raise ValueError(
            f"intervals length ({len(intervals)}) must equal "
            f"len(anchors)-1 ({len(anchors_w2c) - 1})."
        )
    if any(k < 1 for k in intervals):
        raise ValueError("Every interval must be >= 1.")
    if rot_mode not in ("slerp", "squad"):
        raise ValueError(f"Unknown rot_mode: {rot_mode}")
    if pos_mode not in ("linear", "cubic"):
        raise ValueError(f"Unknown pos_mode: {pos_mode}")

    n = len(anchors_w2c)
    intervals = list(intervals)
    total = sum(intervals) + 1

    w2cs = np.zeros((total, 4, 4), dtype=np.float32)
    write_idx = 0

    for i in range(n - 1):
        k = intervals[i]
        local_knots = np.array([0.0, float(k)], dtype=np.float64)
        local_samples = np.arange(k + 1, dtype=np.float64)

        R_a = anchors_w2c[i][:3, :3]
        R_b = anchors_w2c[i + 1][:3, :3]
        # Camera centers in world: C = -R_w2c^T @ t_w2c. We must interpolate
        # C in world space, not the w2c translation column — lerping the w2c
        # translation while slerping R makes the world camera *move* during
        # an in-place rotation (since t_w2c = -R_w2c @ C changes with R).
        C_a = -R_a.T @ anchors_w2c[i][:3, 3]
        C_b = -R_b.T @ anchors_w2c[i + 1][:3, 3]
        Rs_pair = _Rot.from_matrix(np.stack([R_a, R_b], axis=0))
        Cs_pair = np.stack([C_a, C_b], axis=0)

        # Slerp between the two endpoint rotations — segment-local only.
        R_seg = _Slerp(local_knots, Rs_pair)(local_samples).as_matrix()
        # Linear interp of camera world position, then rebuild w2c translation.
        C_seg = np.stack(
            [np.interp(local_samples, local_knots, Cs_pair[:, ax]) for ax in range(3)],
            axis=1,
        )
        # t_w2c[k] = -R_seg[k] @ C_seg[k]
        t_seg = -np.einsum("kij,kj->ki", R_seg, C_seg)

        # First segment writes all k+1 frames; later segments skip their
        # first frame (= last frame of the previous segment).
        if i == 0:
            sl = slice(write_idx, write_idx + k + 1)
            w2cs[sl, :3, :3] = R_seg.astype(np.float32)
            w2cs[sl, :3, 3] = t_seg.astype(np.float32)
            w2cs[sl, 3, 3] = 1.0
            write_idx += k + 1
        else:
            sl = slice(write_idx, write_idx + k)
            w2cs[sl, :3, :3] = R_seg[1:].astype(np.float32)
            w2cs[sl, :3, 3] = t_seg[1:].astype(np.float32)
            w2cs[sl, 3, 3] = 1.0
            write_idx += k

    assert write_idx == total

    Ks = np.broadcast_to(K.astype(np.float32), (total, 3, 3)).copy()
    return w2cs, Ks


def _unproject_to_points(
    rgb_chw01: "torch.Tensor",
    depth_hw: "torch.Tensor",
    mask_hw: "torch.Tensor",
    K_33: "torch.Tensor",
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Lyra-frame point cloud from a depth map.

    Args:
        rgb_chw01: (1, 3, H, W) float in [0, 1], same device as depth.
        depth_hw:  (H, W) float, Lyra-scale depth (large for invalid).
        mask_hw:   (H, W) float in {0, 1}; True/1 means valid.
        K_33:      (3, 3) intrinsics in pixel units at (H, W).
        max_points: cap on the number of points returned (random subsample).

    Returns:
        points_xyz: (N, 3) float32, in Lyra camera frame (+X right, +Y up, +Z forward).
        points_rgb: (N, 3) uint8.
    """
    import torch

    H, W = depth_hw.shape
    device = depth_hw.device
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )
    pix = torch.stack([xx.float(), yy.float(), torch.ones_like(xx, dtype=torch.float32)], dim=-1)  # (H,W,3)
    K_inv = torch.linalg.inv(K_33.to(dtype=torch.float32))
    rays = pix @ K_inv.T  # (H, W, 3)
    pts = rays * depth_hw.unsqueeze(-1).to(dtype=torch.float32)  # (H, W, 3)

    valid = mask_hw > 0.5
    pts = pts[valid]  # (M, 3)
    rgb = (rgb_chw01[0].permute(1, 2, 0) * 255.0).clamp(0, 255).to(dtype=torch.uint8)  # (H, W, 3)
    cols = rgb[valid]  # (M, 3)

    M = pts.shape[0]
    if M > max_points:
        idx = torch.randperm(M, device=device)[:max_points]
        pts = pts[idx]
        cols = cols[idx]

    return pts.detach().cpu().numpy().astype(np.float32), cols.detach().cpu().numpy()


def _try_load_da3_cache(cache_path, input_png, target_hw, use_moge_scale):
    """Return (image_chw01, depth_hw, mask_hw, K_33) numpy arrays if a valid
    cache exists, else None. The cache is invalidated when target_hw,
    use_moge_scale, or input.png's (mtime, size) change.
    """
    if not os.path.isfile(cache_path):
        return None
    try:
        c = np.load(cache_path)
        stat = os.stat(input_png)
        if (int(c["target_h"]) != target_hw[0]
            or int(c["target_w"]) != target_hw[1]
            or bool(c["use_moge_scale"]) != bool(use_moge_scale)
            or float(c["input_mtime"]) != stat.st_mtime
            or int(c["input_size"]) != stat.st_size):
            return None
        return c["image_chw01"], c["depth_hw"], c["mask_hw"], c["K_33"]
    except Exception as e:
        print(f"[depth] Cache at {cache_path} unreadable ({e}); recomputing.")
        return None


def prepare_scene(args, input_png: str, target_hw: tuple[int, int]):
    """Run DA3 (+ optional MoGe) on input.png, return point cloud + K + (H, W).

    Caches the DA3/MoGe output to <scene_dir>/da3_cache.npz so subsequent
    runs on the same scene skip the heavy model load. Cache is invalidated
    when resolution, --use_moge_scale, or input.png (mtime + size) change,
    or when --recompute_depth is passed.

    Returns:
        points_xyz: (N, 3) float32 in Lyra camera frame.
        points_rgb: (N, 3) uint8.
        K_33:       (3, 3) float32 intrinsics in pixel units at target_hw.
        target_hw:  the (H, W) used.
    """
    import gc

    import cv2
    import torch

    target_h, target_w = target_hw
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_path = os.path.join(os.path.dirname(os.path.abspath(input_png)), "da3_cache.npz")
    cached = None
    if not args.recompute_depth:
        cached = _try_load_da3_cache(cache_path, input_png, target_hw, args.use_moge_scale)

    if cached is not None:
        print(f"[depth] Loaded DA3 cache: {cache_path}")
        image_chw01_np, depth_np, mask_np, K_np = cached
        image_chw01 = torch.from_numpy(image_chw01_np).to(device)
        depth_hw = torch.from_numpy(depth_np).to(device)
        mask_hw = torch.from_numpy(mask_np).to(device)
        K_33 = torch.from_numpy(K_np).to(device)
    else:
        from lyra_2._src.inference.depth_utils import load_da3_model, load_moge_model, moge_infer_depth_intrinsics
        from lyra_2._src.inference.lyra2_zoomgs_inference import _da3_infer_depth_intrinsics_single

        bgr = cv2.imread(input_png)
        if bgr is None:
            raise RuntimeError(f"cv2.imread returned None for {input_png}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_t = torch.from_numpy(rgb)

        print(f"[depth] Loading DA3: {args.da3_model_name}")
        da3_model = load_da3_model(
            da3_model_name=args.da3_model_name,
            da3_model_path_custom=args.da3_model_path_custom,
            device=device,
        )
        da3_model.eval()

        image_chw01, depth_hw, K_33, mask_hw = _da3_infer_depth_intrinsics_single(
            da3_model=da3_model,
            img_rgb_uint8=rgb_t,
            target_hw=(target_h, target_w),
        )
        image_chw01 = image_chw01.to(device)
        depth_hw = depth_hw.to(device)
        mask_hw = mask_hw.to(device)
        K_33 = K_33.to(device)

        if args.use_moge_scale:
            print("[depth] Aligning DA3 depth to MoGe scale...")
            moge_model = load_moge_model(device)
            moge_model.eval()
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                _, moge_depth_hw, _, moge_mask_hw = moge_infer_depth_intrinsics(
                    moge_model,
                    rgb_t,
                    depth_pred_hw=(target_h, target_w),
                    target_hw=(target_h, target_w),
                )

            da3_d = depth_hw.to(moge_depth_hw.device)
            da3_m = mask_hw.to(moge_mask_hw.device)
            valid_mask = (da3_m > 0.5) & (moge_mask_hw > 0.5)
            if valid_mask.sum() > 10:
                d_da3_vals = da3_d[valid_mask]
                d_moge_vals = moge_depth_hw[valid_mask]
                inv_da3 = 1.0 / (d_da3_vals + 1e-6)
                inv_moge = 1.0 / (d_moge_vals + 1e-6)
                numerator = (inv_da3 * inv_moge).sum()
                denominator = (inv_da3 * inv_da3).sum()
                if denominator > 1e-8:
                    scale = numerator / denominator
                    print(f"[depth] Global inverse-depth scale factor: {scale.item():.4f}")
                    if scale > 1e-6:
                        depth_hw = depth_hw / scale.to(depth_hw.device)
                    else:
                        print(f"[depth] Scale too small ({scale.item()}), skipping alignment.")
                else:
                    print("[depth] Denominator too small for LS scale alignment.")
            else:
                print("[depth] Not enough overlapping valid pixels for scale alignment.")
            moge_model.cpu()
            del moge_model, moge_depth_hw, moge_mask_hw, da3_d, da3_m
            torch.cuda.empty_cache()
            gc.collect()

        # Save cache before freeing DA3 weights.
        stat = os.stat(input_png)
        np.savez(
            cache_path,
            image_chw01=image_chw01.detach().cpu().numpy().astype(np.float32),
            depth_hw=depth_hw.detach().cpu().numpy().astype(np.float32),
            mask_hw=mask_hw.detach().cpu().numpy().astype(np.float32),
            K_33=K_33.detach().cpu().numpy().astype(np.float32),
            target_h=int(target_h),
            target_w=int(target_w),
            use_moge_scale=bool(args.use_moge_scale),
            input_mtime=float(stat.st_mtime),
            input_size=int(stat.st_size),
        )
        print(f"[depth] Saved cache: {cache_path}")

        da3_model.cpu()
        del da3_model
        torch.cuda.empty_cache()
        gc.collect()

    points_xyz, points_rgb = _unproject_to_points(
        rgb_chw01=image_chw01,
        depth_hw=depth_hw,
        mask_hw=mask_hw,
        K_33=K_33,
        max_points=args.max_points,
    )
    K_np = K_33.detach().cpu().numpy().astype(np.float32)

    print(f"[depth] Point cloud: {points_xyz.shape[0]} points (cap {args.max_points})")
    return points_xyz, points_rgb, K_np, (target_h, target_w)


def run_viser_app(
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
    K_33: np.ndarray,
    target_hw: tuple[int, int],
    output_npz: str,
    args,
) -> None:
    """Launch the viser server and block forever; saves on user action."""
    import time

    import viser

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    if args.share:
        server.request_share_url()

    # Match nav gravity to OpenCV: scene "up" is world -Y. Viser's default is
    # +Z up; -y matches the convention both Lyra and viser cameras use.
    server.scene.set_up_direction("-y")

    # Lyra and viser cameras are both OpenCV-convention, so the point cloud
    # goes into the viser world directly — no axis flip.
    server.scene.add_point_cloud(
        name="/scene_points",
        points=points_xyz,
        colors=points_rgb,
        point_size=0.01,
    )

    # GUI panel
    status = server.gui.add_text("Status", initial_value="Waiting for client...", disabled=True)
    save_dest = server.gui.add_text("Save destination", initial_value=output_npz, disabled=True)

    # In-memory state:
    # anchors[0] is the fixed identity anchor.
    # anchors[i] for i>=1 is a recorded (position, wxyz) tuple.
    anchors: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
    ]
    # Per-anchor GUI handles to remove on refresh.
    anchor_row_handles: list[list] = [[]]      # index-aligned with anchors
    frustum_handles: list = [None]              # frustum scene-object per anchor
    interval_widgets: list = []                 # number inputs, length n-1
    # If set to k, the next recorded pose is inserted at index k+1 (instead of
    # appended). Reset to None after each insertion.
    insert_state: dict = {"after_idx": None}

    anchors_folder = server.gui.add_folder("Anchors")
    intervals_folder = server.gui.add_folder("Intervals (frames per segment)")

    target_h, target_w = target_hw

    def _add_frustum(idx: int, position: np.ndarray, wxyz: np.ndarray) -> None:
        """Add a small camera frustum at the anchor's viser-world pose."""
        if frustum_handles[idx] is not None:
            frustum_handles[idx].remove()
        fy = float(K_33[1, 1])
        fov_y = 2.0 * float(np.arctan2(target_h / 2.0, fy))
        aspect = target_w / target_h
        color = (50, 230, 100) if idx == 0 else (230, 150, 30)
        h = server.scene.add_camera_frustum(
            name=f"/anchors/{idx}",
            fov=fov_y,
            aspect=aspect,
            scale=0.15,
            wxyz=tuple(float(v) for v in wxyz),
            position=tuple(float(v) for v in position),
            color=color,
        )
        frustum_handles[idx] = h

    def _clear_interval_widgets() -> None:
        for w in interval_widgets:
            w.remove()
        interval_widgets.clear()

    def _rebuild_intervals_folder() -> None:
        _clear_interval_widgets()
        if len(anchors) < 2:
            return
        with intervals_folder:
            for i in range(len(anchors) - 1):
                w = server.gui.add_number(
                    f"anchor {i} -> anchor {i + 1}",
                    initial_value=int(args.default_interval),
                    min=1,
                    step=1,
                )
                interval_widgets.append(w)

    def _refresh_anchor_rows() -> None:
        """Tear down and re-create the per-anchor rows in the Anchors folder."""
        for handles in anchor_row_handles:
            for h in handles:
                h.remove()
        anchor_row_handles.clear()

        with anchors_folder:
            for i, (pos, wxyz) in enumerate(anchors):
                marker = "  [next pose lands here]" if insert_state["after_idx"] == i else ""
                label = (
                    f"{i} | pos=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}) "
                    f"wxyz=({wxyz[0]:+.2f},{wxyz[1]:+.2f},{wxyz[2]:+.2f},{wxyz[3]:+.2f}){marker}"
                )
                kind = "identity (fixed)" if i == 0 else "recorded"
                text = server.gui.add_text(label, initial_value=kind, disabled=True)
                set_btn = server.gui.add_button(f"Insert next pose after anchor {i}")
                set_btn.on_click(_make_set_insert_callback(i))
                row = [text, set_btn]
                if i != 0:
                    del_btn = server.gui.add_button(f"Delete anchor {i}")
                    del_btn.on_click(_make_delete_callback(i))
                    row.append(del_btn)
                anchor_row_handles.append(row)

    def _make_set_insert_callback(idx: int):
        def _cb(_event) -> None:
            if idx >= len(anchors):
                return
            insert_state["after_idx"] = idx
            _refresh_anchor_rows()
            status.value = (
                f"Next recorded pose will be inserted as anchor {idx + 1} "
                f"(after anchor {idx})."
            )
        return _cb

    def _make_delete_callback(idx: int):
        def _cb(_event) -> None:
            if idx == 0 or idx >= len(anchors):
                return
            anchors.pop(idx)
            h = frustum_handles.pop(idx)
            if h is not None:
                h.remove()
            # Adjust the insert-here marker so it still points at the same
            # surviving anchor (or clear it if the marked anchor was removed).
            ai = insert_state["after_idx"]
            if ai is not None:
                if ai == idx:
                    insert_state["after_idx"] = None
                elif ai > idx:
                    insert_state["after_idx"] = ai - 1
            # Re-name frustums so their scene paths stay aligned with indices.
            for new_i in range(idx, len(frustum_handles)):
                old = frustum_handles[new_i]
                if old is not None:
                    old.remove()
                pos, wxyz = anchors[new_i]
                frustum_handles[new_i] = None
                _add_frustum(new_i, pos, wxyz)
            _refresh_anchor_rows()
            _rebuild_intervals_folder()
            status.value = f"Deleted anchor {idx}. Total anchors: {len(anchors)}."
        return _cb

    record_btn = server.gui.add_button("Record current pose")
    clear_btn = server.gui.add_button("Clear all (keep anchor 0)")
    reset_view_btn = server.gui.add_button("Reset to image view")
    preview_btn = server.gui.add_button("Preview trajectory")
    save_btn = server.gui.add_button("Generate & Save trajectory")

    latest_client: dict = {"client": None}

    # Fine view controls: clickable nudge panel. Viser exposes no Python-side
    # keyboard hooks, so this is the closest substitute for arrow-key nav.
    # Deltas are applied in the camera-local frame (OpenCV: +X right, +Y down,
    # +Z forward), so the labels match what the user sees in the image.
    fine_folder = server.gui.add_folder("Fine view controls", expand_by_default=False)
    with fine_folder:
        rot_step_widget = server.gui.add_number(
            "Rotation step (deg)", initial_value=5.0, min=0.1, step=0.5,
        )
        trans_step_widget = server.gui.add_number(
            "Translation step", initial_value=0.05, min=1e-4, step=0.01,
        )

        def _apply_local_rot(axis_vec, sign):
            client = latest_client["client"]
            if client is None:
                status.value = "No client connected yet."
                return
            from scipy.spatial.transform import Rotation as _R
            wxyz = np.array(client.camera.wxyz, dtype=np.float64).reshape(4)
            R_cw = _wxyz_to_R(wxyz)
            theta = np.deg2rad(sign * float(rot_step_widget.value))
            R_delta = _R.from_rotvec(theta * np.asarray(axis_vec, dtype=np.float64)).as_matrix()
            quat_xyzw = _R.from_matrix(R_cw @ R_delta).as_quat()
            client.camera.wxyz = (
                float(quat_xyzw[3]),
                float(quat_xyzw[0]),
                float(quat_xyzw[1]),
                float(quat_xyzw[2]),
            )

        def _apply_local_trans(axis_vec, sign):
            client = latest_client["client"]
            if client is None:
                status.value = "No client connected yet."
                return
            wxyz = np.array(client.camera.wxyz, dtype=np.float64).reshape(4)
            pos = np.array(client.camera.position, dtype=np.float64).reshape(3)
            R_cw = _wxyz_to_R(wxyz)
            d = sign * float(trans_step_widget.value)
            world_delta = R_cw @ (d * np.asarray(axis_vec, dtype=np.float64))
            new_pos = pos + world_delta
            client.camera.position = (
                float(new_pos[0]), float(new_pos[1]), float(new_pos[2]),
            )

        # (label, axis (cam-local), sign)
        rot_buttons = [
            ("⬆  Pitch up    (look up)",    (1.0, 0.0, 0.0), +1),
            ("⬇  Pitch down  (look down)",  (1.0, 0.0, 0.0), -1),
            ("⬅  Yaw left    (look left)",  (0.0, 1.0, 0.0), -1),
            ("➡  Yaw right   (look right)", (0.0, 1.0, 0.0), +1),
            ("⟲  Roll CCW",                  (0.0, 0.0, 1.0), -1),
            ("⟳  Roll CW",                   (0.0, 0.0, 1.0), +1),
        ]
        for lbl, ax, sn in rot_buttons:
            b = server.gui.add_button(lbl)
            b.on_click(lambda _e, a=ax, s=sn: _apply_local_rot(a, s))

        trans_buttons = [
            ("←  Strafe left  (-X)",  (1.0, 0.0, 0.0), -1),
            ("→  Strafe right (+X)",  (1.0, 0.0, 0.0), +1),
            ("↑  Move up      (-Y)",  (0.0, 1.0, 0.0), -1),
            ("↓  Move down    (+Y)",  (0.0, 1.0, 0.0), +1),
            ("▲  Move forward (+Z)",  (0.0, 0.0, 1.0), +1),
            ("▼  Move back    (-Z)",  (0.0, 0.0, 1.0), -1),
        ]
        for lbl, ax, sn in trans_buttons:
            b = server.gui.add_button(lbl)
            b.on_click(lambda _e, a=ax, s=sn: _apply_local_trans(a, s))

    @record_btn.on_click
    def _on_record(_event) -> None:
        client = latest_client["client"]
        if client is None:
            status.value = "No client connected yet."
            return
        pos = np.array(client.camera.position, dtype=np.float64).reshape(3)
        wxyz = np.array(client.camera.wxyz, dtype=np.float64).reshape(4)

        after = insert_state["after_idx"]
        if after is None:
            insert_idx = len(anchors)
        else:
            insert_idx = after + 1
            insert_state["after_idx"] = None

        anchors.insert(insert_idx, (pos, wxyz))
        frustum_handles.insert(insert_idx, None)
        # Re-create frustums from insert_idx onward so their scene-path
        # indices stay aligned with the list positions.
        for j in range(insert_idx, len(anchors)):
            old = frustum_handles[j]
            if old is not None:
                old.remove()
            p, q = anchors[j]
            frustum_handles[j] = None
            _add_frustum(j, p, q)
        _refresh_anchor_rows()
        _rebuild_intervals_folder()
        status.value = f"Recorded anchor at index {insert_idx}. Total: {len(anchors)}."

    @clear_btn.on_click
    def _on_clear(_event) -> None:
        for h in frustum_handles[1:]:
            if h is not None:
                h.remove()
        del anchors[1:]
        del frustum_handles[1:]
        insert_state["after_idx"] = None
        _refresh_anchor_rows()
        _rebuild_intervals_folder()
        status.value = "Cleared. Only anchor 0 remains."

    @reset_view_btn.on_click
    def _on_reset(_event) -> None:
        client = latest_client["client"]
        if client is None:
            return
        _set_client_to_identity(client)
        status.value = "View reset to identity (input image)."

    @preview_btn.on_click
    def _on_preview(_event) -> None:
        import time as _time
        if len(anchors) < 2:
            status.value = "Need at least 2 anchors to preview."
            return
        client = latest_client["client"]
        if client is None:
            status.value = "No client connected yet."
            return
        intervals = [int(w.value) for w in interval_widgets]
        if any(k < 1 for k in intervals):
            status.value = "Every interval must be >= 1."
            return

        # Compute viser-frame c2w for each output frame by reversing the bridge:
        # w2c_lyra = F @ inv(C_viser) @ F  =>  C_viser = F @ inv(w2c_lyra) @ F.
        # F = diag(1, -1, 1, 1) per the current coordinate convention.
        anchor_w2cs = [viser_camera_to_lyra_w2c(p, q) for (p, q) in anchors]
        w2cs, _ = interpolate_trajectory(
            anchor_w2cs, intervals, K_33,
            rot_mode=args.rot_interp, pos_mode=args.pos_interp,
        )
        # Lyra and viser are both OpenCV — C_viser = inv(w2c_lyra), no flip.
        c2ws_viser = np.stack([np.linalg.inv(w) for w in w2cs], axis=0)

        from scipy.spatial.transform import Rotation as R
        status.value = f"Previewing {c2ws_viser.shape[0]} frames..."
        dt = 1.0 / 16.0  # 16 fps preview
        for i in range(c2ws_viser.shape[0]):
            Ci = c2ws_viser[i]
            quat_xyzw = R.from_matrix(Ci[:3, :3]).as_quat()
            client.camera.wxyz = (
                float(quat_xyzw[3]), float(quat_xyzw[0]),
                float(quat_xyzw[1]), float(quat_xyzw[2]),
            )
            client.camera.position = (
                float(Ci[0, 3]), float(Ci[1, 3]), float(Ci[2, 3]),
            )
            _time.sleep(dt)
        status.value = f"Preview done ({c2ws_viser.shape[0]} frames)."

    @save_btn.on_click
    def _on_save(_event) -> None:
        if len(anchors) < 2:
            status.value = "Need at least 2 anchors before saving."
            return
        try:
            intervals = [int(w.value) for w in interval_widgets]
        except Exception as e:  # malformed numeric input
            status.value = f"Bad interval value: {e}"
            return
        if any(k < 1 for k in intervals):
            status.value = "Every interval must be >= 1."
            return

        anchor_w2cs = [
            viser_camera_to_lyra_w2c(pos, wxyz) for (pos, wxyz) in anchors
        ]
        w2cs, Ks = interpolate_trajectory(
            anchor_w2cs,
            intervals,
            K_33,
            rot_mode=args.rot_interp,
            pos_mode=args.pos_interp,
        )

        np.savez(
            output_npz,
            w2c=w2cs.astype(np.float32),
            intrinsics=Ks.astype(np.float32),
            image_height=int(target_hw[0]),
            image_width=int(target_hw[1]),
        )
        status.value = f"Saved {w2cs.shape[0]} frames to {output_npz}"
        print(f"[save] {w2cs.shape[0]} frames -> {output_npz}")

    def _set_client_to_identity(client) -> None:
        client.camera.position = (0.0, 0.0, 0.0)
        client.camera.wxyz = (1.0, 0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        latest_client["client"] = client
        _set_client_to_identity(client)
        _add_frustum(0, anchors[0][0], anchors[0][1])
        _refresh_anchor_rows()
        _rebuild_intervals_folder()
        status.value = f"Connected. H,W = {target_h},{target_w}. Move camera, then 'Record current pose'."

    print(f"[viser] http://localhost:{args.port}  (or use the URL above)")
    print("[viser] Press Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[viser] Shutting down.")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive viser-based anchor trajectory builder"
    )
    parser.add_argument(
        "scene_dir",
        type=str,
        help="Path to scene directory (e.g. ./assets/scenes/apartment). "
             "Must contain input.png; camera.npz will be written here.",
    )
    parser.add_argument("--resolution", type=str, default="480,832", help="H,W")
    parser.add_argument("--max_points", type=int, default=500_000)
    parser.add_argument("--default_interval", type=int, default=30)
    parser.add_argument("--rot_interp", type=str, default="slerp",
                        choices=["slerp", "squad"])
    parser.add_argument("--pos_interp", type=str, default="cubic",
                        choices=["linear", "cubic"])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--share", action="store_true",
                        help="Expose viser's public tunnel")
    parser.add_argument("--da3_model_name", type=str,
                        default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--da3_model_path_custom", type=str, default=None)
    parser.add_argument("--use_moge_scale",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Align DA3 depth to MoGe scale (default: True).")
    parser.add_argument("--recompute_depth", action="store_true",
                        help="Force re-running DA3 even if <scene_dir>/da3_cache.npz exists.")
    return parser.parse_args()


def resolve_scene_paths(scene_dir: str) -> Tuple[str, str]:
    """Returns (input_png_path, output_npz_path); raises if input.png missing."""
    scene_dir = os.path.abspath(scene_dir)
    input_png = os.path.join(scene_dir, "input.png")
    output_npz = os.path.join(scene_dir, "camera.npz")
    if not os.path.isdir(scene_dir):
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")
    if not os.path.isfile(input_png):
        raise FileNotFoundError(
            f"Expected input image at {input_png} — not found."
        )
    return input_png, output_npz


def main() -> None:
    args = parse_arguments()
    input_png, output_npz = resolve_scene_paths(args.scene_dir)
    target_h, target_w = [int(x) for x in args.resolution.split(",")]
    print(f"[scene]  input : {input_png}")
    print(f"[scene]  output: {output_npz}")
    print(f"[scene]  target HxW: {target_h}x{target_w}")

    points_xyz, points_rgb, K_33, target_hw = prepare_scene(
        args, input_png, (target_h, target_w)
    )
    print(f"[scene]  K_33:\n{K_33}")

    run_viser_app(points_xyz, points_rgb, K_33, target_hw, output_npz, args)


if __name__ == "__main__":
    main()
