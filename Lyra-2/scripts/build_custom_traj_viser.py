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

import numpy as np


# F = diag(1, 1, -1, 1): involution that maps Lyra frame <-> viser frame.
# Used both for the world-frame Z flip (so the Lyra-frame point cloud sits
# in front of viser's default camera) and for the camera-frame Z flip
# (viser cameras look down -Z, Lyra cameras look down +Z).
_F = np.diag([1.0, 1.0, -1.0, 1.0])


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
    return _F @ np.linalg.inv(C) @ _F


from typing import List, Sequence

from scipy.spatial.transform import Rotation as _Rot
from scipy.spatial.transform import Slerp as _Slerp


def _decompose_w2cs(anchors: Sequence[np.ndarray]):
    """Returns (rotations as scipy Rotation stack, translations [n,3])."""
    Rs = np.stack([a[:3, :3] for a in anchors], axis=0)
    ts = np.stack([a[:3, 3] for a in anchors], axis=0)
    return _Rot.from_matrix(Rs), ts


def _centripetal_catmull_rom(t_knots: np.ndarray, points: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Centripetal Catmull-Rom interpolation on an Nx3 polyline.

    t_knots:  monotonically increasing parameters at each of N anchors.
    points:   (N, 3) anchor positions.
    t_query:  parameters at which to sample; must lie in [t_knots[0], t_knots[-1]].

    Implementation: per-segment cubic Hermite using centripetal tangents
    a la Catmull-Rom; endpoints use clamped (one-sided) tangents.
    """
    N = points.shape[0]
    assert N >= 2

    # Tangents at each knot (centripetal/finite-difference, clamped at endpoints).
    tangents = np.zeros_like(points)
    for i in range(N):
        if i == 0:
            tangents[i] = points[1] - points[0]
        elif i == N - 1:
            tangents[i] = points[-1] - points[-2]
        else:
            # Centripetal: weight by sqrt of segment length.
            dt_prev = max(t_knots[i] - t_knots[i - 1], 1e-12)
            dt_next = max(t_knots[i + 1] - t_knots[i], 1e-12)
            tangents[i] = 0.5 * (
                (points[i] - points[i - 1]) / dt_prev
                + (points[i + 1] - points[i]) / dt_next
            ) * (dt_prev + dt_next) * 0.5

    out = np.zeros((t_query.shape[0], 3), dtype=points.dtype)
    for j, tq in enumerate(t_query):
        # Find segment i such that t_knots[i] <= tq <= t_knots[i+1].
        i = int(np.searchsorted(t_knots, tq, side="right") - 1)
        i = max(0, min(i, N - 2))
        t0, t1 = t_knots[i], t_knots[i + 1]
        dt = max(t1 - t0, 1e-12)
        s = (tq - t0) / dt
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        out[j] = (
            h00 * points[i]
            + h10 * dt * tangents[i]
            + h01 * points[i + 1]
            + h11 * dt * tangents[i + 1]
        )
    return out


def interpolate_trajectory(
    anchors_w2c: Sequence[np.ndarray],
    intervals: Sequence[int],
    K: np.ndarray,
    rot_mode: str = "slerp",
    pos_mode: str = "cubic",
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate between anchor w2cs into a per-frame trajectory.

    Interval semantics: total N = sum(intervals) + 1. Each ``intervals[i]`` is
    the count of frames in segment i that includes anchor i and excludes
    anchor i+1. The final frame (= last anchor at t=1 of the last segment)
    is appended explicitly so anchor n-1 lands at index N-1.

    Args:
        anchors_w2c: list of (4,4) np.ndarray, length n >= 2.
        intervals:   list of int, length n-1, each >= 1.
        K:           (3,3) np.ndarray; repeated to every output frame.
        rot_mode:    "slerp" (default) or "squad".
        pos_mode:    "linear" or "cubic" (centripetal Catmull-Rom).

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

    rots, ts = _decompose_w2cs(anchors_w2c)
    n = len(anchors_w2c)
    intervals = list(intervals)

    # Cumulative knot times at each anchor (parameter = anchor frame index).
    knot_idx = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        knot_idx[i] = knot_idx[i - 1] + intervals[i - 1]
    # knot_idx[-1] == sum(intervals) == N - 1

    # All frame indices we want to sample, 0..N-1.
    N = int(knot_idx[-1]) + 1
    sample_idx = np.arange(N, dtype=np.float64)

    # ---- Rotation interpolation ----
    if rot_mode == "slerp":
        slerp = _Slerp(knot_idx, rots)
        R_out = slerp(sample_idx).as_matrix()
    elif rot_mode == "squad":
        # scipy lacks SQUAD; approximate with RotationSpline (cubic on so(3)).
        from scipy.spatial.transform import RotationSpline
        spline = RotationSpline(knot_idx, rots)
        R_out = spline(sample_idx).as_matrix()
    else:
        raise ValueError(f"Unknown rot_mode: {rot_mode}")

    # ---- Translation interpolation ----
    if pos_mode == "linear" or n == 2:
        # Piecewise linear by interp on each axis.
        t_out = np.stack(
            [np.interp(sample_idx, knot_idx, ts[:, ax]) for ax in range(3)],
            axis=1,
        )
    elif pos_mode == "cubic":
        t_out = _centripetal_catmull_rom(knot_idx, ts, sample_idx)
    else:
        raise ValueError(f"Unknown pos_mode: {pos_mode}")

    # ---- Pack output ----
    w2cs = np.zeros((N, 4, 4), dtype=np.float32)
    w2cs[:, :3, :3] = R_out.astype(np.float32)
    w2cs[:, :3, 3] = t_out.astype(np.float32)
    w2cs[:, 3, 3] = 1.0

    Ks = np.broadcast_to(K.astype(np.float32), (N, 3, 3)).copy()
    return w2cs, Ks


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
    print("Stub: scene resolved. Remaining sections wired in subsequent tasks.")


if __name__ == "__main__":
    main()
