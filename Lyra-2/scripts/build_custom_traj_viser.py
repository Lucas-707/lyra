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
