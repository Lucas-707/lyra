# Viser-driven Anchor Trajectory Builder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `scripts/build_custom_traj_viser.py`, an interactive browser tool that reconstructs a DA3 point cloud from one image, lets the user record camera anchors in viser, and saves a smoothly interpolated trajectory in the `.npz` format consumed by `lyra2_custom_traj_inference.py`.

**Architecture:** A single Python script in three sections — `prepare_scene` (depth + unproject, reusing the inference helpers verbatim), `interpolate_trajectory` (pure numpy/scipy function), `run_viser_app` (viser server + GUI panel). Coordinate convention between viser (Y-up, –Z forward) and Lyra (Y-up, +Z forward) bridged by the involution `F = diag(1, 1, -1, 1)` so the identity viser camera yields the identity Lyra w2c.

**Tech Stack:** Python 3.10+, numpy, scipy (for SLERP / Catmull-Rom), torch (for DA3 / MoGe reuse), opencv (image I/O), viser (3D viewer + GUI), pytest (unit tests for the pure functions).

**Spec reference:** `docs/superpowers/specs/2026-05-19-viser-anchor-traj-design.md`

---

## File Structure

- **Create:** `scripts/build_custom_traj_viser.py` — the script (CLI + the three sections).
- **Create:** `tests/test_traj_builder.py` — pytest tests for the two pure helpers.
- **Create:** `tests/__init__.py` — empty marker so `tests/` is importable.
- **Modify:** `requirements.txt` — append `viser>=0.2.0`.

No other files change.

---

### Task 1: Scaffold the script with CLI parsing and scene-dir validation

**Files:**
- Create: `scripts/build_custom_traj_viser.py`

- [ ] **Step 1: Create the file with shebang, header, and a stub main**

Create `scripts/build_custom_traj_viser.py` with:

```python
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
```

- [ ] **Step 2: Sanity-check that the stub runs and validates paths**

Run:
```bash
mkdir -p assets/scenes/_smoke_stub
# missing input.png — should error cleanly
python scripts/build_custom_traj_viser.py assets/scenes/_smoke_stub || true
# create an empty placeholder and re-run — should print the scene info
touch assets/scenes/_smoke_stub/input.png
python scripts/build_custom_traj_viser.py assets/scenes/_smoke_stub
rm -rf assets/scenes/_smoke_stub
```
Expected: first call exits with `FileNotFoundError: Expected input image …`; second call prints `[scene]` lines and the stub message.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_custom_traj_viser.py
git commit -m "feat(traj): scaffold viser anchor-trajectory script with scene-dir CLI"
```

---

### Task 2: Pure helper `viser_camera_to_lyra_w2c` with unit test

**Files:**
- Modify: `scripts/build_custom_traj_viser.py` (add helper)
- Create: `tests/__init__.py`
- Create: `tests/test_traj_builder.py`

- [ ] **Step 1: Write the failing test**

Create `tests/__init__.py` empty.

Create `tests/test_traj_builder.py` with:

```python
"""Unit tests for the pure helpers in scripts/build_custom_traj_viser.py.

Runnable with either:
    pytest tests/test_traj_builder.py -v
    python tests/test_traj_builder.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

# Make scripts/ importable as a flat module.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts"))

import build_custom_traj_viser as btv  # noqa: E402


def test_viser_camera_to_lyra_w2c_identity():
    """Identity viser camera (origin, wxyz=(1,0,0,0)) -> identity Lyra w2c."""
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w2c = btv.viser_camera_to_lyra_w2c(pos, wxyz)
    assert np.allclose(w2c, np.eye(4), atol=1e-9), w2c


def test_viser_camera_to_lyra_w2c_pure_translation():
    """Viser camera translated by (1,2,3) -> Lyra w2c has translation (-1,-2,3).

    Reasoning: w2c = F @ inv(C) @ F, with F = diag(1,1,-1,1).
    For C = translate(t), inv(C) translates by -t. F @ inv(C) @ F translates
    by (-t.x, -t.y, +t.z). The Lyra-frame translation column ends up
    (-1, -2, +3).
    """
    pos = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w2c = btv.viser_camera_to_lyra_w2c(pos, wxyz)
    assert np.allclose(w2c[:3, :3], np.eye(3), atol=1e-9), w2c
    expected_t = np.array([-1.0, -2.0, 3.0])
    assert np.allclose(w2c[:3, 3], expected_t, atol=1e-9), w2c


def test_viser_camera_to_lyra_w2c_round_trip():
    """Round-trip: arbitrary (pos, wxyz) -> w2c, then verify F@inv(C_viser)@F.

    Independently builds C_viser from (pos, wxyz) using scipy Rotation,
    then asserts our helper agrees.
    """
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(0)
    quat_xyzw = R.random(random_state=rng).as_quat()
    wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    pos = rng.standard_normal(3)

    C = np.eye(4)
    C[:3, :3] = R.from_quat(quat_xyzw).as_matrix()
    C[:3, 3] = pos
    F = np.diag([1.0, 1.0, -1.0, 1.0])
    expected = F @ np.linalg.inv(C) @ F

    got = btv.viser_camera_to_lyra_w2c(pos, wxyz)
    assert np.allclose(got, expected, atol=1e-9), (got, expected)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("All tests passed.")
```

- [ ] **Step 2: Run the test to verify it fails**

Run:
```bash
python tests/test_traj_builder.py
```
Expected: `AttributeError: module 'build_custom_traj_viser' has no attribute 'viser_camera_to_lyra_w2c'`.

- [ ] **Step 3: Implement the helper**

In `scripts/build_custom_traj_viser.py`, just below the imports section, add:

```python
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run:
```bash
python tests/test_traj_builder.py
```
Expected: three `PASS` lines and `All tests passed.`

- [ ] **Step 5: Commit**

```bash
git add scripts/build_custom_traj_viser.py tests/__init__.py tests/test_traj_builder.py
git commit -m "feat(traj): add viser->Lyra w2c helper with tests"
```

---

### Task 3: Pure helper `interpolate_trajectory` with unit tests

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`
- Modify: `tests/test_traj_builder.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_traj_builder.py`:

```python
def _w2c_from_R_t(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def test_interpolate_count_matches_sum_plus_one():
    """N = sum(intervals) + 1 exactly."""
    anchors = [np.eye(4), np.eye(4), np.eye(4)]
    intervals = [3, 5]
    K = np.eye(3)
    w2cs, Ks = btv.interpolate_trajectory(
        anchors, intervals, K, rot_mode="slerp", pos_mode="linear"
    )
    assert w2cs.shape == (3 + 5 + 1, 4, 4), w2cs.shape
    assert Ks.shape == (3 + 5 + 1, 3, 3), Ks.shape


def test_interpolate_anchors_appear_at_expected_indices():
    """With intervals=[k_0, k_1], anchor i sits at frame sum(intervals[:i])."""
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(1)
    a0 = np.eye(4)
    a1 = _w2c_from_R_t(R.random(random_state=rng).as_matrix(), np.array([1.0, 0.0, 0.0]))
    a2 = _w2c_from_R_t(R.random(random_state=rng).as_matrix(), np.array([2.0, 1.0, 0.5]))
    intervals = [4, 6]
    w2cs, _ = btv.interpolate_trajectory(
        [a0, a1, a2], intervals, np.eye(3), rot_mode="slerp", pos_mode="linear"
    )
    assert np.allclose(w2cs[0], a0, atol=1e-7)
    assert np.allclose(w2cs[4], a1, atol=1e-7)   # sum(intervals[:1]) = 4
    assert np.allclose(w2cs[10], a2, atol=1e-7)  # sum(intervals) = 10 = N-1


def test_interpolate_two_identical_anchors_all_identity():
    """Two identity anchors -> every frame identity."""
    w2cs, _ = btv.interpolate_trajectory(
        [np.eye(4), np.eye(4)], [7], np.eye(3),
        rot_mode="slerp", pos_mode="linear",
    )
    assert w2cs.shape[0] == 8
    for i in range(8):
        assert np.allclose(w2cs[i], np.eye(4), atol=1e-9), i


def test_interpolate_linear_translation_midpoint():
    """Two anchors translated 0->10 on X with k=10 -> frame 5 has t=0.5 -> x=5."""
    a0 = np.eye(4)
    a1 = _w2c_from_R_t(np.eye(3), np.array([10.0, 0.0, 0.0]))
    w2cs, _ = btv.interpolate_trajectory(
        [a0, a1], [10], np.eye(3),
        rot_mode="slerp", pos_mode="linear",
    )
    assert w2cs.shape[0] == 11
    assert np.isclose(w2cs[5, 0, 3], 5.0, atol=1e-7), w2cs[5, 0, 3]


def test_interpolate_K_repeats():
    """K is broadcast to every frame."""
    K = np.array([[100.0, 0.0, 320.0], [0.0, 100.0, 240.0], [0.0, 0.0, 1.0]])
    _, Ks = btv.interpolate_trajectory(
        [np.eye(4), np.eye(4)], [3], K,
        rot_mode="slerp", pos_mode="linear",
    )
    for i in range(Ks.shape[0]):
        assert np.allclose(Ks[i], K), i
```

- [ ] **Step 2: Run tests, expect failure**

Run:
```bash
python tests/test_traj_builder.py
```
Expected: fails on the first call into `btv.interpolate_trajectory` with `AttributeError`.

- [ ] **Step 3: Implement `interpolate_trajectory`**

In `scripts/build_custom_traj_viser.py`, just below `viser_camera_to_lyra_w2c`, add:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:
```bash
python tests/test_traj_builder.py
```
Expected: all `PASS` lines, ending with `All tests passed.`

- [ ] **Step 5: Commit**

```bash
git add scripts/build_custom_traj_viser.py tests/test_traj_builder.py
git commit -m "feat(traj): add interpolate_trajectory with SLERP/Catmull-Rom and tests"
```

---

### Task 4: `prepare_scene` — DA3 depth, optional MoGe alignment, unprojection

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`

- [ ] **Step 1: Add the `prepare_scene` function**

In `scripts/build_custom_traj_viser.py`, append below `interpolate_trajectory`:

```python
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


def prepare_scene(args, input_png: str, target_hw: tuple[int, int]):
    """Run DA3 (+ optional MoGe) on input.png, return point cloud + K + (H, W).

    Returns:
        points_xyz: (N, 3) float32 in Lyra camera frame.
        points_rgb: (N, 3) uint8.
        K_33:       (3, 3) float32 intrinsics in pixel units at target_hw.
        target_hw:  the (H, W) used.
    """
    import gc

    import cv2
    import torch

    from lyra_2._src.inference.depth_utils import load_da3_model, load_moge_model, moge_infer_depth_intrinsics
    from lyra_2._src.inference.lyra2_zoomgs_inference import _da3_infer_depth_intrinsics_single

    target_h, target_w = target_hw
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    points_xyz, points_rgb = _unproject_to_points(
        rgb_chw01=image_chw01,
        depth_hw=depth_hw,
        mask_hw=mask_hw,
        K_33=K_33,
        max_points=args.max_points,
    )
    K_np = K_33.detach().cpu().numpy().astype(np.float32)

    # Free DA3 weights now that we have what we need.
    da3_model.cpu()
    del da3_model
    torch.cuda.empty_cache()
    gc.collect()

    print(f"[depth] Point cloud: {points_xyz.shape[0]} points (cap {args.max_points})")
    return points_xyz, points_rgb, K_np, (target_h, target_w)
```

- [ ] **Step 2: Wire `prepare_scene` into `main`**

Replace the body of `main()` with:

```python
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
    print("Stub: scene prepared. viser app will be wired in the next task.")
```

- [ ] **Step 3: Smoke-test on a real scene**

Run (requires a working DA3 + MoGe environment with GPU):
```bash
python scripts/build_custom_traj_viser.py assets/scenes/apartment
```
(Make `assets/scenes/apartment/input.png` by copying or symlinking `assets/my_samples/apartment.jpg` first if needed:
```bash
mkdir -p assets/scenes/apartment
cp assets/my_samples/apartment.jpg assets/scenes/apartment/input.png
```)
Expected: `[depth]` lines, a non-trivial point count, a 3×3 K printed, and the stub message at the end. No traceback.

- [ ] **Step 4: Commit**

```bash
git add scripts/build_custom_traj_viser.py
git commit -m "feat(traj): add prepare_scene (DA3 + MoGe + unproject) reusing inference helpers"
```

---

### Task 5: Viser server boot, point cloud, identity initial camera

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Add `viser` to requirements**

Append the following line to `requirements.txt`:

```
viser>=0.2.0
```

- [ ] **Step 2: Install viser into the current env**

Run:
```bash
pip install "viser>=0.2.0"
```
Expected: installs cleanly.

- [ ] **Step 3: Add `run_viser_app` skeleton with point cloud + identity initial camera**

In `scripts/build_custom_traj_viser.py`, append below `prepare_scene`:

```python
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

    # Display the point cloud in viser world frame: P_viser = F @ P_lyra.
    points_viser = points_xyz.copy()
    points_viser[:, 2] *= -1.0  # F = diag(1, 1, -1)
    server.scene.add_point_cloud(
        name="/scene_points",
        points=points_viser,
        colors=points_rgb,
        point_size=0.01,
    )

    # GUI panel
    status = server.gui.add_text("Status", initial="Waiting for client...", disabled=True)
    save_dest = server.gui.add_text("Save destination", initial=output_npz, disabled=True)

    target_h, target_w = target_hw

    def _set_client_to_identity(client) -> None:
        client.camera.position = (0.0, 0.0, 0.0)
        client.camera.wxyz = (1.0, 0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        _set_client_to_identity(client)
        status.value = f"Connected. H,W = {target_h},{target_w}. Move camera, then 'Record current pose'."

    print(f"[viser] http://localhost:{args.port}  (or use the URL above)")
    print("[viser] Press Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[viser] Shutting down.")
```

- [ ] **Step 4: Wire `run_viser_app` into `main`**

Replace `main()` body (drop the stub message at the end):

```python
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
```

- [ ] **Step 5: Smoke-test the server**

Run:
```bash
python scripts/build_custom_traj_viser.py assets/scenes/apartment
```
Open the printed URL in a browser. Expected: the point cloud renders; the initial view roughly matches the input image (you should see the scene "from the camera"). Status text says "Connected…". Ctrl-C exits cleanly.

- [ ] **Step 6: Commit**

```bash
git add scripts/build_custom_traj_viser.py requirements.txt
git commit -m "feat(traj): boot viser server, render point cloud, set identity initial camera"
```

---

### Task 6: Anchor recording, per-anchor delete, frustum rendering

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`

- [ ] **Step 1: Replace the GUI section of `run_viser_app` with anchor management**

Inside `run_viser_app`, after `save_dest = server.gui.add_text(...)` and before `@server.on_client_connect`, insert:

```python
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

    anchors_folder = server.gui.add_folder("Anchors")
    intervals_folder = server.gui.add_folder("Intervals (frames per segment)")

    # ---- Helpers (closures over `server`, `anchors`, etc.) ----

    def _add_frustum(idx: int, position: np.ndarray, wxyz: np.ndarray) -> None:
        """Add a small camera frustum at the anchor's viser-world pose."""
        if frustum_handles[idx] is not None:
            frustum_handles[idx].remove()
        # Use the captured intrinsics to set FoV.
        fy = float(K_33[1, 1])
        fov_y = 2.0 * float(np.arctan2(target_hw[0] / 2.0, fy))
        aspect = target_hw[1] / target_hw[0]
        color = (0.2, 0.9, 0.4) if idx == 0 else (0.9, 0.6, 0.1)
        h = server.scene.add_camera_frustum(
            name=f"/anchors/{idx}",
            fov=fov_y,
            aspect=aspect,
            scale=0.15,
            wxyz=tuple(wxyz),
            position=tuple(position),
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
                    label=f"anchor {i} -> anchor {i + 1}",
                    initial=args.default_interval,
                    min=1,
                    step=1,
                )
                interval_widgets.append(w)

    def _refresh_anchor_rows() -> None:
        """Tear down and re-create the per-anchor rows in the Anchors folder."""
        # Remove existing rows (text + delete-button handles).
        for handles in anchor_row_handles:
            for h in handles:
                h.remove()
        anchor_row_handles.clear()

        with anchors_folder:
            for i, (pos, wxyz) in enumerate(anchors):
                label = (
                    f"{i} | pos=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}) "
                    f"wxyz=({wxyz[0]:+.2f},{wxyz[1]:+.2f},{wxyz[2]:+.2f},{wxyz[3]:+.2f})"
                )
                if i == 0:
                    text = server.gui.add_text(label, initial="identity (fixed)", disabled=True)
                    anchor_row_handles.append([text])
                else:
                    text = server.gui.add_text(label, initial="recorded", disabled=True)
                    btn = server.gui.add_button(f"Delete anchor {i}")
                    btn.on_click(_make_delete_callback(i))
                    anchor_row_handles.append([text, btn])

    def _make_delete_callback(idx: int):
        def _cb(_event) -> None:
            if idx == 0 or idx >= len(anchors):
                return
            anchors.pop(idx)
            # Remove the corresponding frustum and shift the list.
            h = frustum_handles.pop(idx)
            if h is not None:
                h.remove()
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

    # ---- Top-level buttons ----

    record_btn = server.gui.add_button("Record current pose")
    clear_btn = server.gui.add_button("Clear all (keep anchor 0)")
    reset_view_btn = server.gui.add_button("Reset to image view")

    # Mutable container for the most recently connected client (last-wins).
    latest_client: dict = {"client": None}

    @record_btn.on_click
    def _on_record(_event) -> None:
        client = latest_client["client"]
        if client is None:
            status.value = "No client connected yet."
            return
        pos = np.array(client.camera.position, dtype=np.float64).reshape(3)
        wxyz = np.array(client.camera.wxyz, dtype=np.float64).reshape(4)
        anchors.append((pos, wxyz))
        frustum_handles.append(None)
        _add_frustum(len(anchors) - 1, pos, wxyz)
        _refresh_anchor_rows()
        _rebuild_intervals_folder()
        status.value = f"Recorded anchor {len(anchors) - 1}. Total: {len(anchors)}."

    @clear_btn.on_click
    def _on_clear(_event) -> None:
        # Remove frustums 1..n-1.
        for h in frustum_handles[1:]:
            if h is not None:
                h.remove()
        del anchors[1:]
        del frustum_handles[1:]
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
```

Then update the existing `@server.on_client_connect` handler to record `latest_client`, render the fixed anchor-0 frustum, and refresh the rows once:

```python
    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        latest_client["client"] = client
        _set_client_to_identity(client)
        _add_frustum(0, anchors[0][0], anchors[0][1])
        _refresh_anchor_rows()
        _rebuild_intervals_folder()
        status.value = f"Connected. H,W = {target_h},{target_w}. Move camera, then 'Record current pose'."
```

- [ ] **Step 2: Smoke-test anchor recording**

Run the script and in the browser:
1. Verify a green frustum appears at the origin (anchor 0).
2. Move the camera, click **Record current pose** — orange frustum appears, anchor row "1 | …" shows up with a **Delete anchor 1** button. Status updates.
3. Add a couple more anchors, then delete the middle one — frustums and rows re-index correctly. Intervals folder shows the right count.
4. Click **Clear all (keep anchor 0)** — only anchor 0 and its frustum remain.
5. Click **Reset to image view** — the browser camera snaps back to identity (matches input image).

Expected: all of the above behave as described, no Python traceback in the terminal.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_custom_traj_viser.py
git commit -m "feat(traj): anchor recording, per-anchor delete, frustum overlays"
```

---

### Task 7: Generate & Save (interpolate + write npz)

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`

- [ ] **Step 1: Add the Generate & Save button and its handler**

Inside `run_viser_app`, after `reset_view_btn = server.gui.add_button("Reset to image view")` (but before the `latest_client` declaration to keep buttons grouped at the top), add:

```python
    save_btn = server.gui.add_button("Generate & Save trajectory")
```

Then after the existing `@reset_view_btn.on_click` handler, add:

```python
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
```

- [ ] **Step 2: Smoke-test save**

Run the script, record 2–3 anchors, set the intervals to small values (e.g. 5, 5), then click **Generate & Save**. Verify in the terminal:

```bash
python -c "import numpy as np; d=np.load('assets/scenes/apartment/camera.npz'); \
    print({k: d[k].shape if hasattr(d[k], 'shape') else d[k] for k in d.files})"
```
Expected output keys: `w2c`, `intrinsics`, `image_height`, `image_width`. `w2c` shape `(11, 4, 4)` for intervals `[5, 5]`. `image_height` / `image_width` are scalars (480, 832).

Also verify `w2c[0]` is identity (the first anchor) to within 1e-6.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_custom_traj_viser.py
git commit -m "feat(traj): Generate & Save button — interpolate anchors and write camera.npz"
```

---

### Task 8: Preview trajectory button (animate viser camera through interpolation)

**Files:**
- Modify: `scripts/build_custom_traj_viser.py`

- [ ] **Step 1: Add the Preview button and handler**

Inside `run_viser_app`, just before `save_btn = server.gui.add_button(...)`, add:

```python
    preview_btn = server.gui.add_button("Preview trajectory")
```

Then add the handler just before `@save_btn.on_click`:

```python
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
        anchor_w2cs = [viser_camera_to_lyra_w2c(p, q) for (p, q) in anchors]
        w2cs, _ = interpolate_trajectory(
            anchor_w2cs, intervals, K_33,
            rot_mode=args.rot_interp, pos_mode=args.pos_interp,
        )
        F44 = np.diag([1.0, 1.0, -1.0, 1.0])
        c2ws_viser = np.stack([F44 @ np.linalg.inv(w) @ F44 for w in w2cs], axis=0)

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
```

- [ ] **Step 2: Smoke-test preview**

Run the script, record 3 anchors at visually distinct viewpoints, set intervals to e.g. `[20, 20]`, click **Preview trajectory**. The browser camera should smoothly animate through the path and end at the third anchor's pose.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_custom_traj_viser.py
git commit -m "feat(traj): preview trajectory by animating viser camera through interpolation"
```

---

### Task 9: End-to-end integration check against `lyra2_custom_traj_inference.py`

**Files:**
- (No code changes; verification only.)

- [ ] **Step 1: Build a saved trajectory**

Make sure `assets/scenes/apartment/input.png` exists. Then:

```bash
python scripts/build_custom_traj_viser.py assets/scenes/apartment
```
In the browser, record 2 anchors near the identity view (small movements are fine) with interval `[40]`, then click **Generate & Save**. Quit with Ctrl-C.

- [ ] **Step 2: Verify the npz schema with the inference loader**

Run a quick interactive shell:
```bash
python -c "
from lyra_2._src.inference.lyra2_custom_traj_inference import load_trajectory
w2c, K = load_trajectory('assets/scenes/apartment/camera.npz', num_frames=41, target_hw=(480,832), pose_scale=1.0)
print('w2c', w2c.shape, w2c.dtype)
print('K  ', K.shape, K.dtype)
print('w2c[0] (should be identity):')
print(w2c[0])
"
```
Expected: `w2c torch.Size([41, 4, 4]) torch.float32`, `K torch.Size([41, 3, 3]) torch.float32`, and `w2c[0]` is the 4×4 identity to ~1e-6.

- [ ] **Step 3: Commit (verification note only — no code change)**

If everything passes, no commit is required. If any tweak was needed during verification, commit it now:

```bash
git status   # confirm clean
```

---

## Self-Review

- **Spec coverage**: scene-dir CLI (Task 1), DA3 + MoGe + unproject (Task 4), viser server + identity initial camera (Task 5), per-anchor delete (Task 6), intervals folder rebuild (Task 6), interval semantics `N = sum + 1` (Task 3 tests enforce this; Task 7 uses it via `interpolate_trajectory`), interpolation modes (Task 3), output schema matching `load_trajectory` (Task 7 + Task 9 verification), preview (Task 8). All covered.
- **Placeholders**: none — every step includes the actual code or command.
- **Type consistency**: `viser_camera_to_lyra_w2c`, `interpolate_trajectory`, `prepare_scene`, `_unproject_to_points`, `run_viser_app` signatures match across tasks.
- **YAGNI**: no anchor session persistence, no headless mode, no editable per-frustum drag handles, no per-frame K — all out per the spec.
