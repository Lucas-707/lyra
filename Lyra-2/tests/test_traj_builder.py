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
