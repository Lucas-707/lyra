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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("All tests passed.")
