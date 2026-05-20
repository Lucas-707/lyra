# Viser-driven anchor trajectory builder

**Date:** 2026-05-19
**Status:** Draft for implementation
**Target file:** `scripts/build_custom_traj_viser.py`

## Goal

A single Python script that takes one scene directory, reconstructs a partial
point cloud from DA3 depth (identical to the inference pipeline), launches a
browser-based interactive 3D viewer, lets the user record anchor camera
poses, and saves a smoothly interpolated trajectory in the `.npz` format
consumed by `lyra2_custom_traj_inference.py`.

The first anchor is always the identity viewpoint (matches the input image);
the user records additional anchors by moving the in-browser camera and
clicking "Record current pose". The user then types the number of frames per
interval and clicks "Generate & Save".

## Scene-directory layout

The script takes a single positional argument: a scene directory under
`./assets/scenes/`. Inside it:

```
assets/scenes/<scene_name>/
  input.png      # required — the single input image
  camera.npz     # written by this script
```

The script reads `<scene_dir>/input.png` and writes `<scene_dir>/camera.npz`.
No other paths are configurable; if the user wants a different scene, they
make a new subdirectory under `./assets/scenes/`.

## Visualizer choice — Viser

[viser](https://github.com/nerfstudio-project/viser) is the right tool:

- Python-driven, browser frontend, prints a clickable URL on startup; optional
  `--share` flag exposes a public tunnel.
- First-class support for point clouds, camera frustums, and a real GUI
  panel (buttons, number inputs, listbox, folders).
- Per-client camera state is readable and writable, which is required both
  for "set initial view" and for "preview trajectory".

Alternatives considered and rejected: Rerun (recording-first, weak GUI
input), Polyscope (no web/link), Open3D (no web/link), Gradio + Plotly (3D
interaction is too clumsy).

New dependency: `viser` (pip-installable, pure Python wheel). Nothing else
new — `scipy` is already a transitive dependency of the project.

## Pipeline

```
input image
  └─► DA3 single-image depth + intrinsics
        └─► optional MoGe inverse-depth rescale
              └─► unproject masked pixels → coloured point cloud in Lyra camera frame
                    └─► viser scene + GUI panel
                          └─► anchor list ─► per-interval frame counts ─► interpolate ─► .npz
```

## Reuse, not reimplementation

The depth and intrinsics branch must be byte-for-byte identical to
`lyra2_custom_traj_inference.py`. Concretely:

- `_da3_infer_depth_intrinsics_single` from
  `lyra_2/_src/inference/lyra2_zoomgs_inference.py:60`.
- `load_da3_model`, `load_moge_model`, `moge_infer_depth_intrinsics` from
  `lyra_2/_src/inference/depth_utils.py`.
- The MoGe inverse-depth least-squares alignment block is copied verbatim
  from `lyra2_custom_traj_inference.py:360-405`. Matching observed
  inference behaviour is more important than DRY here.

Default target resolution is `480,832` (the inference default). The point
cloud is built in the Lyra camera frame at that resolution, so the saved K
matches what the inference will see.

Unprojection: for each pixel `(u, v)` with `mask_hw > 0.5`,

```
P_cam_lyra = depth[v, u] · K⁻¹ · [u, v, 1]ᵀ
```

Colours come from the (resized) RGB image. The point set is randomly
subsampled to `--max_points` (default 500_000) before being sent to the
browser, to keep frame rates reasonable.

## Coordinate convention

This is the load-bearing detail of the script.

- **Lyra camera frame:** +X right, +Y up, +Z forward. Identity w2c means
  camera at world origin looking down +Z.
- **Viser camera frame:** OpenCV — +X right, +Y **down**, +Z forward (per
  `ViserScene.add_camera_frustum` docstring: "Like all cameras in the viser
  Python API, frustums follow the OpenCV [+Z forward, +X right, +Y down]
  convention").
- **Viser world up:** +Z up by default. We override it to `-y` so navigation
  treats viser –Y as up (matches the Y-flipped Lyra +Y up).

The two camera conventions differ only by a Y flip and there is no proper
rotation between them, so the bridge is a reflection:

`F = diag(1, -1, 1, 1)` (its own inverse).

- Points displayed in viser: `P_viser_world = F · P_lyra_cam` — i.e. Y is
  flipped.
- Given a viser client camera c2w `C_viser`, the corresponding Lyra
  world-to-camera is:

  ```
  w2c_lyra = F · inv(C_viser) · F
  ```

  At session start the viser camera is programmatically set to position
  `(0, 0, 0)` and orientation `wxyz = (1, 0, 0, 0)`, so `C_viser = I` and
  the first anchor evaluates to `w2c_lyra = I` — i.e. exactly the input
  image's viewpoint.

The "Reset to image view" button re-applies that initial camera state.

Intrinsics never change along the trajectory (no zoom). The K returned by
DA3 is broadcast to all N frames.

## GUI layout (single viser panel)

Built via `server.gui.*`. From top to bottom:

- **Status text** — current anchor count and current viser camera readout
  (position + wxyz), refreshed on a 100 ms timer.
- **Anchors folder** — auto-rebuilt whenever the anchor list changes. Lists
  each anchor as a row:
  - Anchor 0 is fixed: displayed as `0 · (identity, fixed)`. No delete
    button.
  - Anchors 1..n−1: each shows `{i} · pos=(…) wxyz=(…)` plus a per-row
    **Delete** button. Deletes are O(1) in UX — they remove that anchor,
    re-index subsequent ones, and refresh the intervals folder.
- **Record current pose** button — snapshots the viser client's camera
  `(position, wxyz)`, appends to the anchor list, and renders a small
  camera frustum at that pose in the 3D scene for visual feedback.
- **Clear all (keep anchor 0)** button — wipes anchors 1..n−1.
- **Reset to image view** button — resets the viser camera to identity.
- **Intervals folder** — auto-rebuilt whenever anchor count changes. If
  there are `n` anchors there are `n − 1` `gui.add_number(min=1, step=1,
  initial=default_interval)` widgets, labelled `anchor i → anchor i+1`.
  Hidden when `n < 2`.
- **Save destination** — read-only text showing the resolved
  `<scene_dir>/camera.npz` path. Not editable; the script always writes
  there.
- **Preview trajectory** button — runs interpolation in memory and
  animates the viser camera through the resulting w2c list using
  `client.camera` setters with a small sleep between frames (~1/fps).
  Shown only when `n ≥ 2`.
- **Generate & Save** button — runs the interpolation, writes the npz to
  the output path, prints the saved path back into the status text.
  Server keeps running so the user can iterate.

## Interval semantics

Per user spec:

> Total `N = sum(intervals) + 1`. Each interval value `k_i` is the number of
> frames in the segment from anchor `i` to anchor `i+1` *including* anchor
> `i` and *excluding* anchor `i+1`.

So with `n` anchors and intervals `[k_0, k_1, …, k_{n-2}]`:

- Anchor 0 sits at frame index 0.
- Anchor `i` sits at frame index `sum(intervals[:i])`.
- Anchor `n−1` sits at frame index `sum(intervals) = N − 1`.
- Segment `i` contributes `k_i` frames at parameters
  `t = 0/k_i, 1/k_i, 2/k_i, …, (k_i − 1)/k_i` — i.e. anchor `i` is included,
  anchor `i+1` is not (it's the first frame of the next segment, or the
  final tacked-on frame for the last segment).
- The total array has exactly `sum(intervals) + 1` frames, with the final
  frame at parameter `t = 1` of the last segment equal to anchor `n−1`.

Each `k_i` must be `≥ 1`. The GUI enforces this with `min=1` on the number
inputs. If the user enters `0`, the widget snaps back to `1`.

## Interpolation

- **Rotation:** per-segment SLERP between adjacent anchor quaternions.
  Optional `--rot_interp squad` for SQUAD (C¹ continuity across anchors).
  Default is `slerp` because human-recorded anchors are usually fine with
  C⁰ rotation and SQUAD adds failure modes near antipodal samples.
- **Translation:** per-segment **centripetal Catmull-Rom** spline across
  the anchor polyline, with clamped tangents at the endpoints. Reduces to
  linear when there are only 2 anchors. CLI knob `--pos_interp
  {linear,cubic}`, default `cubic`.
- **Intrinsics:** K is repeated N times.

The interpolation is implemented as a pure function
`interpolate_trajectory(anchors_w2c_lyra, intervals, K, rot_mode,
pos_mode) -> (w2cs[N,4,4], Ks[N,3,3])`, with no viser or torch
dependencies — testable in isolation.

## Output format

`np.savez` (uncompressed, to match the inference loader's expectations)
with exactly the keys read by `load_trajectory` in
`lyra2_custom_traj_inference.py:79-97`:

```
w2c            : (N, 4, 4) float32
intrinsics     : (N, 3, 3) float32
image_height   : int                 # target_h
image_width    : int                 # target_w
```

No other keys.

## CLI surface

Mirrors the inference defaults so the produced npz drops straight into
`lyra2_custom_traj_inference.py`. The scene directory is the only
positional argument; everything else is an optional flag.

```
scene_dir                    (positional, required)   e.g. ./assets/scenes/apartment
--resolution                 480,832
--max_points                 500000
--default_interval           30
--rot_interp                 slerp | squad        (default slerp)
--pos_interp                 linear | cubic       (default cubic)
--port                       8080
--share                      (flag; turn on viser's public tunnel)
--da3_model_name             depth-anything/DA3NESTED-GIANT-LARGE-1.1
--da3_model_path_custom      None
--use_moge_scale / --no-use_moge_scale            (default on)
```

The script resolves `input_image_path = <scene_dir>/input.png` and
`output_path = <scene_dir>/camera.npz` internally and errors out at
startup if `input.png` is missing.

## Module layout

Single file `scripts/build_custom_traj_viser.py`, three sections:

1. **`prepare_scene(args) -> (points_xyz, points_rgb, K_33, target_hw)`**
   Resolves `<scene_dir>/input.png`, loads DA3 (+ optional MoGe), runs
   depth on it, applies MoGe LS scale alignment when enabled, unprojects
   to a coloured point cloud in Lyra camera frame, subsamples to
   `max_points`.

2. **`interpolate_trajectory(anchors_w2c, intervals, K, rot_mode,
   pos_mode) -> (w2cs, Ks)`**
   Pure function. SLERP/SQUAD for rotation, linear/Catmull-Rom for
   translation. Honours the interval semantics above. Returns numpy
   float32 arrays.

3. **`run_viser_app(points_xyz, points_rgb, K_33, target_hw, args)`**
   Sets up the viser server, scene, and GUI. Owns the in-memory anchor
   list `anchors: list[tuple[np.ndarray, np.ndarray]]` of `(position,
   wxyz)`. Handles per-anchor delete callbacks, the rebuild-on-change of
   the Anchors and Intervals folders, preview, and save.

## Helper: viser pose → Lyra w2c

Single ~10-line helper `viser_camera_to_lyra_w2c(position, wxyz) ->
np.ndarray[4,4]` that:

1. Builds `C_viser` from `(wxyz, position)` via standard quaternion-to-
   rotation conversion.
2. Returns `F @ inv(C_viser) @ F` where `F = diag(1, -1, 1, 1)`.

Tested implicitly: anchor 0 (identity viser camera) must produce
`w2c_lyra = I` to within 1e-6.

## Out of scope (YAGNI)

- Re-running depth on demand — depth is computed once per session.
- Saving/loading anchor sessions to disk between runs.
- Drag handles on frustums to edit existing anchors. Delete + re-record
  is good enough.
- Varying intrinsics along the trajectory.
- Headless mode — the script is interactive only.

## Risks / open items

- `--share` requires viser's tunnel service; behind a firewall the user
  may need to forward the port manually. Documented in `--help`.
- DA3 + MoGe loading is heavy (several GB of GPU memory). If GPU is
  busy, fall back to CPU for MoGe and document that the first depth
  pass takes longer.
- Catmull-Rom can overshoot when anchors are clustered. The `linear`
  escape hatch covers that case.
