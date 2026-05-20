# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""
Single-image -> single video with a user-selected preset camera trajectory.

Unlike lyra2_zoomgs_inference (which always produces zoom-in + zoom-out clips and
combines them), this script emits exactly ONE video along the chosen preset
trajectory. Unlike lyra2_custom_traj_inference, no custom trajectory .npz file
is required — the trajectory is built from the preset name at runtime using the
same builder as the zoom script (`build_camera_trajectory`).
"""

from __future__ import annotations

import argparse
import gc
import os

import cv2
import torch

from lyra_2._ext.imaginaire.utils import log, misc
from lyra_2._ext.imaginaire.visualize.video import save_img_or_video
from lyra_2._src.inference.lyra2_ar_inference import save_output
from lyra_2._src.inference.camera_traj_utils import CAMERA_TRAJECTORY_CHOICES
from lyra_2._src.inference.lyra2_zoomgs_inference import (
    _da3_infer_depth_intrinsics_single,
    _fit_ground_normal_from_depth,
    _generate_one_direction,
    _build_image_list,
    _apply_dmd_defaults,
)
from lyra_2._src.utils.checkpoint_paths import set_checkpoints_root_from_model_dir
from lyra_2._src.utils.model_loader import load_model_from_checkpoint

torch.enable_grad(False)
torch.backends.cudnn.enabled = False


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-image -> single video with a preset camera trajectory."
    )
    # Input
    parser.add_argument("--input_image_path", type=str, required=True,
                        help="Path to a single image or a folder of images.")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--sample_start_idx", type=int, default=0)
    parser.add_argument("--sample_id", type=int, default=None,
                        help="Run only the sample at this index (0-based). "
                             "Overrides --num_samples and --sample_start_idx.")
    parser.add_argument("--prompt", type=str, default="",
                        help="Optional explicit prompt applied to ALL images.")
    parser.add_argument("--prompt_dir", type=str, default=None,
                        help="Directory containing per-image .txt caption files. "
                             "Each file should be named <image_stem>.txt.")
    parser.add_argument("--prompt_suffix", type=str, default="")

    # Model and generation
    parser.add_argument("--experiment", type=str, default="lyra_framepack_spatial")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/model")
    parser.add_argument("--output_path", type=str, default="inference/lyra2_preset_traj")
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--num_sampling_step", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--num_frames", type=int, default=161,
                        help="Number of frames to generate. Must be of the form 1+80k "
                             "(e.g. 81, 161, 241) to align with AR chunk boundaries.")
    parser.add_argument("--resolution", type=str, default="480,832", help="H,W")
    parser.add_argument("--context_parallel_size", type=int, default=1)
    # Defaults for --lora_paths and --da3_model_path_custom are resolved after
    # parsing, relative to the parent of --checkpoint_dir.
    parser.add_argument("--lora_paths", type=str, nargs="+", default=None)
    parser.add_argument("--lora_weights", type=float, nargs="+", default=[0.4, 0.4])
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--offload_when_prompt", action="store_true")

    # Camera trajectory (preset)
    parser.add_argument("--trajectory", type=str, default="horizontal_zoom",
                        choices=list(CAMERA_TRAJECTORY_CHOICES),
                        help="Preset camera trajectory name.")
    parser.add_argument("--direction", type=str, default="right",
                        choices=["left", "right", "up", "down"],
                        help="Trajectory direction (semantics depend on trajectory type; "
                             "for horizontal_zoom: right=forward, left=backward).")
    parser.add_argument("--strength", type=float, default=0.5,
                        help="Trajectory magnitude (e.g. translation distance / zoom amount).")
    parser.add_argument("--orbit_radius_scale", type=float, default=1.0,
                        help="For orbit_horizontal/orbit_vertical only: scales BOTH the orbit "
                             "radius and the orbit-center distance by this factor times the "
                             "center-pixel depth. 1.0 (default) orbits around the subject at "
                             "the auto depth; <1 = tighter orbit around a closer point; >1 = "
                             "wider orbit around a farther point. The start frame is always "
                             "the input view, and a full 2*pi sweep returns there exactly.")

    # Optional extras shared with zoom script
    parser.add_argument("--ground_plane_align", action="store_true",
                        help="Fit a ground plane from depth and move camera parallel to it.")
    parser.add_argument("--ground_plane_bottom_frac", type=float, default=0.4)
    parser.add_argument("--upward_shift", type=float, default=0.0,
                        help="Extra linear upward shift along the ground normal. "
                             "Requires --ground_plane_align.")
    parser.add_argument("--upward_ratio", type=float, default=0.0,
                        help="Ratio of upward tilt added to backward motion "
                             "(only has effect for backward/zoom-out-like trajectories).")

    # Depth backend
    parser.add_argument("--use_moge_scale", action=argparse.BooleanOptionalAction, default=True,
                        help="Align DA3 depth to MoGe scale during seeding (default: True).")
    parser.add_argument("--depth_backend", type=str, default="da3", choices=["da3"])
    parser.add_argument("--da3_model_name", type=str, default="depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--da3_model_path_custom", type=str, default=None)
    parser.add_argument("--da3_frame_interval", type=int, default=8)
    parser.add_argument("--da3_max_history_frames", type=int, default=10)
    parser.add_argument("--da3_include_ar_chunk_last_frames", action="store_true")
    parser.add_argument("--da3_use_predicted_pose", action="store_true")
    parser.add_argument("--da3_predicted_pose_continuation", action="store_true")

    # DMD distillation (4-step fast inference)
    parser.add_argument("--use_dmd", action="store_true",
                        help="Enable DMD fast inference (loads DMD LoRA, 4-step scheduler).")

    # Misc flags consumed by run_lyra2_sample internals
    parser.add_argument("--ablate_same_t5", action="store_true")
    parser.add_argument("--use_dmd_scheduler", action="store_true")
    parser.add_argument("--warp_chunk_size", type=int, default=None)
    parser.add_argument("--num_retrieval_views", type=int, default=1)
    parser.add_argument("--disable_cache_update", action="store_true")
    parser.add_argument("--multiview_ids", type=int, nargs="+", default=None)
    parser.add_argument("--offload_da3_diffusion", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    process_group = None
    if args.context_parallel_size > 1:
        import imaginaire
        from megatron.core import parallel_state
        imaginaire.utils.distributed.init()
        parallel_state.initialize_model_parallel(context_parallel_size=args.context_parallel_size)
        process_group = parallel_state.get_context_parallel_group()

    os.makedirs(args.output_path, exist_ok=True)
    misc.set_random_seed(seed=args.seed, by_rank=True)

    checkpoints_root = set_checkpoints_root_from_model_dir(args.checkpoint_dir)
    _apply_dmd_defaults(args, checkpoints_root)

    if args.lora_paths is None:
        args.lora_paths = [
            os.path.join(checkpoints_root, "lora", "realism_boost.safetensors"),
            os.path.join(checkpoints_root, "lora", "detail_enhancer.safetensors"),
        ]
    if args.da3_model_path_custom is None:
        args.da3_model_path_custom = os.path.join(checkpoints_root, "recon", "model.pt")

    negative_prompt_data = torch.load(
        os.path.join(checkpoints_root, "text_encoder", "negative_prompt.pt"),
        map_location="cpu",
        weights_only=False,
    )

    experiment_opts = [
        "model.config.use_mp_policy_fsdp=False",
        "model.config.keep_original_net_dtype=False",
    ]
    if args.lora_paths:
        experiment_opts += ["model.config.net.postpone_checkpoint=True"]
    model, config = load_model_from_checkpoint(
        config_file="lyra_2/_src/configs/config.py",
        experiment_name=args.experiment,
        checkpoint_path=args.checkpoint_dir,
        enable_fsdp=False,
        instantiate_ema=False,
        load_ema_to_reg=False,
        experiment_opts=experiment_opts,
    )
    if args.lora_paths:
        lora_names = []
        for lora_path in args.lora_paths:
            lora_name = model.load_lora_weights(lora_path)
            lora_names.append(lora_name)
        model.set_weights_and_activate_adapters(lora_names, args.lora_weights)
        if hasattr(model, "net") and hasattr(model.net, "enable_selective_checkpoint"):
            model.net.enable_selective_checkpoint(model.net.sac_config, model.net.blocks)

    desired_dtype = model.tensor_kwargs.get("dtype", None)
    desired_device = model.tensor_kwargs.get("device", None)
    if desired_dtype is not None:
        model.net = model.net.to(device=desired_device, dtype=desired_dtype)
        log.info(f"Casted model.net to dtype={desired_dtype}", rank0_only=True)

    assert getattr(model.config, "important_start", True) is True
    assert getattr(model.config, "encode_video_from_start", True) is True
    assert not getattr(model.config, "use_hd_map_cond", False)

    model.eval()
    if args.context_parallel_size > 1:
        model.net.enable_context_parallel(process_group)

    if args.warp_chunk_size is not None:
        model.config.warp_chunk_size = args.warp_chunk_size
        model.warp_chunk_size = args.warp_chunk_size

    target_h, target_w = [int(x) for x in args.resolution.split(",")]

    from lyra_2._src.inference.depth_utils import load_da3_model
    da3_device = model.tensor_kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    da3_model = load_da3_model(
        da3_model_name=args.da3_model_name,
        da3_model_path_custom=args.da3_model_path_custom,
        device=da3_device,
    )
    da3_model.eval()

    moge_model = None
    if args.use_moge_scale:
        from lyra_2._src.inference.depth_utils import load_moge_model
        moge_device = model.tensor_kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        moge_model = load_moge_model(moge_device)
        moge_model.eval()
        log.info("MoGe model loaded for depth scale alignment.", rank0_only=True)

    all_image_paths = _build_image_list(args.input_image_path)
    if args.sample_id is not None:
        if args.sample_id < 0 or args.sample_id >= len(all_image_paths):
            raise IndexError(
                f"--sample_id {args.sample_id} out of range [0, {len(all_image_paths) - 1}]"
            )
        image_paths = [all_image_paths[args.sample_id]]
    else:
        image_paths = all_image_paths[args.sample_start_idx:args.sample_start_idx + args.num_samples]

    videos_dir = os.path.join(args.output_path, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    for img_idx, img_path in enumerate(image_paths):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        per_image_dir = os.path.join(args.output_path, base_name)
        os.makedirs(per_image_dir, exist_ok=True)

        out_video_path = os.path.join(videos_dir, f"{base_name}.mp4")
        if os.path.exists(out_video_path):
            log.info(f"Skipping {img_path} (video already exists at {out_video_path})", rank0_only=True)
            continue

        log.info(f"Processing [{img_idx}]: {img_path}", rank0_only=True)
        misc.set_random_seed(seed=args.seed, by_rank=True)

        bgr = cv2.imread(img_path)
        if bgr is None:
            log.error(f"Cannot read: {img_path}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_t = torch.from_numpy(rgb)

        log.info("Running DA3 single-image depth...", rank0_only=True)
        image_chw01, depth_hw, K_33, mask_hw = _da3_infer_depth_intrinsics_single(
            da3_model=da3_model,
            img_rgb_uint8=rgb_t,
            target_hw=(target_h, target_w),
        )
        H, W = image_chw01.shape[-2:]

        if args.use_moge_scale and moge_model is not None:
            log.info("Aligning DA3 depth to MoGe scale...", rank0_only=True)
            from lyra_2._src.inference.depth_utils import moge_infer_depth_intrinsics

            moge_model.to(desired_device)
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                _, moge_depth_hw, _, moge_mask_hw = moge_infer_depth_intrinsics(
                    moge_model, rgb_t,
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
                    log.info(f"Global inverse-depth scale factor: {scale.item()}", rank0_only=True)
                    if scale > 1e-6:
                        depth_hw = depth_hw / scale.to(depth_hw.device)
                    else:
                        log.warning(f"Scale too small ({scale.item()}), skipping alignment.", rank0_only=True)
                else:
                    log.warning("Denominator too small for LS scale alignment.", rank0_only=True)
            else:
                log.warning("Not enough overlapping valid pixels for scale alignment.", rank0_only=True)

            moge_model.cpu()
            del moge_depth_hw, moge_mask_hw, da3_d, da3_m
            torch.cuda.empty_cache()
            gc.collect()

        img_bchw = image_chw01.to(device=desired_device) * 2.0 - 1.0

        if args.prompt:
            caption = args.prompt
            log.info(f"Using provided prompt: {caption}", rank0_only=True)
        elif args.prompt_dir:
            txt_path = os.path.join(args.prompt_dir, f"{base_name}.txt")
            if not os.path.isfile(txt_path):
                log.error(f"Caption file not found: {txt_path}")
                continue
            with open(txt_path, "r") as f:
                caption = f.read().strip()
            log.info(f"Loaded caption from {txt_path}: {caption}", rank0_only=True)
        else:
            raise RuntimeError(
                "No caption source specified. Use --prompt or --prompt_dir."
            )

        if args.prompt_suffix:
            caption = caption.rstrip() + " " + args.prompt_suffix

        from lyra_2._src.inference.get_t5_emb import get_umt5_embedding, get_umt5_embedding_offloaded
        if args.offload_when_prompt:
            t5 = get_umt5_embedding_offloaded(caption, device=desired_device).to(dtype=desired_dtype)
        else:
            t5 = get_umt5_embedding(caption, device=desired_device).to(dtype=desired_dtype)
        if t5.dim() == 2:
            t5 = t5.unsqueeze(0)
        elif t5.dim() == 3 and t5.shape[0] != 1:
            t5 = t5[:1]
        neg_t5 = misc.to(negative_prompt_data["t5_text_embeddings"], **model.tensor_kwargs)

        ground_normal = None
        if args.ground_plane_align:
            ground_normal = _fit_ground_normal_from_depth(
                depth_hw, K_33, mask_hw,
                bottom_frac=args.ground_plane_bottom_frac,
            )
            if ground_normal is None:
                log.warning("Ground plane fitting failed, using original trajectory.", rank0_only=True)

        log.info(
            f"=== Generating video (traj={args.trajectory} dir={args.direction} "
            f"str={args.strength} N={args.num_frames}) ===",
            rank0_only=True,
        )
        result = _generate_one_direction(
            model=model,
            args=args,
            img_bchw=img_bchw,
            depth_hw=depth_hw,
            mask_hw=mask_hw,
            K_33=K_33,
            t5_embeddings=t5,
            neg_t5_embeddings=neg_t5,
            trajectory=args.trajectory,
            direction=args.direction,
            strength=args.strength,
            N=args.num_frames,
            da3_model=da3_model,
            process_group=process_group,
            log_prefix=base_name,
            ground_normal_cam=ground_normal,
            upward_shift=args.upward_shift,
            zoom_out_upward_ratio=args.upward_ratio,
        )

        if result is None:
            log.warning(f"Generation failed for {img_path}", rank0_only=True)
            continue

        vid_stem = os.path.join(per_image_dir, "video")
        to_show = []
        if result.get("warp_video") is not None:
            to_show.append(result["warp_video"])
        to_show.append(result["video"])
        save_output(to_show, vid_stem + ".mp4")
        log.info(f"Saved per-image video: {vid_stem}.mp4", rank0_only=True)

        video_01 = (result["video"][0].clamp(-1, 1) * 0.5 + 0.5).float().cpu()
        save_img_or_video(video_01, out_video_path.replace(".mp4", ""), fps=args.fps)
        log.info(f"Saved video: {out_video_path}", rank0_only=True)

        del video_01
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if args.context_parallel_size > 1:
        from megatron.core import parallel_state
        parallel_state.destroy_model_parallel()
        try:
            import torch.distributed as dist
            dist.destroy_process_group()
        except Exception:
            pass

    log.info("Done.", rank0_only=True)
