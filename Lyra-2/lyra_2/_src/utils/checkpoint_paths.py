# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve paths to auxiliary checkpoints (VAE, CLIP, T5, LoRA, etc.).

Inference scripts that accept a ``--checkpoint_dir`` flag pointing at the main
model directory typically bundle sibling directories (``vae/``, ``text_encoder/``,
``image_encoder/``, ``lora/``, ``recon/``, ...) under the parent. Those scripts
set ``LYRA2_CHECKPOINTS_ROOT`` to that parent directory so module-level defaults
(e.g. the VAE in ``wan2pt1.py`` or the UMT5 encoder in ``get_t5_emb.py``) can
locate their assets without a hardcoded ``./checkpoints`` relative path.
"""

from __future__ import annotations

import os

_ENV_VAR = "LYRA2_CHECKPOINTS_ROOT"


def get_checkpoints_root() -> str:
    return os.environ.get(_ENV_VAR, "./checkpoints")


def resolve(*rel_parts: str) -> str:
    return os.path.join(get_checkpoints_root(), *rel_parts)


def set_checkpoints_root_from_model_dir(model_dir: str) -> str:
    """Set ``LYRA2_CHECKPOINTS_ROOT`` to the parent of ``model_dir``.

    ``--checkpoint_dir`` points at the main model folder (e.g.
    ``<snapshot>/checkpoints/model``); its parent holds all sibling assets.
    Returns the resolved root.
    """
    root = os.path.dirname(os.path.abspath(os.path.expanduser(model_dir)))
    os.environ[_ENV_VAR] = root
    return root
