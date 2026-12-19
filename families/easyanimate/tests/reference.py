# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the frozen publisher oracle without the production weight adapter."""

import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE = json.loads(Path(__file__).with_name("reference-source.json").read_text(encoding="utf-8"))
REVISION = SOURCE["revision"]


def load_pipeline(checkpoint):
    reference = os.environ.get("TRTMC_REFERENCE_SOURCE_DIR") or os.environ.get(
        "TRTMC_EASYANIMATE_REFERENCE_ROOT"
    )
    if not reference:
        raise ValueError("EasyAnimate requires the pinned reference checkout")
    source = Path(reference).resolve()
    git = ["git", "-c", f"safe.directory={source}", "-C", str(source)]
    actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if (
        actual != REVISION
        or subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
    ):
        raise ValueError(
            "EasyAnimate oracle requires an unmodified publisher checkout at " + REVISION
        )
    sys.path.insert(0, str(source))
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen2VLForConditionalGeneration
    from diffusers import FlowMatchEulerDiscreteScheduler
    from easyanimate.models import AutoencoderKLMagvit, EasyAnimateTransformer3DModel
    from easyanimate.pipeline.pipeline_easyanimate import EasyAnimatePipeline

    def original_component(cls, folder):
        directory = checkpoint / folder
        with init_empty_weights():
            model = cls.from_config(json.loads((directory / "config.json").read_text()))
        # Load the original parameter names directly. Missing, unexpected or
        # mismatched weights fail instead of initializing replacement tensors.
        state = load_file(directory / "diffusion_pytorch_model.safetensors")
        model.load_state_dict(
            {key: value.float() for key, value in state.items()}, strict=True, assign=True
        )
        return model.eval()

    pipeline = EasyAnimatePipeline(
        vae=original_component(AutoencoderKLMagvit, "vae"),
        transformer=original_component(EasyAnimateTransformer3DModel, "transformer"),
        text_encoder=Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint / "text_encoder", local_files_only=True, torch_dtype=torch.float32
        ),
        tokenizer=AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True),
        text_encoder_2=None,
        tokenizer_2=None,
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            checkpoint / "scheduler", local_files_only=True
        ),
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline
