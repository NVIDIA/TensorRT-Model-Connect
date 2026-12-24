# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic TensorRT graph parity against the PyTorch EoMT models (GPU/TRT).

Verifies both unmasked inference (`attn_mask_probs = 0`, matching `coco_panoptic_eomt_large_640`)
and deterministic masked attention (`attn_mask_probs = 1`), as well as `num_register_tokens = 0`.
"""

from __future__ import annotations

import numpy as np
import pytest

from families.eomt.config import EomtConfig
from families.eomt.model import _build_engine
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt_fp32(
    plan: bytes, pixel_values: np.ndarray, output_shape: tuple[int, ...]
) -> np.ndarray:
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    inp = torch.from_numpy(np.ascontiguousarray(pixel_values)).to(
        device="cuda", dtype=torch.float32
    )
    out = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    context.set_tensor_address("pixel_values", inp.data_ptr())
    context.set_tensor_address("semantic_scores", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out.cpu().numpy()


@covers_variant(precision="fp32")
@pytest.mark.parametrize(
    "attn_probs,num_registers,dinov3",
    [
        ([0.0, 0.0], 2, False),
        ([1.0, 1.0], 2, False),
        ([0.0, 1.0], 0, False),
        ([0.0, 1.0], 2, True),
    ],
    ids=["unmasked-reg2", "masked-reg2", "mixed-reg0", "dinov3-mixed-reg2"],
)
def test_synthetic_trt_graph_matches_pytorch_reference(
    attn_probs: list[float], num_registers: int, dinov3: bool
) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import EomtConfig as HfEomtConfig
    from transformers import (
        AutoModelForUniversalSegmentation,
        EomtDinov3Config,
    )

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(42)

        reference_config = EomtDinov3Config if dinov3 else HfEomtConfig
        mlp_config = {"intermediate_size": 96} if dinov3 else {"mlp_ratio": 4}
        hf_cfg = reference_config(
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            hidden_act="gelu",
            image_size=32,
            patch_size=8,
            num_channels=3,
            layer_norm_eps=1e-6,
            num_queries=6,
            num_register_tokens=num_registers,
            num_blocks=2,
            num_upscale_blocks=2,
            id2label={0: "person", 1: "car", 2: "road"},
            label2id={"person": 0, "car": 1, "road": 2},
            **mlp_config,
        )
        ref_model = (
            AutoModelForUniversalSegmentation.from_config(hf_cfg)
            .to(device="cuda", dtype=torch.float32)
            .eval()
        )
        with torch.no_grad():
            ref_model.attn_mask_probs.copy_(
                torch.tensor(attn_probs, device="cuda", dtype=torch.float32)
            )
            if dinov3:
                for layer in ref_model.layers:
                    layer.attention.q_proj.weight.normal_(std=0.15)
                    layer.attention.k_proj.weight.normal_(std=0.15)

        eomt_cfg = EomtConfig(
            image_size=32,
            patch_size=8,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            mlp_ratio=4.0,
            layer_norm_eps=1e-6,
            num_queries=6,
            num_register_tokens=num_registers,
            num_blocks=2,
            num_upscale_blocks=2,
            shortest_edge=32,
            longest_edge=32,
            rescale_factor=1.0 / 255.0,
            image_mean=(0.485, 0.456, 0.406),
            image_std=(0.229, 0.224, 0.225),
            labels=("person", "car", "road"),
            intermediate_size=96 if dinov3 else None,
            rope_theta=100.0 if dinov3 else None,
        )
        weights = {
            k: v.detach().cpu().numpy().astype(np.float32, copy=True)
            for k, v in ref_model.state_dict().items()
            if k != "criterion.empty_weight"
        }
        plan = _build_engine(weights, eomt_cfg, verbose=False, precision="fp32")

        rng = np.random.default_rng(123)
        pixel_values = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
        actual = _run_trt_fp32(plan, pixel_values, (1, 3, 32, 32))

        with torch.no_grad():
            out = ref_model(pixel_values=torch.from_numpy(pixel_values).to("cuda"))
            masks_up = F.interpolate(out.masks_queries_logits, size=(32, 32), mode="bilinear")
            class_probs = out.class_queries_logits.softmax(dim=-1)[..., :-1]
            mask_probs = masks_up.sigmoid()
            expected = torch.einsum("bqc, bqhw -> bchw", class_probs, mask_probs).cpu().numpy()

        max_abs = float(np.max(np.abs(actual - expected)))
        assert np.all(np.isfinite(actual))
        assert max_abs < 1e-4, f"max_abs={max_abs}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
