# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 weight quantization of the Hunyuan A13B decoder, computed while the plans are built.

``quantization="fp8"`` stores the decoder linears of the pinned BF16 checkpoint as FP8
e4m3 weights with one per-tensor scale ``max(abs(W)) / 448``, computed from the BF16
weights during the build. Activations stay BF16 (W8A16), so no calibration data or
stored scale file is needed. Nothing derived from the checkpoint is stored in the
repository.

Layer list: ``tencent/Hunyuan-A13B-Instruct-FP8`` quantizes every decoder linear except
the router. The family follows that list: q/k/v, the attention output, the shared expert
gate/up/down and the 64 routed experts gate/up/down of all 32 layers. The routed experts
of a layer share one scale per projection. The embedding, the routers, the norms and the
tied ``lm_head`` stay unquantized. The published checkpoint also quantizes activations
with static scales; TensorRT has no FP8 kernel for the one-row products of the gathered
routed experts, which hold about 97 % of the decoder weights, so activations stay BF16.
"""

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0


def is_quantized(name):
    """Decoder linears are quantized; the router and the tied output head are not."""
    return name.startswith("model.layers.") and not name.endswith(".gate.wg")


def _float32(weight):
    weight = np.ascontiguousarray(weight)
    if weight.dtype == ml_dtypes.bfloat16:
        return (weight.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return weight.astype(np.float32)


def quantize_weight(weight):
    """BF16 weight as FP8 e4m3 bytes (uint8) and its per-tensor scale ``amax / 448``."""
    import torch

    tensor = torch.from_numpy(_float32(weight))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("hunyuan_moe FP8 weight quantization needs a finite positive amax")
    scale = amax / FP8_E4M3_MAX
    codes = (tensor / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).cpu().numpy(), scale


def expert_grid(weights):
    """Experts ``[E, out, in]`` as FP16 values on the FP8 grid and their shared scale.

    TensorRT refuses a Gather on FP8 constants. The family gathers this FP16 grid and
    quantizes it with scale 1.0; TensorRT moves that Quantize onto the constant, so the
    plan stores the experts as FP8.
    """
    import torch

    codes, scale = quantize_weight(np.stack(weights))
    grid = torch.from_numpy(codes).view(torch.float8_e4m3fn).to(torch.float16).numpy()
    return grid, scale
