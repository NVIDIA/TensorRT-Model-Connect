# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete text encoders, row posterior, guided flow and query decoding."""

import gc
import math
from pathlib import Path
import numpy as np
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model, *, pooled=False):
        super().__init__()
        self.model = model
        self.pooled = pooled

    def forward(self, input_ids):
        # The original pipeline passes no padding mask to either encoder.
        result = self.model(input_ids=input_ids.long(), return_dict=True)
        return result.pooler_output if self.pooled else result.last_hidden_state


class EncodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        posterior = self.model.encode(image, return_dict=False)[0]
        return torch.cat((posterior.mean, posterior.std), dim=1)


class FixedPositions(torch.nn.Module):
    def __init__(self, original, ids):
        super().__init__()
        cos, sin = original(ids)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, ids):
        return self.cos, self.sin


class FixedTimesteps(torch.nn.Module):
    def __init__(self, original, device):
        super().__init__()
        half = original.num_channels // 2
        self.flip = original.flip_sin_to_cos
        self.scale = original.scale
        exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=device)
        self.register_buffer(
            "frequencies", torch.exp(exponent / (half - original.downscale_freq_shift))
        )

    def forward(self, time):
        phase = (time[:, None].float() * self.frequencies[None]) * self.scale
        sin, cos = torch.sin(phase), torch.cos(phase)
        return torch.cat((cos, sin) if self.flip else (sin, cos), dim=-1)


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        exact = hidden.float()
        normalized = exact * torch.rsqrt(exact.square().mean(-1, keepdim=True) + self.epsilon)
        normalized = normalized.to(hidden.dtype)
        return normalized if self.weight is None else normalized * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model, resolution=384, text_tokens=512):
        super().__init__()
        self.model = model
        lower_rms_norms(model)
        device = next(model.time_text_embed.parameters()).device
        side = resolution // 16
        ids = torch.zeros(2, side, side * 2, 3, device=device)
        ids[..., 0] = torch.arange(1, 3, device=device)[:, None, None]
        ids[..., 1] = torch.arange(side, device=device)[None, :, None]
        ids[..., 2] = torch.arange(side * 2, device=device)[None, None, :]
        self.register_buffer("image_ids", ids.reshape(-1, 3))
        self.register_buffer("text_ids", torch.zeros(text_tokens, 3, device=device))
        all_ids = torch.cat((self.text_ids, self.image_ids))
        model.pos_embed = FixedPositions(model.pos_embed, all_ids)
        model.time_text_embed.time_proj = FixedTimesteps(model.time_text_embed.time_proj, device)

    def forward(self, sample, conditioning, pooled, timestep, guidance):
        return self.model(
            hidden_states=sample,
            encoder_hidden_states=conditioning,
            pooled_projections=pooled,
            timestep=timestep,
            guidance=guidance,
            txt_ids=self.text_ids,
            img_ids=self.image_ids,
            return_dict=False,
        )[0]


class Precision(torch.nn.Module):
    """Feed a model loaded in ``dtype``; floating inputs and the output stay FP32."""

    def __init__(self, module, dtype):
        super().__init__()
        self.module = module
        self.dtype = dtype

    def forward(self, *inputs):
        inputs = [value.to(self.dtype) if value.is_floating_point() else value for value in inputs]
        return self.module(*inputs).float()


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor
        self.shift = model.config.shift_factor

    def forward(self, latents):
        image = self.model.decode(latents / self.scale + self.shift, return_dict=False)[0]
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(
    module, inputs, names, output, directory: Path, *, verbose=False, translations=None
):
    """Export ``module`` to ONNX and build one plan.

    ``translations`` (the FP8 custom ops) selects the dynamo exporter, which lowers
    them to QuantizeLinear / DequantizeLinear; the plan then keeps detailed layer
    information so the FP8 kernels can be inspected.
    """
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    if translations is None:
        options = {"opset_version": 17, "dynamo": False, "do_constant_folding": True}
    else:
        options = {"opset_version": 23, "dynamo": True, "custom_translation_table": translations}
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
            external_data=True,
            **options,
        )
    del module
    gc.collect()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "visualcloze import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("visualcloze graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if translations is not None:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("visualcloze TensorRT component build failed")
    return memoryview(plan)


def compile_schedules(scheduler):
    # Two 384x768 rows contain 2304 packed image tokens.
    cfg = scheduler.config
    mu = cfg.base_shift + (2304 - cfg.base_image_seq_len) * (cfg.max_shift - cfg.base_shift) / (
        cfg.max_image_seq_len - cfg.base_image_seq_len
    )
    result = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count, sigmas=np.linspace(1.0, 1 / count, count), mu=mu)
        result.append(
            {
                "time": (scheduler.timesteps.float() / 1000).tolist(),
                "delta": (scheduler.sigmas[1:] - scheduler.sigmas[:-1]).float().tolist(),
            }
        )
    return result
