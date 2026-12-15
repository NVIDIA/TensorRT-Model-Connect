# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Penultimate Qwen2-VL features, full video denoising and Magvit decoding."""

from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        positions = torch.arange(256)
        self.register_buffer("positions", positions[None, None].expand(3, 1, -1))
        self.register_buffer("causal", positions[None, :] <= positions[:, None])

    def forward(self, input_ids, attention_mask):
        allowed = self.causal[None, None] & attention_mask[:, None, None, :].bool()
        mask = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)
        # The public non-generating Qwen2-VL forward uses sequential positions
        # for padding too; EasyAnimate retains all penultimate-layer rows.
        return self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask=mask,
            position_ids=self.positions,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-2]


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        normalized = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.epsilon)
        return normalized if self.weight is None else normalized * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class FixedRotary(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        cos, sin = original(torch.zeros((1, 16, 3, 32, 32)))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, hidden):
        return self.cos, self.sin


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_rms_norms(model)
        model.rope_embedding = FixedRotary(model.rope_embedding)

    def forward(self, sample, conditioning, timestep):
        # The published pipeline passes all 256 text rows without a denoiser mask.
        return self.model(sample, timestep, encoder_hidden_states=conditioning, return_dict=False)[
            0
        ]


class GroupNorm(torch.nn.Module):
    """Export the decoder's FP32 group mean and variance explicitly."""

    def __init__(self, original):
        super().__init__()
        self.num_groups = original.num_groups
        self.epsilon = original.eps
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, hidden):
        groups = hidden.reshape(hidden.shape[0], self.num_groups, -1)
        centered = groups - groups.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.epsilon)
        normalized = normalized.reshape(hidden.shape)
        if self.weight is None:
            return normalized
        affine_shape = (1, -1, *((1,) * (hidden.ndim - 2)))
        return normalized * self.weight.view(affine_shape) + self.bias.view(affine_shape)


def lower_group_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.GroupNorm):
            setattr(module, name, GroupNorm(child))
        else:
            lower_group_norms(child)


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor
        lower_group_norms(model)

    def forward(self, latents):
        video = self.model.decode(latents / self.scale, return_dict=False)[0]
        return (video / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)


def export_plan(module, inputs, names, output, directory: Path, verbose=False):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "easyanimate import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("easyanimate graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("easyanimate TensorRT component build failed")
    return bytes(plan)


def compile_schedules(scheduler):
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count, mu=1.0)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": scheduler.timesteps.float().tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
