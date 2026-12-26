# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Penultimate Qwen2-VL features, full video denoising and Magvit decoding.

Each graph computes in the type of its module parameters (BF16 or FP32) and reads and
writes FP32 tensors, so the runtime does not depend on the build precision. In BF16
the normalization statistics and the rotary embedding run in FP32 and are cast back,
as in the Diffusers and Transformers BF16 models.
"""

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
        dtype = self.model.dtype
        allowed = self.causal[None, None] & attention_mask[:, None, None, :].bool()
        mask = torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)
        # The public non-generating Qwen2-VL forward uses sequential positions
        # for padding too; EasyAnimate retains all penultimate-layer rows.
        return (
            self.model(
                input_ids=input_ids.to(torch.int64),
                attention_mask=mask,
                position_ids=self.positions,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            .hidden_states[-2]
            .float()
        )


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit FP32 RMS math, including affine-free attention norms; the result keeps the input type."""

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps if original.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, hidden):
        values = hidden.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.epsilon)
        normalized = normalized.to(hidden.dtype)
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
        dtype = self.model.dtype
        # The published pipeline passes all 256 text rows without a denoiser mask.
        prediction = self.model(
            sample.to(dtype),
            timestep,
            encoder_hidden_states=conditioning.to(dtype),
            return_dict=False,
        )[0]
        return prediction.float()


class GroupNorm(torch.nn.Module):
    """Export the decoder's group mean and variance explicitly in FP32; the result keeps the input type."""

    def __init__(self, original):
        super().__init__()
        self.num_groups = original.num_groups
        self.epsilon = original.eps
        self.weight = original.weight
        self.bias = original.bias

    def forward(self, hidden):
        dtype = hidden.dtype
        hidden = hidden.float()
        groups = hidden.reshape(hidden.shape[0], self.num_groups, -1)
        centered = groups - groups.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.epsilon)
        normalized = normalized.reshape(hidden.shape)
        if self.weight is None:
            return normalized.to(dtype)
        affine_shape = (1, -1, *((1,) * (hidden.ndim - 2)))
        return (
            normalized * self.weight.float().view(affine_shape)
            + self.bias.float().view(affine_shape)
        ).to(dtype)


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
        latents = (latents / self.scale).to(self.model.dtype)
        video = self.model.decode(latents, return_dict=False)[0].float()
        return (video / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 4, 1)


def export_plan(
    module, inputs, names, output, directory: Path, verbose=False, quantized=False, edit=None
):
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
    # ``edit`` changes the parsed network and returns host buffers it must outlive.
    keep_alive = edit(network) if edit else None
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quantized:
        # Kernel names in the engine inspector show which projections run in FP8 or FP4.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    del keep_alive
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
