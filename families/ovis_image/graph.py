# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 conditioning, packed flow denoising and shifted VAE decoding."""

from pathlib import Path
import numpy as np
import torch


class Precision(torch.nn.Module):
    """Run a component in ``dtype`` behind float32 inputs and outputs.

    The wrapped module already holds its weights in ``dtype``; integer inputs pass as they are.
    """

    def __init__(self, module, dtype):
        super().__init__()
        self.module = module
        self.dtype = dtype

    def forward(self, *inputs):
        if self.dtype == torch.float32:
            return self.module(*inputs)
        inputs = tuple(x.to(self.dtype) if x.is_floating_point() else x for x in inputs)
        return self.module(*inputs).float()


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        positions = torch.arange(284)
        self.register_buffer("causal", positions[None, :] <= positions[:, None])

    def forward(self, input_ids, attention_mask):
        dtype = self.model.dtype
        allowed = self.causal[None, None] & attention_mask[:, None, None, :].bool()
        mask = torch.where(allowed, 0.0, torch.finfo(dtype).min).to(dtype)
        hidden = self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask=mask,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        return (hidden * attention_mask[:, :, None].to(hidden.dtype))[:, 28:, :]


class FixedPosition(torch.nn.Module):
    def __init__(self, original, ids):
        super().__init__()
        cos, sin = original(ids)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, ids):
        return self.cos, self.sin


class RootMeanSquareNorm(torch.nn.Module):
    """Explicit RMS math for the published one-dimensional norms.

    The statistic is taken in fp32 also in bf16 builds; the weight multiplies in the input type.
    """

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.epsilon = original.eps

    def forward(self, hidden):
        dtype = hidden.dtype
        hidden = hidden.float()
        hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.epsilon)
        return hidden.to(dtype) * self.weight


def lower_rms_norms(module):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, RootMeanSquareNorm(child))
        else:
            lower_rms_norms(child)


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_rms_norms(model)
        text = torch.zeros((256, 3))
        text[:, 1] = text[:, 2] = torch.arange(256)
        image = torch.zeros((32, 32, 3))
        image[:, :, 1] = torch.arange(32)[:, None]
        image[:, :, 2] = torch.arange(32)[None, :]
        image = image.reshape(1024, 3)
        model.pos_embed = FixedPosition(model.pos_embed, torch.cat((text, image)))
        self.register_buffer("text_ids", text)
        self.register_buffer("image_ids", image)

    def forward(self, sample, conditioning, timestep):
        packed = sample.reshape(1, 16, 32, 2, 32, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, 1024, 64)
        prediction = self.model(
            hidden_states=packed,
            encoder_hidden_states=conditioning,
            timestep=timestep,
            txt_ids=self.text_ids,
            img_ids=self.image_ids,
            return_dict=False,
        )[0]
        return (
            prediction.reshape(1, 32, 32, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, 64, 64)
        )


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor
        self.shift = model.config.shift_factor

    def forward(self, latents):
        image = self.model.decode(latents / self.scale + self.shift, return_dict=False)[0]
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(module, inputs, names, output, directory: Path, verbose=False, translations=None):
    """Export ``module`` to ONNX and build a strongly typed TensorRT plan.

    ``translations`` (quantized denoisers) exports through the FX exporter, which lowers the
    quantization custom ops to Q/DQ; the plan then keeps detailed layer information.
    """
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    quantized = translations is not None
    options = (
        {"dynamo": True, "opset_version": 23, "custom_translation_table": translations}
        if quantized
        else {"dynamo": False, "opset_version": 17, "do_constant_folding": True}
    )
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
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "ovis_image import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("ovis_image graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quantized:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("ovis_image TensorRT component build failed")
    return bytes(plan)


def compile_schedules(scheduler):
    # 512x512 -> 1024 packed latent positions; preserve the published dynamic shift.
    config = scheduler.config
    slope = (config.max_shift - config.base_shift) / (
        config.max_image_seq_len - config.base_image_seq_len
    )
    mu = slope * 1024 + config.base_shift - slope * config.base_image_seq_len
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count, sigmas=np.linspace(1.0, 1 / count, count), mu=mu)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": (scheduler.timesteps.float() / 1000).tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
