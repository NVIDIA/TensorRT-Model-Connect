# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete DreamLite generation components and build-time import adapter."""

from pathlib import Path
import numpy as np
import torch


def load_pipeline(directory, dtype=torch.float32):
    from diffusers import (
        DreamLitePipeline,
        DreamLiteUNetModel,
        AutoencoderTiny,
        FlowMatchEulerDiscreteScheduler,
    )
    from transformers import Qwen3VLForConditionalGeneration, Qwen2TokenizerFast, Qwen3VLProcessor

    # The checkpoint's UNet library points to the original dreamlite package.
    # Load its same named official Diffusers implementation explicitly.
    return DreamLitePipeline(
        unet=DreamLiteUNetModel.from_pretrained(
            directory / "unet", local_files_only=True, torch_dtype=dtype
        ),
        vae=AutoencoderTiny.from_pretrained(
            directory / "vae", local_files_only=True, torch_dtype=dtype
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            directory / "scheduler", local_files_only=True
        ),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
            directory / "text_encoder", local_files_only=True, dtype=dtype
        ),
        tokenizer=Qwen2TokenizerFast.from_pretrained(
            directory / "tokenizer", local_files_only=True
        ),
        processor=Qwen3VLProcessor.from_pretrained(directory / "processor", local_files_only=True),
    )


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dtype = model.dtype

    def forward(self, input_ids):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        mask = torch.where(
            positions[None, :] <= positions[:, None], 0.0, torch.finfo(self.dtype).min
        ).to(self.dtype)[None, None]
        state = self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask=mask,
            position_ids=positions[None],
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        # The conditioning output stays fp32; the backbone runs in its own type.
        return state[:, 34:].float()


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dtype = model.dtype
        self.register_buffer("size", torch.tensor([[512.0, 512.0]], dtype=self.dtype))

    def forward(self, sample, conditioning, timestep):
        # Engine inputs and the prediction stay fp32; the UNet runs in its own type.
        sample = sample.to(self.dtype)
        model_input = torch.cat((sample, torch.zeros_like(sample)), dim=3)
        mask = torch.ones((1, conditioning.shape[1]), dtype=torch.int32, device=sample.device)
        return self.model(
            model_input,
            timestep=timestep,
            encoder_hidden_states=conditioning.to(self.dtype),
            encoder_attention_mask=mask,
            added_cond_kwargs={"time_ids": self.size},
            return_dict=False,
        )[0][..., :64].float()


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents):
        image = self.model.decode(latents.to(self.model.dtype), return_dict=False)[0].float()
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(
    module, inputs, names, output, directory: Path, *, mode, verbose=False, rewrite=None
):
    """Export ``module`` to ONNX and build a strongly typed plan; ``rewrite`` may edit the network."""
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
            dynamic_axes=(
                {"input_ids": {1: "input_length"}, output: {1: "text_length"}}
                if mode == "text"
                else {"conditioning": {1: "text_length"}}
                if mode == "denoiser"
                else None
            ),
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
            "dreamlite import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("dreamlite graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if rewrite is not None:
        # Keep the default profiling verbosity: detailed layer information doubles the host
        # cost of every conditioning-length change between the two guidance branches.
        rewrite(network)
    if mode != "decoder":
        profile = builder.create_optimization_profile()
        if mode == "text":
            profile.set_shape("input_ids", (1, 35), (1, 64), (1, 234))
        else:
            profile.set_shape("conditioning", (1, 1, 2048), (1, 32, 2048), (1, 200, 2048))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("dreamlite TensorRT component build failed")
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
                "time": scheduler.timesteps.float().tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
