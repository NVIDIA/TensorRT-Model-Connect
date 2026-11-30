# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the checkpoint's four fixed-profile components into TensorRT plans.

The build-time Transformers/Diffusers modules define the pinned model's graph.
ONNX carries those mathematical graphs into TensorRT; runtime execution needs
only the resulting plans, tokenizer and family-owned sampling parameters.
"""

import gc
import json
import tempfile
from pathlib import Path

import torch


class TextEncoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, input_ids, attention_mask):
        hidden = self.module(input_ids, attention_mask=attention_mask, return_dict=False)[0]
        return hidden * attention_mask[..., None].to(hidden.dtype)


class VideoEncoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, pixels):
        posterior = self.module.encode(pixels, return_dict=False)[0]
        return posterior.mean, posterior.std


class VideoDecoder(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        # At the checkpoint's exact integer 2x scale, nearest-exact assigns
        # each source sample to a 2x2 output block. Express that operation
        # directly instead of depending on an exporter-specific resize op.
        for parent in self.module.decoder.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Upsample):
                    if child.mode != "nearest-exact" or tuple(child.scale_factor) != (2.0, 2.0):
                        raise ValueError("Unexpected Cosmos Predict2 VAE interpolation")
                    setattr(parent, name, SpatialRepeat())

    def forward(self, latents):
        return self.module.decode(latents, return_dict=False)[0]


class SpatialRepeat(torch.nn.Module):
    def forward(self, x):
        return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


class Denoiser(torch.nn.Module):
    def __init__(self, module, height, width, fps):
        super().__init__()
        self.module = module
        self.fps = fps
        self.register_buffer("padding", torch.zeros(1, 1, height, width))

    def forward(self, hidden_states, timestep, encoder_hidden_states, condition_mask):
        return self.module(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            condition_mask=condition_mask,
            padding_mask=self.padding,
            fps=self.fps,
            return_dict=False,
        )[0]


def export_component(module, inputs, names, outputs, path):
    """Retain external weights when an ONNX graph exceeds protobuf's 2 GB bound."""
    with torch.no_grad():
        torch.onnx.export(
            module.eval().float(),
            inputs,
            str(path),
            input_names=names,
            output_names=outputs,
            opset_version=18,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )


def compile_component(module, inputs, names, outputs, verbose=False):
    import tensorrt as trt

    with tempfile.TemporaryDirectory(prefix="cosmos2-onnx-") as directory:
        path = Path(directory) / "component.onnx"
        export_component(module, inputs, names, outputs, path)
        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(str(path)):
            raise RuntimeError(
                "Cosmos Predict2 graph import failed: "
                + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            )
        config = builder.create_builder_config()
        config.builder_optimization_level = 3
        config.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(net, config)
        if plan is None:
            raise RuntimeError("Cosmos Predict2 TensorRT component build failed")
        return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("cosmos2_video does not support dynamic_kv_cache")
    if request.backend != "trt" or request.task != "initial_image_text_to_video":
        raise ValueError("Cosmos Predict2 requires TensorRT initial-image/text-to-video execution")
    if (
        request.precision != "fp32"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.quantization not in (None, "none")
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("Cosmos Predict2 initially supports one FP32 video on one device")
    height = request.image_height or 128
    width = request.image_width or 128
    frames = request.video_num_frames or 5
    length = request.max_sequence_length or 64
    if height != 128 or width != 128 or frames != 5 or length != 64:
        raise NotImplementedError(
            "Initial Cosmos Predict2 profile is 128x128, five frames and 64 text tokens"
        )
    root = Path(request.model_dir)
    metadata = json.loads((root / "config.json").read_text())
    if metadata.get("model_size") != "2b":
        raise NotImplementedError("This Cosmos Predict2 path targets the 2B checkpoint")
    index = json.loads((root / "model_index.json").read_text())
    if index["_class_name"] != "Cosmos2VideoToWorldPipeline":
        raise ValueError("Expected the Cosmos Predict2 Video2World diffusers checkpoint")
    from transformers import T5EncoderModel
    from diffusers import (
        AutoencoderKLWan,
        CosmosTransformer3DModel,
        FlowMatchEulerDiscreteScheduler,
    )

    torch.set_num_threads(4)
    writer.set_header(family="cosmos2_video", task=request.task, backend=request.backend)
    text = TextEncoder(
        T5EncoderModel.from_pretrained(
            root / "text_encoder",
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
    )
    writer.add_bytes(
        "text.plan",
        compile_component(
            text,
            (torch.ones(1, length, dtype=torch.int32), torch.ones(1, length, dtype=torch.int32)),
            ["input_ids", "attention_mask"],
            ["context"],
            request.verbose,
        ),
    )
    del text
    gc.collect()
    vae = AutoencoderKLWan.from_pretrained(
        root / "vae", torch_dtype=torch.float32, local_files_only=True
    ).eval()
    writer.add_bytes(
        "vae_encoder.plan",
        compile_component(
            VideoEncoder(vae),
            (torch.zeros(1, 3, frames, height, width),),
            ["pixels"],
            ["mean", "std"],
            request.verbose,
        ),
    )
    latent_shape = (1, 16, 2, 16, 16)
    writer.add_bytes(
        "vae_decoder.plan",
        compile_component(
            VideoDecoder(vae), (torch.zeros(latent_shape),), ["latents"], ["video"], request.verbose
        ),
    )
    means, stds = vae.config.latents_mean, vae.config.latents_std
    del vae
    gc.collect()
    denoiser = CosmosTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=torch.float32, local_files_only=True
    ).eval()
    writer.add_bytes(
        "denoiser.plan",
        compile_component(
            Denoiser(denoiser, height, width, 16),
            (
                torch.zeros(latent_shape),
                torch.ones(1, 1, 2, 1, 1),
                torch.zeros(1, length, 1024),
                torch.zeros(1, 1, 2, 16, 16),
            ),
            ["hidden_states", "timestep", "encoder_hidden_states", "condition_mask"],
            ["prediction"],
            request.verbose,
        ),
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root / "scheduler", local_files_only=True
    )
    schedules = {}
    for steps in range(2, 33):
        scheduler.set_timesteps(sigmas=torch.linspace(0, 1, steps, dtype=torch.float64))
        sigmas = scheduler.sigmas.tolist()
        sigmas[-1] = sigmas[-2]
        schedules[str(steps)] = sigmas
    writer.add_bytes("tokenizer.json", (root / "tokenizer/tokenizer.json").read_bytes())
    writer.add_json(
        "runtime.json",
        dict(
            height=height,
            width=width,
            frames=frames,
            sequence_length=length,
            latent_shape=latent_shape,
            text_width=1024,
            fps=16,
            latents_mean=means,
            latents_std=stds,
            sigma_data=scheduler.config.sigma_data,
            sigma_max=scheduler.config.sigma_max,
            sigma_conditioning=0.0001,
            schedules=schedules,
        ),
    )
