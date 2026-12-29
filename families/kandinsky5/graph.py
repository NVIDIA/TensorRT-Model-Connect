# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete dual-text encoding, channels-last image flow and VAE decoding."""

from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        # Use the publisher's causal attention on the complete prompt prefix.
        return self.model(
            input_ids=input_ids.to(torch.int64),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state[:, 41:]


class ClipGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids.to(torch.int64), return_dict=True).pooler_output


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


class DenoisingGraph(torch.nn.Module):
    visual_grid = (1, 64, 64)

    def __init__(self, model):
        super().__init__()
        self.model = model
        lower_rms_norms(model)

    def forward(self, sample, conditioning, pooled, timestep, visual_positions):
        # Keep the spatial sine and cosine in the engine. Constant folding on
        # the CPU can change FP32 coefficients enough to flip the later BF16 cast.
        frames = torch.arange(
            self.visual_grid[0], device=visual_positions.device, dtype=visual_positions.dtype
        )
        result = self.model(
            hidden_states=sample.permute(0, 2, 3, 1).unsqueeze(1),
            encoder_hidden_states=conditioning,
            pooled_projections=pooled,
            timestep=timestep,
            visual_rope_pos=(frames, visual_positions, visual_positions),
            text_rope_pos=torch.arange(conditioning.shape[1], device=sample.device),
            scale_factor=[1.0, 1.0, 1.0],
            sparse_params=None,
            return_dict=False,
        )
        return result[:, 0].permute(0, 3, 1, 2)


class BFloat16DenoisingGraph(torch.nn.Module):
    """The image transformer in BF16, as the publisher's BF16 pipeline runs it.

    Weights become BF16 except the publisher's FP32 modules (time embedding and
    modulations), as ``from_pretrained(torch_dtype=torch.bfloat16)`` loads them. The
    pipeline passes the timestep in BF16 too. Engine inputs and output stay FP32.
    """

    def __init__(self, model):
        super().__init__()
        keep = set(getattr(model, "_keep_in_fp32_modules", None) or ())
        for name, parameter in model.named_parameters():
            if parameter.is_floating_point() and not keep & set(name.split(".")):
                parameter.data = parameter.data.to(torch.bfloat16)
        self.graph = DenoisingGraph(model)

    def forward(self, sample, conditioning, pooled, timestep, visual_positions):
        dtype = torch.bfloat16
        prediction = self.graph(
            sample.to(dtype),
            conditioning.to(dtype),
            pooled.to(dtype),
            timestep.to(dtype),
            visual_positions,
        )
        return prediction.float()


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor

    def forward(self, latents):
        # The published Kandinsky pipeline divides by scaling_factor without a shift.
        image = self.model.decode(latents / self.scale, return_dict=False)[0]
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(
    module,
    inputs,
    names,
    output,
    directory: Path,
    *,
    mode,
    precision="fp32",
    fp8=None,
    verbose=False,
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
            "kandinsky5 import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    # The BF16 image transformer keeps TensorRT's own kernels: no FP32 bindings.
    bound = mode in ("text", "clip") or (mode == "denoiser" and precision == "fp32")
    if mode == "denoiser" and bound:
        from .rotary import bind_rotary

        model_config = module.model.config
        bind_rotary(
            network, path, 2 * (model_config.num_text_blocks + model_config.num_visual_blocks)
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("kandinsky5 graph inputs disagree with its native contract")
    precision_weights = None
    if bound:
        from .precision import bind_precision

        precision_weights = bind_precision(network, path, mode)
    fp8_weights = None
    if fp8:
        from .quantization import bind_fp8

        fp8_weights = bind_fp8(network, fp8)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.max_aux_streams = 0
    config.clear_flag(trt.BuilderFlag.TF32)
    if fp8:
        # Keep layer and kernel names in the plan to check the FP8 GEMMs.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if mode in ("text", "denoiser"):
        profile = builder.create_optimization_profile()
        if mode == "text":
            profile.set_shape("input_ids", (1, 42), (1, 64), (1, 553))
        else:
            profile.set_shape("conditioning", (1, 1, 3584), (1, 32, 3584), (1, 512, 3584))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    del precision_weights, fp8_weights
    if plan is None:
        raise RuntimeError("kandinsky5 TensorRT component build failed")
    return bytes(plan)


def compile_schedules(scheduler):
    schedules = [None]
    for count in range(1, 1001):
        scheduler.set_timesteps(count)
        sigma = scheduler.sigmas.float()
        schedules.append(
            {
                "time": scheduler.timesteps.float().tolist(),
                "delta": (sigma[1:] - sigma[:-1]).tolist(),
            }
        )
    return schedules
