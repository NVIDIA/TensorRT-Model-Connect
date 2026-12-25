# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published UNet/MoVQ topology and fixed-small DDPM schedule coefficients."""

from pathlib import Path
import torch


class GroupNormFP32(torch.nn.Module):
    """GroupNorm of an fp16 graph with FP32 statistics and affine parameters."""

    def __init__(self, norm):
        super().__init__()
        self.num_groups, self.eps = norm.num_groups, norm.eps
        self.register_buffer("weight", norm.weight.detach().to(torch.float32))
        self.register_buffer("bias", norm.bias.detach().to(torch.float32))

    def forward(self, x):
        return torch.nn.functional.group_norm(
            x.to(torch.float32), self.num_groups, self.weight, self.bias, self.eps
        ).to(x.dtype)


def to_work_type(model, dtype):
    """Run ``model`` in ``dtype``; in fp16 every GroupNorm keeps FP32 statistics."""
    if dtype != torch.float32:
        model.to(dtype)
        for module in list(model.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, torch.nn.GroupNorm):
                    setattr(module, name, GroupNormFP32(child))
    return model


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model, dtype=torch.float32):
        super().__init__()
        # Engine inputs and outputs stay FP32 in both work types.
        self.model, self.dtype = to_work_type(model, dtype), dtype

    def forward(self, sample, timestep, embedding):
        # The checkpoint's scheduler uses fixed variance, so the pipeline
        # discards the second four UNet channels before DDPM sampling.
        return self.model(
            sample.to(self.dtype),
            timestep,
            encoder_hidden_states=None,
            added_cond_kwargs={"image_embeds": embedding.to(self.dtype)},
            return_dict=False,
        )[0][:, :4].to(torch.float32)


class DecodeGraph(torch.nn.Module):
    def __init__(self, model, dtype=torch.float32):
        super().__init__()
        self.model, self.dtype = to_work_type(model, dtype), dtype

    def forward(self, latents):
        image = self.model.decode(
            latents.to(self.dtype), force_not_quantize=True, return_dict=False
        )[0].to(torch.float32)
        return (image * 0.5 + 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1)


def compile_schedules(scheduler):
    from diffusers import DDPMScheduler

    config = scheduler.config
    if (
        not isinstance(scheduler, DDPMScheduler)
        or config.variance_type != "fixed_small"
        or config.prediction_type != "epsilon"
        or not config.clip_sample
        or config.clip_sample_range != 1.0
        or config.thresholding
        or config.num_train_timesteps != 1000
        or config.timestep_spacing != "leading"
        or config.steps_offset != 1
    ):
        raise NotImplementedError("kandinsky22 requires the published fixed-small DDPM schedule")
    result = [None]
    for count in range(1, 1000):
        scheduler.set_timesteps(count)
        timestep = scheduler.timesteps
        previous = torch.cat((timestep[1:], timestep.new_full((1,), -1)))
        alpha = scheduler.alphas_cumprod[timestep]
        alpha_previous = torch.where(
            previous >= 0, scheduler.alphas_cumprod[previous.clamp_min(0)], scheduler.one
        )
        beta, beta_previous = 1 - alpha, 1 - alpha_previous
        current_alpha = alpha / alpha_previous
        current_beta = 1 - current_alpha
        variance = ((1 - alpha_previous) / (1 - alpha) * current_beta).clamp_min(1e-20)
        columns = {
            "time": timestep.tolist(),
            "alpha_sqrt": alpha.sqrt().tolist(),
            "beta_sqrt": beta.sqrt().tolist(),
            "original_coeff": (alpha_previous.sqrt() * current_beta / beta).tolist(),
            "sample_coeff": (current_alpha.sqrt() * beta_previous / beta).tolist(),
            "noise_std": torch.where(timestep > 0, variance.sqrt(), 0.0).tolist(),
        }
        result.append([dict(zip(columns, values)) for values in zip(*columns.values())])
    return result


def export_plan(module, inputs, names, output, directory, verbose=False, quant=None):
    import tensorrt as trt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cuda().eval(),
            tuple(value.cuda() for value in inputs),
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
            "kandinsky22 import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("kandinsky22 graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.apply(network)
        # Keep layer names in the plan so the FP8 kernels can be inspected.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("kandinsky22 TensorRT component build failed")
    return memoryview(plan)
