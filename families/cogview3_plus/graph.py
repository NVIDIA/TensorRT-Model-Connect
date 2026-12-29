# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5 conditioning, resolution-conditioned denoising and RGB decoding."""

from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        # The official pipeline does not mask the padded T5 token positions.
        state = self.model(input_ids=input_ids.to(torch.int64), return_dict=True).last_hidden_state
        return state.float()


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dtype = model.dtype
        self.register_buffer("size", torch.tensor([[512, 512]], dtype=self.dtype))
        self.register_buffer("crop", torch.zeros((1, 2), dtype=self.dtype))

    def forward(self, sample, conditioning, timestep):
        # Engine inputs and the prediction stay fp32; the transformer runs in its own type.
        return self.model(
            hidden_states=sample.to(self.dtype),
            encoder_hidden_states=conditioning.to(self.dtype),
            timestep=timestep.to(torch.int64),
            original_size=self.size,
            target_size=self.size,
            crop_coords=self.crop,
            return_dict=False,
        )[0].float()


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.scale = model.config.scaling_factor

    def forward(self, latents):
        latents = (latents / self.scale).to(self.model.dtype)
        image = self.model.decode(latents, return_dict=False)[0].float()
        return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(module, inputs, names, output, directory: Path, verbose=False, rewrite=None):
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
            "cogview3_plus import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("cogview3_plus graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if rewrite is not None:
        rewrite(network)
        # Kernel names in the plan show which products really run quantized.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("cogview3_plus TensorRT component build failed")
    return memoryview(plan)


def compile_schedules(scheduler):
    schedules = [None]
    alpha = scheduler.alphas_cumprod
    for count in range(1, 1001):
        scheduler.set_timesteps(count)
        time = scheduler.timesteps.cpu()
        previous = time - scheduler.config.num_train_timesteps // count
        current_alpha = alpha[time]
        previous_alpha = torch.where(
            previous >= 0, alpha[previous.clamp(min=0)], scheduler.final_alpha_cumprod
        )
        root_alpha = current_alpha**0.5
        root_beta = (1 - current_alpha) ** 0.5
        a = ((1 - previous_alpha) / (1 - current_alpha)) ** 0.5
        b = previous_alpha**0.5 - root_alpha * a
        coefficients = torch.stack((root_alpha, root_beta, a, b)).float()
        invalid = (~torch.isfinite(coefficients)).any(dim=0).nonzero()
        if invalid.numel():
            raise ValueError(
                f"cogview3_plus nonfinite schedule coefficient at {count} steps, "
                f"timestep {time[invalid[0, 0]].item()}"
            )
        schedules.append(
            {
                "time": time.tolist(),
                "root_alpha": root_alpha.float().tolist(),
                "root_beta": root_beta.float().tolist(),
                "a": a.float().tolist(),
                "b": b.float().tolist(),
            }
        )
    return schedules
