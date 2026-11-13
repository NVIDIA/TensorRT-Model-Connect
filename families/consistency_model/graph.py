# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-step class-conditioned consistency generation, including boundary scalings."""

from pathlib import Path
import torch


class FixedTimeProjection(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.register_buffer("embedding", embedding)

    def forward(self, timestep):
        return self.embedding


class GenerationGraph(torch.nn.Module):
    def __init__(self, model, scheduler):
        super().__init__()
        scheduler.set_timesteps(1)
        timestep = scheduler.timesteps[0]
        sigma = scheduler.sigmas[0]
        self.model = model
        self.sigma = float(scheduler.init_noise_sigma)
        self.denominator = float((sigma**2 + scheduler.config.sigma_data**2) ** 0.5)
        skip, out = scheduler.get_scalings_for_boundary_condition(sigma)
        self.skip = float(skip)
        self.out = float(out)
        # The published one-step sampler always evaluates this same time.
        # Materialize its positional projection once, preserving the upstream
        # high-precision timestep before the model's own float32 boundary.
        with torch.inference_mode():
            embedding = model.time_proj(timestep.reshape(1)).to(torch.float32)
        model.time_proj = FixedTimeProjection(embedding)

    def forward(self, initial_latents, class_id):
        sample = initial_latents * self.sigma
        prediction = self.model(
            sample / self.denominator,
            torch.zeros((1,), dtype=torch.float32),
            class_labels=class_id.to(torch.int64),
            return_dict=False,
        )[0]
        # The official one-step scheduler uses zero noise after denoising.
        denoised = (self.out * prediction + self.skip * sample).clamp(-1, 1)
        return (denoised / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)


def export_plan(module, directory: Path, verbose=False):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            (torch.zeros((1, 3, 64, 64)), torch.zeros((1,), dtype=torch.int32)),
            str(path),
            input_names=["initial_latents", "class_id"],
            output_names=["image"],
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
            "consistency_model import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != [
        "initial_latents",
        "class_id",
    ]:
        raise ValueError("consistency_model input graph does not match its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("consistency_model TensorRT build failed")
    return bytes(plan)
