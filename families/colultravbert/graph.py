# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned connector, checkpoint loading and complete late-interaction graphs."""

from pathlib import Path
import torch
import tensorrt as trt


class Connector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers.models.ultrabert.modeling_ultrabert import UltrabertRMSNorm

        self.modality_projection = torch.nn.Linear(768 * 16, 768, bias=False)
        self.norm = UltrabertRMSNorm(768, eps=1e-6)

    def forward(self, hidden):
        # Preserve the publisher's two-axis pixel shuffle order.
        hidden = hidden.reshape(26, 32, 8, 768 * 4).permute(0, 2, 1, 3)
        hidden = hidden.reshape(26, 8, 8, 768 * 16).permute(0, 2, 1, 3)
        return self.norm(self.modality_projection(hidden.reshape(26, 64, 768 * 16)))


def load_checkpoint(directory, config):
    from transformers import SiglipVisionConfig, SiglipVisionModel, UltrabertConfig, UltrabertModel
    from safetensors.torch import load_file

    text = UltrabertConfig(**config["text_config"])
    vision = SiglipVisionConfig(**config["vision_config"])
    text._attn_implementation = vision._attn_implementation = "eager"
    model = torch.nn.Module()
    model.add_module("text_model", UltrabertModel(text))
    model.add_module("vision_model", SiglipVisionModel(vision))
    model.add_module("connector", Connector())
    weights = load_file(str(directory / "model.safetensors"))
    # Published vision_use_head=false: its retained pooling head is never invoked.
    weights = {
        name: value for name, value in weights.items() if not name.startswith("vision_model.head.")
    }
    model.load_state_dict(weights, strict=True)
    projection = torch.nn.Linear(768, 768, bias=True)
    head = load_file(str(directory / "1_Dense/model.safetensors"))
    projection.load_state_dict(
        {name.removeprefix("linear."): value for name, value in head.items()}, strict=True
    )
    return model.float().eval(), projection.float().eval()


class VisionGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vision = model.vision_model
        self.connector = model.connector

    def forward(self, pixel_values):
        # The engine input and output stay float32; the tower runs in its weight type.
        dtype = self.connector.modality_projection.weight.dtype
        hidden = self.vision(pixel_values.to(dtype), return_dict=True).last_hidden_state
        return self.connector(hidden).reshape(1, 1664, 768).float()


class EmbeddingGraph(torch.nn.Module):
    def __init__(self, language, projection):
        super().__init__()
        self.language = language
        self.projection = projection

    def forward(self, input_ids, image_features):
        ids = input_ids.to(torch.int64)
        positions = torch.arange(ids.shape[1], device=ids.device)
        image_mask = ids == 49191
        image_indices = (image_mask.to(torch.int32).cumsum(1) - 1).clamp(
            min=0, max=image_features.shape[1] - 1
        )
        images = image_features[0].index_select(0, image_indices.reshape(-1)).unsqueeze(0)
        tokens = self.language.embed_tokens(ids)
        dtype = tokens.dtype
        hidden = torch.where(image_mask.unsqueeze(-1), images.to(dtype), tokens)
        full = torch.zeros((1, 1, ids.shape[1], ids.shape[1]), device=hidden.device, dtype=dtype)
        distance = (positions[:, None] - positions[None, :]).abs()
        blocked = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=hidden.device)
        sliding = torch.where(
            distance <= self.language.config.sliding_window, torch.zeros_like(blocked), blocked
        )[None, None]
        masks = {"full_attention": full, "sliding_attention": sliding}
        rotary = {kind: self.language.rotary_emb(hidden, positions[None], kind) for kind in masks}
        for index, layer in enumerate(self.language.layers):
            kind = self.language.config.layer_types[index]
            hidden = layer(
                hidden,
                attention_mask=masks[kind],
                position_ids=positions[None],
                position_embeddings=rotary[kind],
            )
        features = self.projection(self.language.norm(hidden)).float()
        return torch.nn.functional.normalize(features, p=2, dim=-1)


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def export_plan(
    module,
    inputs,
    names,
    output,
    directory: Path,
    *,
    max_length=None,
    verbose=False,
    detailed=False,
):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = None if max_length is None else {"input_ids": {1: "length"}, output: {1: "length"}}
    # Trace 16-bit graphs on the GPU: half-precision CPU kernels are slow on some hosts.
    work_type = next(module.parameters()).dtype
    device = "cuda" if work_type != torch.float32 and torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        torch.onnx.export(
            module.to(device).eval(),
            tuple(value.to(device) for value in inputs),
            str(path),
            input_names=list(names),
            output_names=[output],
            dynamic_axes=axes,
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
            "colultravbert graph import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("colultravbert graph inputs disagree with the native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if detailed:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            # The fused dual-GEMM kernel does not take scalar-scale FP8 inputs.
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    if max_length is not None:
        profile = builder.create_optimization_profile()
        profile.set_shape("input_ids", (1, 1), (1, 32), (1, max_length))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("colultravbert TensorRT component build failed")
    return bytes(plan)
