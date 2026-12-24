# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image tokens and bidirectional Gemma late-interaction embeddings.

The engines take and return float32 tensors in every build; a 16-bit build runs the
model in the work type between those casts.
"""
from pathlib import Path
import torch
import tensorrt as trt


class VisionGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.dtype = model.dtype

    def forward(self, pixel_values):
        return self.model.get_image_features(
            pixel_values.to(self.dtype), return_dict=True).pooler_output.float()


class EmbeddingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.language = model.vlm.model.language_model
        self.projection = model.embedding_proj_layer
        self.dtype = model.dtype

    def forward(self, input_ids, image_features):
        ids = input_ids.to(torch.int64)
        positions = torch.arange(ids.shape[1], device=ids.device)
        words = self.language.embed_tokens(ids)
        images = image_features.to(self.dtype).index_select(1, positions.clamp(max=1023))
        # Only document prefixes have more than 1024 tokens. A literal marker
        # in a text-only query retains its original word embedding.
        document_prefix = (positions[-1] >= 1024) & (positions < 1024)
        hidden = torch.where(((ids == 257152) & document_prefix).unsqueeze(-1), images, words)
        # Every input is a single, unpadded prefix. The official PaliGemma
        # prefill mask is bidirectional for all prefix token_type_ids == 0.
        mask = torch.zeros((1, 1, ids.shape[1], ids.shape[1]), device=hidden.device,
            dtype=self.dtype)
        output = self.language(inputs_embeds=hidden, attention_mask=mask,
            position_ids=(positions + 1).unsqueeze(0), use_cache=False).last_hidden_state
        features = self.projection(output).float()
        return features / features.norm(dim=-1, keepdim=True)


def export_plan(module, inputs, names, output, directory: Path, *, max_length=None, verbose=False,
        detailed=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = None if max_length is None else {"input_ids": {1: "length"}, output: {1: "length"}}
    with torch.inference_mode():
        torch.onnx.export(module.cpu().eval(), inputs, str(path), input_names=list(names),
            output_names=[output], dynamic_axes=axes, opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("colpali graph import failed: " + "\n".join(
            str(parser.get_error(i)) for i in range(parser.num_errors)))
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("colpali graph inputs disagree with the native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if detailed:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if max_length is not None:
        profile = builder.create_optimization_profile()
        profile.set_shape("input_ids", (1, 1), (1, 32), (1, max_length))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("colpali TensorRT component build failed")
    return bytes(plan)
