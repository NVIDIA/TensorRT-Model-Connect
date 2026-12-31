# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SaProt compression and explicit grouped-attention language graphs."""

from pathlib import Path
import torch
from torch import nn


class ProteinGraph(nn.Module):
    """SaProt encoding and sequence compression; the engine output stays FP32."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, protein_input_ids, protein_attention_mask):
        return self.encoder(
            protein_input_ids.long(), protein_attention_mask
        ).sequence_compressor_output.float()


class Attention(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.q_proj = model.q_proj
        self.k_proj = model.k_proj
        self.v_proj = model.v_proj
        self.o_proj = model.o_proj
        self.head_dim = model.head_dim
        # ``out_features``, not the weight shape: an FP8 projection stores its weight transposed.
        self.heads = self.q_proj.out_features // self.head_dim
        self.kv_heads = self.k_proj.out_features // self.head_dim

    def forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
        # The caller builds the mask in the body type, so scores, mask and values share one type.
        b, s, _ = hidden_states.shape
        q = self.q_proj(hidden_states).reshape(b, s, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = (
            self.k_proj(hidden_states)
            .reshape(b, s, self.kv_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.v_proj(hidden_states)
            .reshape(b, s, self.kv_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        cos, sin = (p[:, None] for p in position_embeddings)

        def rotate(x):
            return torch.cat(
                (-x[:, :, :, self.head_dim // 2 :], x[:, :, :, : self.head_dim // 2]), dim=3
            )

        q = q * cos + rotate(q) * sin
        k = k * cos + rotate(k) * sin

        def expand(x):
            return (
                x[:, :, None]
                .expand(b, self.kv_heads, self.heads // self.kv_heads, s, self.head_dim)
                .reshape(b, self.heads, s, self.head_dim)
            )

        k, v = expand(k), expand(v)
        probabilities = ((q @ k.transpose(2, 3)) * (self.head_dim**-0.5) + attention_mask).softmax(
            dim=3
        )
        return self.o_proj(
            (probabilities @ v).permute(0, 2, 1, 3).reshape(b, s, self.heads * self.head_dim)
        ), None


class LanguageGraph(nn.Module):
    """Text decoding with protein cross-attention; engine inputs and outputs stay FP32.

    ``dtype`` is the body type: the mask constant, the rotary angles and the protein features follow it, so a
    half-precision body never mixes types inside an attention.
    """

    def __init__(self, model, dtype=torch.float32):
        super().__init__()
        self.dtype = dtype
        self.embedding = model.model.embed_tokens
        self.layers = model.model.layers
        self.norm = model.model.norm
        self.rotary = model.model.rotary_emb
        self.head = model.lm_head
        for layer in self.layers:
            if not isinstance(layer.self_attn, Attention):
                layer.self_attn = Attention(layer.self_attn)
        # Only the language parts take the body type; the SaProt encoder of the same checkpoint stays FP32.
        self.to(dtype)

    def forward(self, input_ids, protein_features):
        hidden = self.embedding(input_ids.long())
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        allowed = positions[None, :] <= positions[:, None]
        mask = torch.where(allowed[None, None], 0.0, torch.finfo(self.dtype).min).to(self.dtype)
        embeddings = self.rotary(hidden, position_ids=positions[None])
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=positions[None],
                past_key_values=None,
                use_cache=False,
                cache_position=positions,
                protein_kv_states=protein_features.to(self.dtype),
                protein_batch_mask=torch.ones(1, dtype=torch.bool, device=input_ids.device),
                query_attn_mask=torch.ones_like(input_ids),
                position_embeddings=embeddings,
            )
        return self.head(self.norm(hidden[:, input_ids.shape[1] - 1, :])).float()


def export_plan(
    module, inputs, names, output, directory, language=False, verbose=False, detailed=False
):
    import tensorrt as trt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            tuple(value.cpu() for value in inputs),
            str(path),
            input_names=list(names),
            output_names=[output],
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
            dynamic_axes={"input_ids": {1: "sequence"}} if language else None,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "evolla import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("evolla graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if detailed:
        # Quantized builds keep per-layer names in the plan to check the FP8 kernels.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if language:
        profile = builder.create_optimization_profile()
        for name in ("input_ids",):
            profile.set_shape(name, (1, 1), (1, 128), (1, 512))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("evolla TensorRT component build failed")
    return memoryview(plan)
