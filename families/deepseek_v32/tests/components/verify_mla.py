# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native sparse MLA to the upstream attention layer on pinned weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .indexer import SparseIndexer, read_weight
from .mla import SparseMLA
from .verify import export


class AttentionGraph(nn.Module):
    def __init__(self, indexer, mla):
        super().__init__()
        self.indexer = indexer
        self.mla = mla

    def forward(self, hidden, query, key_states, query_cos, query_sin, key_cos, key_sin, valid):
        indices, slots = self.indexer(
            hidden, query, key_states, query_cos, query_sin, key_cos, key_sin, valid
        )
        latent, key_rope = self.mla.compress(key_states, key_cos, key_sin)
        return self.mla(query, latent, key_rope, query_cos, query_sin, indices, slots)


def inputs_and_reference(checkpoint, output):
    from safetensors import safe_open
    from transformers import DeepseekV32Config
    from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
        DeepseekV32Attention,
        apply_rotary_pos_emb,
        apply_rotary_pos_emb_interleave,
    )

    export(checkpoint, output)
    with np.load(output / "indexer.npz") as data:
        names = [name for name in data.files if name != "expected"]
        inputs = {name: torch.from_numpy(data[name]) for name in names}
    cfg = DeepseekV32Config.from_pretrained(checkpoint, local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        reference = DeepseekV32Attention(cfg, layer_idx=0).eval()
    size = cfg.quantization_config["weight_block_size"]
    with safe_open(checkpoint / "model-00001-of-000163.safetensors", framework="pt") as shard:
        weights = {
            name: read_weight(shard, "model.layers.0.self_attn." + name, size)
            for name in reference.state_dict()
        }
    reference.load_state_dict(weights, strict=True, assign=True)
    indexer = SparseIndexer(cfg, {name.removeprefix("indexer."): weight for name, weight in weights.items()
                                  if name.startswith("indexer.")})
    graph = AttentionGraph(indexer, SparseMLA(cfg, weights)).eval()
    key_states = inputs["key_states"]
    all_cos = inputs["key_cos"][None]
    all_sin = inputs["key_sin"][None]
    query_positions = torch.tensor([1023, 2110, 2111, 2112])

    with torch.inference_mode():
        all_kv = reference.kv_a_proj_with_mqa(key_states)
        all_key, all_pos = all_kv.split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), dim=-1)
        all_key = reference.kv_a_layernorm(all_key)[None, None]
        all_pos = all_pos[None, None]
        _, all_pos = apply_rotary_pos_emb_interleave(all_pos, all_pos, all_cos, all_sin)

        indexer_key = reference.indexer.k_norm(reference.indexer.wk(key_states))
        rotate, rest = indexer_key[None, :, None].split(
            [cfg.qk_rope_head_dim, cfg.index_head_dim - cfg.qk_rope_head_dim], dim=-1
        )
        rotate, _ = apply_rotary_pos_emb(rotate, rotate, all_cos, all_sin, unsqueeze_dim=2)
        indexer_key = torch.cat((rotate, rest), dim=-1).squeeze(2)

        class PrefixCache:
            def update(self, latent, position, layer_idx):
                assert layer_idx == 0
                torch.testing.assert_close(latent, all_key[:, :, query_positions])
                torch.testing.assert_close(position, all_pos[:, :, query_positions])
                return all_key, all_pos

            def update_indexer(self, keys, layer_idx):
                assert layer_idx == 0
                torch.testing.assert_close(keys, indexer_key[:, query_positions])
                return indexer_key

        mask = torch.zeros_like(inputs["valid"], dtype=torch.float32).masked_fill(
            ~inputs["valid"], float("-inf")
        )
        expected = reference(
            inputs["hidden"][None],
            (inputs["query_cos"][None], inputs["query_sin"][None]),
            mask[None, None],
            position_ids=query_positions[None],
            past_key_values=PrefixCache(),
        )[0][0]
        torch.testing.assert_close(graph(*inputs.values()), expected, atol=0.002, rtol=0.001)
    return graph, inputs, expected


def verify(checkpoint, output):
    import tensorrt as trt

    graph, inputs, expected = inputs_and_reference(checkpoint, output)
    path = output / "sparse_mla.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            graph, tuple(inputs.values()), str(path), input_names=list(inputs),
            output_names=["attention"], opset_version=18, dynamo=False,
        )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("could not build sparse MLA engine")
    (output / "sparse_mla.plan").write_bytes(memoryview(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("could not load sparse MLA engine")
    context = engine.create_execution_context()
    arrays = {name: value.contiguous().cuda() for name, value in inputs.items()}
    arrays["attention"] = torch.empty_like(expected, device="cuda")
    stream = torch.cuda.current_stream()
    for name, value in arrays.items():
        if not context.set_tensor_address(name, value.data_ptr()):
            raise RuntimeError(f"could not bind {name}")
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError("could not execute sparse MLA engine")
    actual = arrays["attention"].cpu()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.001)
    delta = actual - expected
    result = {
        "checkpoint": checkpoint.name,
        "scope": "layer 0 sparse attention after value accumulation and output projection",
        "query_count": expected.shape[0],
        "prefix_rows": inputs["key_states"].shape[0],
        "max_abs": float(delta.abs().max()),
        "rmse": float(delta.square().mean().sqrt()),
    }
    (output / "mla-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
