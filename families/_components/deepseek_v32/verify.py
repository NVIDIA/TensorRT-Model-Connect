# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify TensorRT DeepSeek V3.2 sparse index selection with checkpoint weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .indexer import SparseIndexer, read_weight

CHECKPOINT = "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6"
SHARD_SHA256 = "a20d4376cb0fef16425f38a2c819e957f48e83752c2ec8a747ec297a06460976"


def export(checkpoint, output):
    from safetensors import safe_open
    from transformers import DeepseekV32Config
    from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
        DeepseekV32Indexer,
        DeepseekV32RotaryEmbedding,
        apply_rotary_pos_emb,
    )

    if checkpoint.name != CHECKPOINT:
        raise ValueError(f"expected checkpoint directory named {CHECKPOINT}")
    torch.set_num_threads(8)
    cfg = DeepseekV32Config.from_pretrained(checkpoint, local_files_only=True)
    rotary = DeepseekV32RotaryEmbedding(cfg)
    ref = DeepseekV32Indexer(cfg, layer_idx=0).eval()
    reader = checkpoint / "model-00001-of-000163.safetensors"
    with reader.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHARD_SHA256:
        raise ValueError(f"checkpoint shard fingerprint mismatch: {reader.name}")
    prefix = "model.layers.0.self_attn."
    size = cfg.quantization_config["weight_block_size"]
    with safe_open(reader, framework="pt") as shard:
        weights = {
            name: read_weight(shard, prefix + "indexer." + name, size) for name in ref.state_dict()
        }
        ref.load_state_dict(weights, strict=True)
        embeddings = shard.get_slice("model.embed_tokens.weight")
        generator = torch.Generator().manual_seed(31415)
        tokens = torch.randperm(cfg.vocab_size, generator=generator)[:2113].tolist()
        states = torch.stack([embeddings[token : token + 1][0] for token in tokens]).float()
        query_weight = read_weight(shard, prefix + "q_a_proj.weight", size)
        query_norm = read_weight(shard, prefix + "q_a_layernorm.weight", size)
        input_norm = shard.get_tensor("model.layers.0.input_layernorm.weight").float()
    native = SparseIndexer(cfg, weights).eval()
    with torch.inference_mode():
        states = F.rms_norm(states, (cfg.hidden_size,), input_norm, cfg.rms_norm_eps)
        pos = torch.arange(states.shape[0]).unsqueeze(0)
        cos, sin = rotary(states[None], pos)
        k_raw = ref.k_norm(ref.wk(states)).unsqueeze(0).unsqueeze(2)
        rotate, other = k_raw.split(
            [cfg.qk_rope_head_dim, cfg.index_head_dim - cfg.qk_rope_head_dim], -1
        )
        rotated, _ = apply_rotary_pos_emb(rotate, rotate, cos, sin, unsqueeze_dim=2)
        keys = torch.cat((rotated, other), -1).squeeze(2)
        query_rows = torch.tensor([1023, 2110, 2111, 2112])
        pos = pos[:, query_rows]
        hidden = states[query_rows].contiguous()
        query = F.rms_norm(
            F.linear(hidden, query_weight), (cfg.q_lora_rank,), query_norm, cfg.rms_norm_eps
        )
        valid = torch.arange(states.shape[0])[None, :] <= pos.T
        valid[:, 131:137] = False
        assert int(valid[0].sum()) < cfg.index_topk < int(valid[1].sum())

        class IndexedCache:
            def update_indexer(self, appended_keys, layer_idx):
                assert layer_idx == 0
                torch.testing.assert_close(appended_keys, keys[:, query_rows])
                return keys

        expected = ref(
            hidden[None],
            query[None],
            (cos[:, query_rows], sin[:, query_rows]),
            valid[None],
            pos,
            IndexedCache(),
        )[0]
        tensors = (
            hidden,
            query,
            states,
            cos[0, query_rows],
            sin[0, query_rows],
            cos[0],
            sin[0],
            valid,
        )
        selected, admitted = native(*tensors)
        torch.testing.assert_close(admitted, valid.gather(-1, selected.long()), atol=0, rtol=0)
        for row in range(len(query_rows)):
            expected_valid = expected[row, valid[row, expected[row].long()]]
            torch.testing.assert_close(selected[row, admitted[row]], expected_valid, atol=0, rtol=0)
        torch.onnx.export(
            native,
            tensors,
            str(output / "indexer.onnx"),
            input_names=[
                "hidden",
                "query_residual",
                "key_states",
                "query_cos",
                "query_sin",
                "key_cos",
                "key_sin",
                "valid",
            ],
            output_names=["indices", "selected_valid"],
            opset_version=18,
            dynamo=False,
        )
        np.savez(
            output / "indexer.npz",
            expected=expected.numpy(),
            **{
                name: tensor.numpy()
                for name, tensor in zip(
                    (
                        "hidden",
                        "query_residual",
                        "key_states",
                        "query_cos",
                        "query_sin",
                        "key_cos",
                        "key_sin",
                        "valid",
                    ),
                    tensors,
                    strict=True,
                )
            },
        )
    print(
        json.dumps(
            {
                "checkpoint": CHECKPOINT,
                "shard_sha256": SHARD_SHA256,
                "queries": len(query_rows),
                "cache_rows": len(states),
                "selected_per_query": cfg.index_topk,
                "disallowed_rows_rejected": True,
            }
        )
    )


def verify(output):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(output / "indexer.onnx")):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the component")
    (output / "indexer.plan").write_bytes(memoryview(plan))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT could not deserialize the component")
    context = engine.create_execution_context()
    data = np.load(output / "indexer.npz")
    arrays = {
        name: torch.from_numpy(data[name]).contiguous().cuda()
        for name in data.files
        if name != "expected"
    }
    indices = torch.empty(data["expected"].shape, dtype=torch.int32, device="cuda")
    slots = torch.empty(data["expected"].shape, dtype=torch.bool, device="cuda")
    arrays["indices"] = indices
    arrays["selected_valid"] = slots
    for name, array in arrays.items():
        if not context.set_tensor_address(name, array.data_ptr()):
            raise RuntimeError(f"TensorRT could not bind {name}")
    if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("TensorRT could not execute the component")
    selected = indices.cpu().numpy()
    assert selected.shape == data["expected"].shape
    admitted = slots.cpu().numpy()
    valid = data["valid"]
    expected = data["expected"]
    np.testing.assert_array_equal(valid[np.arange(selected.shape[0])[:, None], selected], admitted)
    # Membership defines the sparse mask. Equal scores can change the order.
    for row in range(len(admitted)):
        wanted = expected[row, valid[row, expected[row]]]
        np.testing.assert_array_equal(np.sort(selected[row, admitted[row]]), np.sort(wanted))
    evidence = {
        "checkpoint": CHECKPOINT,
        "shard_sha256": SHARD_SHA256,
        "matching_valid_selected_keys": int(admitted.sum()),
        "valid_keys_per_query": admitted.sum(axis=1).tolist(),
        "causal_and_padding_masks_respected": True,
    }
    (output / "result.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.checkpoint, args.output)
    verify(args.output)


if __name__ == "__main__":
    main()
