# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build staged, input-weight TensorRT engines and retain source quantized tensors."""

import json
from pathlib import Path
import tensorrt as trt
from safetensors import safe_open
import torch
from .graph import Graph


def _validate_config(config):
    text = config.get("text_config", {})
    expected = dict(
        hidden_size=6144,
        num_hidden_layers=60,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=200064,
        rms_norm_eps=1e-6,
        use_gemma_norm=True,
        use_qk_norm=True,
        qk_norm_type="per_head",
        rope_theta=10000000,
        rotary_dim=64,
        hidden_act="swigluoai",
        dense_intermediate_size=12288,
        intermediate_size=3072,
        num_local_experts=128,
        num_experts_per_tok=4,
        n_shared_experts=1,
        scoring_func="sigmoid",
        use_routing_bias=True,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        routed_scaling_factor=2.0,
        attention_output_gate=False,
        moe_layer_freq=[0] * 3 + [1] * 57,
    )
    if (
        config.get("model_type") != "minimax_m3_vl"
        or config.get("architectures") != ["MiniMaxM3SparseForConditionalGeneration"]
        or any(text.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("minimax_m3 requires the published M3.1 Flash text topology")
    sparse = text.get("sparse_attention_config", {})
    if any(
        sparse.get(k) != v
        for k, v in dict(
            use_sparse_attention=True,
            sparse_block_size=128,
            sparse_topk_blocks=16,
            sparse_local_block=1,
            sparse_attention_freq=[1] * 60,
            sparse_disable_index_value=[1] * 60,
        ).items()
    ):
        raise ValueError("minimax_m3 requires local-block coverage with index values disabled")
    quant = config.get("quantization_config", {})
    if any(
        quant.get(k) != v
        for k, v in dict(
            quant_method="mxfp8",
            activation_scheme="dynamic",
            weight_block_size=[1, 32],
            group_size=16,
            moe_quant_algo="NVFP4",
            moe_quant_format="nvfp4-pack-quantized",
        ).items()
    ):
        raise ValueError("minimax_m3 requires source MXFP8/NVFP4 quantization")


def _engine(kind, capacity, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.max_aux_streams = 0
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    profile = builder.create_optimization_profile()
    graph = Graph(network, profile, capacity)
    for name, tensor in getattr(graph, kind)().items():
        tensor.name = name
        network.mark_output(tensor)
    settings.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError(f"minimax_m3 {kind} engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("minimax_m3 supports TensorRT text_continuation only")
    if request.precision != "bf16":
        raise ValueError("minimax_m3 requires precision=bf16 with source quantization preserved")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("minimax_m3 supports one request on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("minimax_m3 does not support dynamic_kv_cache")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.quantization not in (None, "none")
    ):
        raise ValueError(
            "minimax_m3 does not support KV, mixed-precision, MTP or requantization options"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("minimax_m3 does not support max_prefill_tokens")
    if any(
        x is not None for x in [request.image_height, request.image_width, request.video_num_frames]
    ):
        raise ValueError("minimax_m3 initial path has text input only")
    capacity = request.max_sequence_length or 128
    if not 2 <= capacity <= 128:
        raise ValueError("minimax_m3 total prefix/output capacity must be between 2 and 128")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    _validate_config(config)
    writer.set_header(family="minimax_m3", task=request.task, backend=request.backend)
    for kind in ["embedding", "attention", "dense", "route", "expert", "merge", "head"]:
        writer.add_bytes(kind + ".plan", _engine(kind, capacity, request.verbose))
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {
        name: shard
        for name, shard in index.items()
        if name.startswith("language_model.") and ".self_attn.index_" not in name
    }
    inventory = {}
    for shard_index, shard in enumerate(sorted(set(selected.values()))):
        with (
            safe_open(str(directory / shard), framework="pt", device="cpu") as reader,
            writer.open_section("s" + str(shard_index)) as stream,
        ):
            for name in sorted(n for n, s in selected.items() if s == shard):
                value = reader.get_tensor(name)
                dtype = str(value.dtype).removeprefix("torch.")
                if dtype not in {"float32", "bfloat16", "float8_e4m3fn", "uint8"}:
                    raise ValueError(f"minimax_m3 unsupported checkpoint tensor {name}: {dtype}")
                if name.endswith(".input_global_scale") and value.item() != 1.0:
                    raise ValueError(
                        "minimax_m3 requires the published unit NVFP4 input global scale"
                    )
                entry = dict(shape=list(value.shape), dtype=dtype)
                inventory[name] = entry
                if dtype in {"float32", "bfloat16"} and value.numel() <= 8192:
                    entry["values"] = value.float().reshape(-1).tolist()
                    continue
                entry.update(
                    section="s" + str(shard_index),
                    offset=stream.tell(),
                    bytes=value.numel() * value.element_size(),
                )
                # Keep the original packed source. The native family expands only
                # the current projection and feeds it through the backend contract.
                stream.write(value.reshape(-1).view(torch.uint8).numpy().data)
    writer.add_json("weights.json", inventory)
    generation = json.loads((directory / "generation_config.json").read_text())
    eos = generation["eos_token_id"]
    writer.add_json(
        "runtime.json",
        dict(
            precision=request.precision,
            normalization="fp64_trt_plugin",
            nvfp4_input_scale="per_token",
            rotary_precision="fp64",
            max_sequence_length=capacity,
            num_layers=60,
            hidden_size=6144,
            vocab_size=200064,
            eos_token_ids=eos if isinstance(eos, list) else [eos],
        ),
    )
