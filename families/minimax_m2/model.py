# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build bounded FP32 continuation with source FP8 weights dequantized by TensorRT."""

import json
from pathlib import Path

import tensorrt as trt
import torch
from safetensors import safe_open

from .graph import Graph


def validate_config(config):
    expected = {
        "model_type": "minimax_m2",
        "architectures": ["MiniMaxM2ForCausalLM"],
        "hidden_size": 3072,
        "num_hidden_layers": 62,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 200064,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "use_qk_norm": True,
        "qk_norm_type": "per_layer",
        "rotary_dim": 64,
        "rope_theta": 5000000,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "intermediate_size": 1536,
        "shared_intermediate_size": 0,
        "scoring_func": "sigmoid",
        "use_routing_bias": True,
        "tie_word_embeddings": False,
        "attn_type_list": [1] * 62,
    }
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError("minimax_m2 requires the published MiniMax-M2.5 topology")
    quant = config.get("quantization_config", {})
    if any(
        quant.get(k) != v
        for k, v in {
            "quant_method": "fp8",
            "fmt": "float8_e4m3fn",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
        }.items()
    ):
        raise ValueError("minimax_m2 requires E4M3 weights with 128x128 scale blocks")
    if config.get("rope_scaling") not in (None, {}) or config.get("attention_bias", False):
        raise ValueError("minimax_m2 does not implement scaled RoPE or projection biases")


def engine(kind, capacity, verbose=False, compute="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.max_aux_streams = 0
    # The head widens the BF16 vocabulary matrix to FP32 (2.5 GB) inside the engine.
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, (6 if kind == "head" else 2) << 30)
    profile = builder.create_optimization_profile()
    graph = Graph(network, profile, capacity, compute)
    for name, tensor in getattr(graph, kind)().items():
        tensor.name = name
        network.mark_output(tensor)
    settings.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError(f"minimax_m2 {kind} engine build failed")
    return bytes(plan)


def build(request, writer):
    if (
        request.task != "text_continuation"
        or request.backend != "trt"
        or request.precision != "fp32"
    ):
        raise ValueError("minimax_m2 supports TensorRT FP32 dequantized text_continuation")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.quantization not in (None, "none", "fp8")
    ):
        raise ValueError("minimax_m2 supports one request, no KV cache or MTP, and fp8")
    # fp8 runs the checkpoint's own E4M3 weights and block scales as FP8 GEMMs.
    compute = "fp8" if request.quantization == "fp8" else "fp32"
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("minimax_m2 does not support max_prefill_tokens")
    if request.dynamic_kv_cache:
        raise NotImplementedError("minimax_m2 does not support dynamic_kv_cache")
    if any(
        v is not None for v in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("minimax_m2 supports text input only")
    capacity = request.max_sequence_length or 128
    if not 2 <= capacity <= 128:
        raise ValueError("minimax_m2 prefix and output capacity must be in 2..128")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    validate_config(config)
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {
        name: shard
        for name, shard in index.items()
        if name in {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        or (name.startswith("model.layers.") and int(name.split(".")[2]) < 62)
    }
    if not selected or any(Path(shard).name != shard for shard in selected.values()):
        raise ValueError("minimax_m2 invalid checkpoint index")
    for shard in set(selected.values()):
        if not (directory / shard).is_file():
            raise FileNotFoundError(directory / shard)
    writer.set_header(family="minimax_m2", task=request.task, backend=request.backend)
    for kind in ("embedding", "attention", "route", "expert", "merge", "head"):
        writer.add_bytes(kind + ".plan", engine(kind, capacity, request.verbose, compute))
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    inventory = {}
    # A section per tensor permits bounded reads using the existing BundleReader.
    # FP8 checkpoint payloads stay packed; no expanded 4-byte checkpoint copy is needed.
    for shard in sorted(set(selected.values())):
        with safe_open(str(directory / shard), framework="pt", device="cpu") as reader:
            for name in sorted(n for n, s in selected.items() if s == shard):
                value = reader.get_tensor(name)
                dtype = str(value.dtype).removeprefix("torch.")
                if dtype not in {"float32", "bfloat16", "float8_e4m3fn"}:
                    raise ValueError(f"minimax_m2 unsupported tensor dtype: {name}: {dtype}")
                section = "w" + str(len(inventory))
                writer.add_bytes(section, value.contiguous().view(torch.uint8).numpy().tobytes())
                inventory[name] = {"section": section, "dtype": dtype, "shape": list(value.shape)}
    writer.add_bytes("weights.json", json.dumps(inventory).encode())
    generation_path = directory / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.is_file() else config
    eos = generation.get("eos_token_id", config.get("eos_token_id"))
    eos = eos if isinstance(eos, list) else [eos]
    if not eos or any(not isinstance(v, int) or not 0 <= v < 200064 for v in eos):
        raise ValueError("minimax_m2 requires valid checkpoint EOS token IDs")
    writer.add_bytes(
        "runtime.json",
        json.dumps(
            {
                "max_sequence_length": capacity,
                "eos_token_ids": eos,
                "num_layers": 62,
                "hidden_size": 3072,
                "vocab_size": 200064,
                "precision": "fp32",
                "quantization": "fp8" if compute == "fp8" else "none",
                "weight_semantics": "fp8_e4m3_128x128_tensorrt_dequantized_fp32",
            }
        ).encode(),
    )
