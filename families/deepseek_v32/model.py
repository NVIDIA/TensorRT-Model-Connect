# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the DeepSeek V3.2 compressed-cache text decoder and weight sections."""

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .graphs import Attention, DenseBlock, FeedForward, Head, Projection, RoutedBlock
from .plan import PREFILL_ROWS, compile_plan
DEFAULT_ROWS = 2304
BF16 = torch.bfloat16
FP32 = torch.float32
I32 = torch.int32

PROJECTION = {
    "norm": "input_layernorm.weight",
    "q_a": "self_attn.q_a_proj.weight",
    "q_a_norm": "self_attn.q_a_layernorm.weight",
    "q_b": "self_attn.q_b_proj.weight",
    "kv_a": "self_attn.kv_a_proj_with_mqa.weight",
    "kv_norm": "self_attn.kv_a_layernorm.weight",
    "ix_q": "self_attn.indexer.wq_b.weight",
    "ix_k": "self_attn.indexer.wk.weight",
    "ix_norm": "self_attn.indexer.k_norm.weight",
    "ix_bias": "self_attn.indexer.k_norm.bias",
    "ix_weight": "self_attn.indexer.weights_proj.weight",
}
ATTENTION = {"kv_b": "self_attn.kv_b_proj.weight", "output": "self_attn.o_proj.weight"}
DENSE = {"norm": "post_attention_layernorm.weight",
         **{name: f"mlp.{name}_proj.weight" for name in ("gate", "up", "down")}}
ROUTED = {"norm": "post_attention_layernorm.weight", "router": "mlp.gate.weight",
          "bias": "mlp.gate.e_score_correction_bias",
          **{name: f"mlp.shared_experts.{name}_proj.weight" for name in ("gate", "up", "down")}}


@dataclass(frozen=True)
class Input:
    shape: tuple[int, ...]
    dtype: torch.dtype = BF16
    dynamic: dict[int, str] | None = None


@dataclass(frozen=True)
class Plan:
    graph: torch.nn.Module
    inputs: dict[str, Input]
    outputs: tuple[str, ...]
    cache_min: int = 1
    cache_max: int = 1


def plans(config, capacity):
    h = config.hidden_size
    nh = config.num_attention_heads
    nope = config.qk_nope_head_dim
    rope = config.qk_rope_head_dim
    rank = config.kv_lora_rank
    qrank = config.q_lora_rank
    ix_dim = config.index_head_dim
    ix_heads = config.index_n_heads
    v = config.v_head_dim
    width = config.moe_intermediate_size
    dense_width = config.intermediate_size
    row = {0: "rows"}
    cache = {0: "cache"}
    hidden = Input((8, h), BF16, row)
    result = {
        "project": Plan(
            Projection(config),
            {
                "hidden": hidden,
                "cos": Input((8, rope // 2), FP32, row),
                "sin": Input((8, rope // 2), FP32, row),
                "norm": Input((h,), FP32),
                "q_a": Input((qrank, h)),
                "q_a_norm": Input((qrank,), FP32),
                "q_b": Input((nh * (nope + rope), qrank)),
                "kv_a": Input((rank + rope, h)),
                "kv_norm": Input((rank,), FP32),
                "ix_q": Input((ix_heads * ix_dim, qrank)),
                "ix_k": Input((ix_dim, h)),
                "ix_norm": Input((ix_dim,), FP32),
                "ix_bias": Input((ix_dim,), FP32),
                "ix_weight": Input((ix_heads, h)),
            },
            ("content_q", "rope_q", "latent", "rope_k", "ix_q_out", "ix_k_out", "coefficient"),
        ),
        "dense": Plan(
            DenseBlock(config.rms_norm_eps),
            {"hidden": hidden, "norm": Input((h,), FP32), "gate": Input((dense_width, h)),
             "up": Input((dense_width, h)), "down": Input((h, dense_width))},
            ("next_hidden",),
        ),
        "router": Plan(
            RoutedBlock(config),
            {"hidden": hidden, "norm": Input((h,), FP32), "router": Input((config.n_routed_experts, h)),
             "bias": Input((config.n_routed_experts,), FP32), "gate": Input((width * config.n_shared_experts, h)),
             "up": Input((width * config.n_shared_experts, h)), "down": Input((h, width * config.n_shared_experts))},
            ("normalized", "ids", "probabilities", "shared"),
        ),
        "expert": Plan(
            FeedForward(),
            {"hidden": hidden, "gate": Input((width, h)), "up": Input((width, h)), "down": Input((h, width))},
            ("value",),
        ),
        "head": Plan(
            Head(config.rms_norm_eps),
            {"hidden": Input((1, h)), "norm": Input((h,), FP32), "weight": Input((config.vocab_size, h))},
            ("logits",),
        ),
    }
    for sparse in (False, True):
        if sparse and capacity <= config.index_topk:
            continue
        k = config.index_topk if sparse else 8
        inputs = {
            "hidden": hidden,
            "content_q": Input((8, nh, nope), FP32, row),
            "rope_q": Input((8, nh, rope), FP32, row),
            "latent": Input((k, rank), FP32, cache),
            "rope_k": Input((k, rope), FP32, cache),
            "valid_mask": Input((8, k), I32, {0: "rows", 1: "cache"}),
            "kv_b": Input((nh * (nope + v), rank)),
            "output": Input((h, nh * v)),
        }
        if sparse:
            inputs.update({
                "ix_q": Input((8, ix_heads, ix_dim), FP32, row),
                "ix_k": Input((k, ix_dim), FP32, cache),
                "coefficient": Input((8, ix_heads), FP32, row),
            })
        result["sparse" if sparse else "attention"] = Plan(
            Attention(config, sparse=sparse), inputs, ("next_hidden",),
            k if sparse else 1, capacity if sparse else min(capacity, config.index_topk),
        )
    return result


def weight_inventory(checkpoint, config):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    layers = []
    for i in range(config.num_hidden_layers):
        prefix = f"model.layers.{i}."
        is_dense = i < config.first_k_dense_replace
        weights = {name: {k: prefix + v for k, v in schema.items()} for name, schema in (
            ("project", PROJECTION), ("attention", ATTENTION), ("mlp", DENSE if is_dense else ROUTED),
        )}
        keys.update(key for group in weights.values() for key in group.values())
        experts = []
        if not is_dense:
            for j in range(config.n_routed_experts):
                expert = {name: prefix + f"mlp.experts.{j}.{name}_proj.weight" for name in ("gate", "up", "down")}
                experts.append(expert)
                keys.update(expert.values())
        layers.append({**weights, "experts": experts})
    keys.update(name + "_scale_inv" for name in tuple(keys) if name + "_scale_inv" in index)
    missing = keys - index.keys()
    if missing:
        raise ValueError(f"missing DeepSeek V3.2 weights: {sorted(missing)[:8]}")
    shards = {}
    for name in sorted(keys):
        shard = index[name]
        if not re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", shard):
            raise ValueError(f"unexpected checkpoint shard {shard}")
        shards.setdefault(shard, []).append(name)
    inventory = {}
    for shard, names in sorted(shards.items()):
        path = checkpoint / shard
        with path.open("rb") as source:
            size = int.from_bytes(source.read(8), "little")
            if not 0 < size <= 32 * 1024 * 1024:
                raise ValueError(f"invalid safetensors header length for {shard}")
            header = json.loads(source.read(size))
        payload = path.stat().st_size - 8 - size
        for name in names:
            item = header[name]
            start, end = item["data_offsets"]
            if start < 0 or end <= start or end > payload:
                raise ValueError(f"invalid checkpoint byte range for {name}")
            inventory[name] = {
                "shard": shard, "offset": 8 + size + start, "length": end - start,
                "shape": item["shape"], "dtype": item["dtype"],
            }
    for name, item in inventory.items():
        if item["dtype"] == "F8_E4M3" and name + "_scale_inv" not in inventory:
            raise ValueError(f"missing FP8 inverse scale for {name}")
    return shards, inventory, layers


def build(request, writer):
    from transformers import DeepseekV32Config
    from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32RotaryEmbedding

    if request.task != "text_generation" or request.backend != "trt" or request.precision != "bf16":
        raise ValueError("DeepSeek V3.2 requires text_generation, trt, and bf16 execution")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("DeepSeek V3.2 uses one device with host-streamed experts")
    if request.dynamic_kv_cache:
        raise NotImplementedError("deepseek_v32 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deepseek_v32 does not support max_prefill_tokens")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("unsupported DeepSeek V3.2 build options")
    if any(value is not None for value in (
        request.image_height, request.image_width, request.video_num_frames, request.mtp_seq_len
    )):
        raise ValueError("unsupported DeepSeek V3.2 modality or draft")
    checkpoint = Path(request.model_dir)
    config = DeepseekV32Config.from_pretrained(checkpoint, local_files_only=True)
    if config.architectures != ["DeepseekV32ForCausalLM"] or config.hidden_act != "silu":
        raise ValueError("checkpoint is not DeepSeek V3.2")
    eos = config.eos_token_id
    if isinstance(eos, list) and len(eos) == 1:
        eos = eos[0]
    if any(
        type(token) is not int or not 0 <= token < config.vocab_size
        for token in (config.bos_token_id, eos)
    ):
        raise ValueError("DeepSeek V3.2 requires one valid BOS and one valid EOS token ID")
    capacity = request.max_sequence_length or DEFAULT_ROWS
    if not 32 <= capacity <= 4096:
        raise ValueError("DeepSeek V3.2 bundle capacity must be between 32 and 4096 rows")
    shards, inventory, layers = weight_inventory(checkpoint, config)
    writer.set_header(family="deepseek_v32", task=request.task, backend=request.backend)
    for name, plan in plans(config, capacity).items():
        with TemporaryDirectory(prefix=f"trtmc-deepseek-{name}-") as folder, writer.open_section(
            name + ".plan"
        ) as output:
            compile_plan(plan, output, folder, verbose=request.verbose)
    for name in shards:
        with (checkpoint / name).open("rb") as source, writer.open_section(name) as output:
            shutil.copyfileobj(source, output, length=16 * 1024 * 1024)
    with torch.inference_mode():
        pos = torch.arange(capacity)[None]
        cosine, sine = DeepseekV32RotaryEmbedding(config)(torch.zeros((1,)), pos)
    width = config.qk_rope_head_dim // 2
    for name, array in (("cos", cosine), ("sin", sine)):
        writer.add_bytes(name + ".bin", array[0, :, :width].contiguous().float().numpy().tobytes())
    writer.add_bytes("tokenizer.json", (checkpoint / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {
        "capacity": capacity, "prefill_rows": PREFILL_ROWS, "topk": config.index_topk,
        "rope_width": width, "hidden": config.hidden_size, "vocab": config.vocab_size,
        "routed": config.num_experts_per_tok, "bos": config.bos_token_id, "eos": eos,
        "block": config.quantization_config["weight_block_size"],
        "weights": inventory, "layers": layers,
    })
