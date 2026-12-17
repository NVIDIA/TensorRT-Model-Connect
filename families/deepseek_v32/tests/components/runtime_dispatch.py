# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a small local fixture with the pinned checkpoint's sparse threshold."""

import json
from string import ascii_lowercase

INDEX_TOPK = 2048
CAPACITY = 2304


def make_checkpoint(root):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import DeepseekV32Config, DeepseekV32ForCausalLM

    root.mkdir()
    tokens = ["<bos>", "<eos>", *ascii_lowercase]
    tokenizer = Tokenizer(models.BPE({token: i for i, token in enumerate(tokens)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.save(str(root / "tokenizer.json"))

    config = DeepseekV32Config(
        vocab_size=len(tokens),
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        first_k_dense_replace=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=INDEX_TOPK,
        max_position_embeddings=CAPACITY,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8121)
        model = DeepseekV32ForCausalLM(config)
    weights = {name: tensor.bfloat16().contiguous() for name, tensor in model.state_dict().items()}
    shard = "model-00001-of-00001.safetensors"
    save_file(weights, root / shard)
    index = {"weight_map": dict.fromkeys(weights, shard)}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    data = config.to_dict()
    data["architectures"] = ["DeepseekV32ForCausalLM"]
    data["quantization_config"] = {"weight_block_size": [128, 128]}
    (root / "config.json").write_text(json.dumps(data), encoding="utf-8")
    return tokenizer
