# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build complete Mistral 4 conditional generation with FP32 computation."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "conditional_text_generation":
        raise ValueError("mistral4 supports conditional_text_generation")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("mistral4 builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mistral4 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mistral4 does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("mistral4 builds one instruction on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("mistral4 uses FP32 arithmetic with lossless BF16 weight storage")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("mistral4 supports its language model")
    if request.max_sequence_length not in (None, 64):
        raise NotImplementedError("mistral4 builds the 64-token complete-prefix profile")
    directory = Path(request.model_dir)
    raw_config = json.loads((directory / "config.json").read_text())
    if raw_config.get("model_type") != "mistral4":
        raise ValueError("mistral4 requires model_type=mistral4")
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoTokenizer
    from transformers.models.mistral4.modeling_mistral4 import (
        Mistral4Config,
        Mistral4DecoderLayer,
        Mistral4RotaryEmbedding,
    )
    from . import graph
    from .weights import WeightReader

    torch.set_float32_matmul_precision("highest")
    config = Mistral4Config.from_dict(raw_config)
    required = {
        "hidden_size": 4096,
        "vocab_size": 131072,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_local_experts": 89,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "q_lora_rank": 1024,
        "kv_lora_rank": 256,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "first_k_dense_replace": 0,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "rope_interleave": True,
        "norm_topk_prob": True,
    }
    if any(getattr(config, name, None) != value for name, value in required.items()):
        raise NotImplementedError("mistral4 requires the complete published REAP-89e topology")
    if config.rope_parameters.get("rope_type") != "yarn" or config.sliding_window is not None:
        raise NotImplementedError("mistral4 requires global attention and published YaRN positions")
    config._attn_implementation = "eager"
    with init_empty_weights():
        modules = {
            "embedding": graph.EmbeddingGraph(config),
            "layer": graph.LayerGraph(Mistral4DecoderLayer(config, 0), config.num_experts_per_tok),
            "head": graph.HeadGraph(config),
        }
    mappings = {
        "embedding": {"embedding.weight": "model.embed_tokens.weight"},
        "head": {"norm.weight": "model.norm.weight", "head.weight": "lm_head.weight"},
    }
    layer_names = list(modules["layer"].state_dict())
    for layer in range(config.num_hidden_layers):
        mappings["layer" + str(layer)] = {
            name: "model.layers." + str(layer) + "." + name.removeprefix("model.")
            for name in layer_names
        }
    expected = {}
    for group, mapping in mappings.items():
        module = modules["layer" if group.startswith("layer") else group]
        shapes = module.state_dict()
        expected.update({source: list(shapes[name].shape) for name, source in mapping.items()})
    reader = WeightReader(directory, expected)
    try:
        writer.set_header(family="mistral4", task=request.task, backend=request.backend)
        rotary = Mistral4RotaryEmbedding(config).cuda()
        with torch.inference_mode():
            cos, sin = rotary(
                torch.zeros(1, 64, 4096, device="cuda"),
                torch.arange(64, device="cuda")[None],
            )
        if cos.shape != (1, 64, 64) or sin.shape != cos.shape:
            raise ValueError("mistral4 invalid rotary geometry")
        writer.add_bytes("cos.f32", cos.cpu().contiguous().numpy().tobytes())
        writer.add_bytes("sin.f32", sin.cpu().contiguous().numpy().tobytes())
        del rotary
        inputs = {
            "embedding": (
                (torch.ones(1, 4, dtype=torch.int32),),
                ("input_ids",),
                "hidden",
                (None,),
            ),
            "layer": (
                (torch.zeros(1, 4, 4096), cos[:, :4].cpu(), sin[:, :4].cpu()),
                ("hidden", "cos", "sin"),
                "next_hidden",
                (4096, 64, 64),
            ),
            "head": ((torch.zeros(1, 4, 4096),), ("hidden",), "logits", (4096,)),
        }
        with tempfile.TemporaryDirectory(prefix="mistral4-") as temporary:
            for group in ("embedding", "layer", "head"):
                values, names, output, widths = inputs[group]
                module = modules.pop(group)
                module = reader.assign(module, mappings["layer0" if group == "layer" else group])
                plan, metadata = graph.export_plan(
                    module,
                    values,
                    names,
                    output,
                    Path(temporary) / group,
                    widths,
                    verbose=bool(request.verbose),
                )
                if [name for name, _ in metadata] != list(
                    mappings["layer0" if group == "layer" else group]
                ):
                    raise RuntimeError("mistral4 engine parameter order changed")
                writer.add_bytes(group + ".plan", plan)
                del module, plan
        weight_groups = reader.archive(writer, mappings)
    finally:
        reader.close()
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, fix_mistral_regex=True
    )
    marker = "PROMPT_PLACEHOLDER"
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    if formatted.count(marker) != 1:
        raise ValueError("mistral4 invalid instruction template")
    prefix, suffix = formatted.split(marker)
    if not prefix.endswith("[INST]") or not suffix.startswith("[/INST]"):
        raise ValueError("mistral4 requires the published instruction boundaries")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    specials = [entry for entry in backend["added_tokens"] if entry["special"]]
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "layers": 36,
            "hidden_size": 4096,
            "vocab_size": 131072,
            "max_sequence_length": 64,
            "max_initial_tokens": 48,
            "eos_token_id": config.eos_token_id,
            "prefix_ids": prefix_ids,
            "suffix_ids": suffix_ids,
            "special_token_ids": [entry["id"] for entry in specials],
            "control_strings": [entry["content"] for entry in specials],
            "weights": weight_groups,
        },
    )
