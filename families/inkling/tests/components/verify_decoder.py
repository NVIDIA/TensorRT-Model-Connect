# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the pinned Inkling attention cache and routed/shared expert weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from .checkpoint import PIN
from ...decoder import Router
from ...graphs import Attention

ATTENTION_KEYS = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn.wq_du.weight": "self_attn.q_proj.weight",
    "attn.wk_dv.weight": "self_attn.k_proj.weight",
    "attn.wv_dv.weight": "self_attn.v_proj.weight",
    "attn.wr_du.weight": "self_attn.r_proj.weight",
    "attn.wo_ud.weight": "self_attn.o_proj.weight",
    "attn.q_norm.weight": "self_attn.q_norm.weight",
    "attn.k_norm.weight": "self_attn.k_norm.weight",
    "attn.rel_logits_proj.proj": "self_attn.rel_logits_proj.proj",
    "attn.k_sconv.weight": "self_attn.k_sconv.conv1d.weight",
    "attn.v_sconv.weight": "self_attn.v_sconv.conv1d.weight",
    "attn_sconv.weight": "attn_sconv.conv1d.weight",
}


def comparisons(checkpoint, weights_path, conditioning):
    from transformers import InklingConfig
    from transformers.models.inkling.modeling_inkling import InklingDecoderLayer, InklingTopkRouter

    if checkpoint.name != PIN:
        raise ValueError(f"expected checkpoint directory named {PIN}")
    torch.set_num_threads(8)
    text = InklingConfig.from_pretrained(checkpoint, local_files_only=True).text_config
    text._attn_implementation = "eager"
    weights = load_file(weights_path)
    attention = {
        mapped: weights["model.llm.layers.0." + source].float()
        for source, mapped in ATTENTION_KEYS.items()
    }
    routed = {
        "weight": weights["model.llm.layers.2.mlp.gate.weight"].float(),
        "global_scale": weights["model.llm.layers.2.mlp.gate.global_scale"].float(),
        "e_score_correction_bias": weights["model.llm.layers.2.mlp.gate.bias"].float(),
    }
    with np.load(conditioning) as data:
        audio = torch.from_numpy(data["audio"])[0]
        image = torch.from_numpy(data["image"])[:, 0]
    hidden = torch.cat((image, audio), dim=0).contiguous()
    with torch.device("meta"):
        layer = InklingDecoderLayer(text, 0).eval()
        ref_router = InklingTopkRouter(text).eval()
    for part in ("input_layernorm", "self_attn", "attn_sconv"):
        getattr(layer, part).load_state_dict(
            {name.removeprefix(part + "."): tensor for name, tensor in attention.items()
             if name.startswith(part + ".")},
            strict=True, assign=True,
        )
    ref_router.load_state_dict(routed, strict=True, assign=True)
    native = Attention(text, local=True).eval()
    router = Router(text).eval()
    count = hidden.shape[0]
    position = torch.arange(count, dtype=torch.int32)
    causal = position[:, None] >= position[None, :]
    additive = torch.zeros((1, 1, count, count)).masked_fill(~causal, float("-inf"))
    width = native.kv_heads * native.dim
    initial = (
        torch.zeros((1, native.kv_heads, native.dim)),
        torch.zeros((1, native.kv_heads, native.dim)),
        torch.zeros(native.keep, width),
        torch.zeros(native.keep, width),
        torch.zeros(native.keep, text.hidden_size),
    )
    with torch.inference_mode():
        normed = layer.input_layernorm(hidden[None])
        expected = hidden + layer.attn_sconv(layer.self_attn(normed, additive)[0])[0]
        sentinel = torch.tensor([-1], dtype=torch.int32)
        before_positions = torch.cat((sentinel, position[:-1]))
        after_positions = torch.cat((sentinel, position))
        padding = torch.zeros(1, dtype=torch.int32)
        valid = torch.ones(count, dtype=torch.int32)
        tensors = tuple(attention[mapped] for mapped in ATTENTION_KEYS.values())
        prefill = (
            hidden[:-1], position[:-1], before_positions, *initial,
            torch.cat((padding, valid[:-1])), *tensors,
        )
        output, *cache = native(*prefill)
        continuation = (
            hidden[-1:], position[-1:], after_positions, *cache,
            torch.cat((padding, valid)), *tensors,
        )
        after = native(*continuation)[0]
        actual = torch.cat((output, after), dim=0)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.001)

        router_inputs = (
            expected, routed["weight"], routed["e_score_correction_bias"], routed["global_scale"]
        )
        _, probs, indices, shared = ref_router(expected)
        native_indices, native_probs, native_shared = router(*router_inputs)
        def sorted_scores(ids, scores):
            order = ids.argsort(dim=-1)
            return ids.gather(-1, order), scores.gather(-1, order)

        expected_sorted = sorted_scores(indices, probs)
        native_sorted = sorted_scores(native_indices.long(), native_probs)
        torch.testing.assert_close(native_sorted[0], expected_sorted[0], atol=0, rtol=0)
        torch.testing.assert_close(native_sorted[1], expected_sorted[1], atol=0.00001, rtol=0.001)
        torch.testing.assert_close(native_shared, shared, atol=0.00001, rtol=0.001)
    return {
        "checkpoint": PIN,
        "scope": "layer 0 local attention and cached continuation, layer 2 routed and shared expert probabilities",
        "image_rows": image.shape[0],
        "audio_rows": audio.shape[0],
        "prefill_rows": count - 1,
        "decode_rows": 1,
        "attention_max_abs": float((actual - expected).abs().max()),
        "routing_matches": int(indices.numel()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--conditioning", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = comparisons(args.checkpoint, args.weights, args.conditioning)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
