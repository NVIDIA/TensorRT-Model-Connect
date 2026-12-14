# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an Inkling image/audio-to-text bundle with streamed decoder weights."""

import json
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from .conditioning import Conditioning
from .graphs import Attention, Dense, Embed, FeedForward, Head, Media, Residual, Route
from .plan import BF16, PREFILL_ROWS, Input, Plan, compile_plan

TASK = "image_audio_text_to_text"
IMAGE_HEIGHT, IMAGE_WIDTH = 80, 120
MAX_AUDIO_SECONDS = 20
FP32 = torch.float32
I32 = torch.int32
ATTENTION = {
    "input_norm": "attn_norm.weight",
    "q_weight": "attn.wq_du.weight",
    "k_weight": "attn.wk_dv.weight",
    "v_weight": "attn.wv_dv.weight",
    "r_weight": "attn.wr_du.weight",
    "out_weight": "attn.wo_ud.weight",
    "q_norm": "attn.q_norm.weight",
    "k_norm": "attn.k_norm.weight",
    "relative": "attn.rel_logits_proj.proj",
    "k_conv": "attn.k_sconv.weight",
    "v_conv": "attn.v_sconv.weight",
    "attn_conv": "attn_sconv.weight",
}
DENSE = {
    "weight": "mlp_norm.weight",
    "packed": "mlp.w13_dn.weight",
    "down": "mlp.w2_md.weight",
    "scale": "mlp.global_scale",
    "conv": "mlp_sconv.weight",
}
ROUTER = {
    "weight": "mlp_norm.weight",
    "gate": "mlp.gate.weight",
    "correction": "mlp.gate.bias",
    "global_scale": "mlp.gate.global_scale",
    "packed": "mlp.shared_experts.shared_w13_weight",
    "down": "mlp.shared_experts.shared_w2_weight",
}
TAIL = {
    "embed": "model.llm.embed.weight",
    "embed_norm": "model.llm.embed_norm.weight",
    "head_norm": "model.llm.norm.weight",
    "unembed": "model.llm.unembed.weight",
}


def decoder_plans(config, capacity):
    h = config.hidden_size
    routed = config.n_routed_experts
    shared = config.n_shared_experts
    width = config.moe_intermediate_size
    dense = config.intermediate_size
    keep = config.conv_kernel_size - 1
    rows = {0: "rows"}
    history = {0: "cache"}
    hidden = Input((8, h), BF16, rows)
    plans = {
        "embed": Plan(Embed(config.rms_norm_eps), {"values": hidden, "weight": Input((h,))}, ("values_out",)),
        "dense": Plan(
            Dense(config), {"hidden": hidden, "weight": Input((h,)), "packed": Input((2 * dense, h)),
                            "down": Input((h, dense)), "scale": Input((1,)),
                            "conv": Input((h, 1, keep + 1)), "history": Input((keep, h), FP32)},
            ("next_hidden", "next_history"),
        ),
        "route": Plan(
            Route(config), {"hidden": hidden, "weight": Input((h,)), "gate": Input((routed + shared, h)),
                            "correction": Input((routed,), FP32), "global_scale": Input((1,), FP32),
                            "packed": Input((shared, width * 2, h)), "down": Input((shared, h, width))},
            ("normalized", "selected", "probabilities", "shared"),
        ),
        "expert": Plan(
            FeedForward(), {"x": Input((8, h), FP32, rows), "packed": Input((width * 2, h)),
                            "down": Input((h, width))}, ("contribution",),
        ),
        "residual": Plan(
            Residual(config.conv_kernel_size),
            {"hidden": hidden, "routed": Input((8, h), FP32, rows), "shared": Input((8, h), FP32, rows),
             "weight": Input((h, 1, keep + 1)), "history": Input((keep, h), FP32)},
            ("next_hidden", "next_history"),
        ),
        "head": Plan(
            Head(config), {"hidden": Input((1, h)), "weight": Input((h,)),
                           "unembed": Input((config.vocab_size, h))}, ("logits",),
        ),
    }
    for local in (False, True):
        graph = Attention(config, local=local)
        kv = graph.kv_heads * graph.dim
        q = graph.heads * graph.dim
        plan = Plan(
            graph,
            {
                "hidden": hidden,
                "q_pos": Input((8,), I32, rows),
                "k_pos": Input((16,), I32, {0: "total"}),
                "past_key": Input((8, graph.kv_heads, graph.dim), FP32, history),
                "past_value": Input((8, graph.kv_heads, graph.dim), FP32, history),
                "k_history": Input((keep, kv), FP32), "v_history": Input((keep, kv), FP32),
                "attn_history": Input((keep, h), FP32), "valid_keys": Input((16,), I32, {0: "total"}),
                "input_norm": Input((h,)), "q_weight": Input((q, h)), "k_weight": Input((kv, h)),
                "v_weight": Input((kv, h)), "r_weight": Input((graph.heads * graph.d_rel, h)),
                "out_weight": Input((h, q)), "q_norm": Input((graph.dim,)), "k_norm": Input((graph.dim,)),
                "relative": Input((graph.d_rel, graph.extent)), "k_conv": Input((kv, 1, keep + 1)),
                "v_conv": Input((kv, 1, keep + 1)), "attn_conv": Input((h, 1, keep + 1)),
            },
            ("next_hidden", "next_key", "next_value", "next_k_hist", "next_v_hist", "next_attn_hist"),
            cache_max=capacity + 1,
        )
        plans["local" if local else "global"] = plan
    return plans


def directory_inventory(checkpoint, config):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    layers = []
    keys = set(TAIL.values())
    for position, (attn_type, mlp_type) in enumerate(zip(config.layer_types, config.mlp_layer_types, strict=True)):
        prefix = f"model.llm.layers.{position}."
        attention = {key: prefix + value for key, value in ATTENTION.items()}
        route = mlp_type == "sparse"
        mlp = {key: prefix + value for key, value in (ROUTER if route else DENSE).items()}
        experts = {key: prefix + value for key, value in {
            "packed": "mlp.experts.w13_weight", "down": "mlp.experts.w2_weight",
        }.items()} if route else {}
        keys.update(attention.values())
        keys.update(mlp.values())
        keys.update(experts.values())
        residual = prefix + "mlp_sconv.weight" if route else ""
        if residual:
            keys.add(residual)
        layers.append({
            "attention": attention, "mlp": mlp, "experts": experts, "residual": residual,
            "local": attn_type == "hybrid_sliding",
        })
    media = sorted(name for name in index if name.startswith(("model.audio.", "model.visual.")))
    if len(media) != 10:
        raise ValueError("unexpected Inkling media inventory")
    if keys - index.keys():
        raise ValueError(f"missing Inkling tensors: {sorted(keys - index.keys())[:8]}")
    shards = {}
    for key in sorted(keys):
        name = index[key]
        if not re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", name):
            raise ValueError(f"invalid Inkling shard {name}")
        shards.setdefault(name, []).append(key)
    views = {}
    for name, names in shards.items():
        path = checkpoint / name
        with path.open("rb") as file:
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size <= 32 * 1024 * 1024:
                raise ValueError(f"invalid Inkling safetensors header for {name}")
            header = json.loads(file.read(size))
        payload = path.stat().st_size - 8 - size
        for key in names:
            tensor = header[key]
            start, end = tensor["data_offsets"]
            if start < 0 or end <= start or end > payload:
                raise ValueError(f"invalid Inkling tensor range for {key}")
            shape, dtype = tensor["shape"], tensor["dtype"]
            element_bytes = {"BF16": 2, "F32": 4}.get(dtype)
            if (
                element_bytes is None
                or not 1 <= len(shape) <= 3
                or any(type(dimension) is not int or not 0 < dimension <= 262144 for dimension in shape)
                or end - start != math.prod(shape) * element_bytes
            ):
                raise ValueError(f"invalid Inkling tensor shape, dtype or byte length for {key}")
            views[key] = {
                "shard": name, "offset": start + 8 + size, "length": end - start,
                "shape": shape, "dtype": dtype,
            }
    return shards, views, layers, {name: index[name] for name in media}


def media_plan(checkpoint, config, processor, names):
    from transformers.models.inkling.modeling_inkling import InklingAudioModel, InklingVisionModel

    with torch.device("meta"):
        audio = InklingAudioModel(config.audio_config)
        vision = InklingVisionModel(config.vision_config)
    weights = {}
    for key, name in names.items():
        with safe_open(checkpoint / name, framework="pt") as reader:
            weights[key] = reader.get_tensor(key).float()
    folds = [(layer.t_fold, layer.hw_fold) for layer in vision.encoder_layers]
    eps = [audio.norm.variance_epsilon, *[
        layer.layer_norm.variance_epsilon for layer in vision.encoder_layers if layer.add_norm
    ], vision.final_norm.variance_epsilon]
    geometry = config.audio_config
    tower = Conditioning(weights, geometry.n_mel_bins, geometry.mel_vocab_size, folds, eps)
    extractor = processor.feature_extractor
    hop = extractor.hop_length
    start = extractor.n_fft - hop
    sample_min = start + hop
    max_samples = MAX_AUDIO_SECONDS * extractor.sampling_rate
    sample_max = start + ((max_samples + hop - 1) // hop) * hop
    patch = processor.image_processor.size["height"]
    image_rows = ((IMAGE_HEIGHT + patch - 1) // patch) * (IMAGE_WIDTH // patch + 1)
    graph = Media(extractor, processor.bin_centers, tower)
    plan = Plan(
        graph, {"padded_wave": Input((1, 1, sample_min + hop), FP32, {2: "samples"}),
                "patches": Input((image_rows, 2, patch, patch, 3), FP32)},
        ("audio", "image"), cache_min=sample_min, cache_max=sample_max,
    )
    return plan, {
        "image_rows": image_rows, "patch": patch, "height": IMAGE_HEIGHT, "width": IMAGE_WIDTH,
        "image_mean": processor.image_processor.image_mean, "image_std": processor.image_processor.image_std,
        "sample_rate": extractor.sampling_rate, "hop": hop, "audio_pad": start,
        "max_samples": max_samples,
    }


def stop_ids(tokenizer):
    vocabulary = tokenizer.get_vocab()
    stops = {vocabulary[name] for name in ("<|endoftext|>", "<|content_model_end_sampling|>")}
    if tokenizer.eos_token_id is not None:
        stops.add(tokenizer.eos_token_id)
    return sorted(stops)


def prompt_layout(processor):
    tokenizer = processor.tokenizer
    prompt_key = "START_INKLING_USER_PROMPT_f403bc9_END"
    rendered = processor.apply_chat_template(
        [{"role": "user", "content": [
            {"type": "image"}, {"type": "audio"}, {"type": "text", "text": prompt_key},
        ]}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="none",
    )
    remaining = rendered
    fragments = []
    for marker in (processor.image_token, processor.audio_token, prompt_key):
        if remaining.count(marker) != 1:
            raise ValueError(f"Inkling chat template did not emit one {marker!r} marker")
        beginning, remaining = remaining.split(marker)
        fragments.append(beginning)
    fragments.append(remaining)
    return {
        "prompt_fragments": fragments,
        "stops": stop_ids(tokenizer),
    }


def build(request, writer):
    from transformers import AutoProcessor, InklingConfig

    if request.task != TASK or request.backend != "trt" or request.precision != "bf16":
        raise ValueError("Inkling requires image_audio_text_to_text, TensorRT and bf16")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("Inkling supports one conversation and one device per bundle")
    if request.dynamic_kv_cache:
        raise NotImplementedError("inkling does not support dynamic_kv_cache")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("unsupported Inkling quantization or cache options")
    if request.image_height not in (None, IMAGE_HEIGHT) or request.image_width not in (None, IMAGE_WIDTH):
        raise ValueError("Inkling's initial image profile is 80 by 120 pixels")
    if request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise ValueError("Inkling accepts still images, audio and text")
    checkpoint = Path(request.model_dir)
    config = InklingConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.architectures != ["InklingForConditionalGeneration"]:
        raise ValueError("checkpoint is not Inkling")
    text = config.text_config
    rows = request.max_sequence_length or 1024
    if not 512 <= rows <= 4096:
        raise ValueError("Inkling supports max_sequence_length between 512 and 4096")
    shards, weights, layers, media = directory_inventory(checkpoint, text)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    media, media_geometry = media_plan(checkpoint, config, processor, media)
    writer.set_header(family="inkling", task=request.task, backend=request.backend)
    for name, definition in {"media": media, **decoder_plans(text, rows)}.items():
        with TemporaryDirectory(prefix=f"trtmc-inkling-{name}-") as folder, writer.open_section(
            name + ".plan"
        ) as section:
            compile_plan(definition, section, folder, verbose=request.verbose)
    for shard in shards:
        with (checkpoint / shard).open("rb") as source, writer.open_section(shard) as section:
            shutil.copyfileobj(source, section, length=16 * 1024 * 1024)
    writer.add_bytes("tokenizer.json", (checkpoint / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {
        **prompt_layout(processor), **media_geometry,
        "rows": rows, "hidden": text.hidden_size, "vocab": text.vocab_size,
        "out_vocab": text.unpadded_vocab_size, "routed": text.num_experts_per_tok,
        "prefill_rows": PREFILL_ROWS, "tail": TAIL, "weights": weights, "layers": layers,
    })
