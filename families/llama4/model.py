# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a single-GPU native BF16 Llama 4 multimodal bundle."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Callable

import numpy as np

from .checkpoint import CheckpointWeights
from .config import (
    DEFAULT_STAGE_LAYERS,
    Llama4Config,
    PreprocessorConfig,
    read_checkpoint_bytes,
    read_checkpoint_json,
    read_json_bytes,
)

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter
    from .graph import Graph


# Exact o200k_base split regex from OpenAI tiktoken (MIT License; see families/llama4/NOTICE).
O200K_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _validate_tokenizer(
    root: Path, cfg: Llama4Config
) -> tuple[bytes, dict[str, int], int, list[int]]:
    from tokenizers import Tokenizer, pre_tokenizers

    source = read_checkpoint_bytes(root, "tokenizer.json", max_bytes=128 << 20, required=True)
    if not source:
        raise ValueError("Llama 4 tokenizer.json must not be empty")
    raw = read_json_bytes(source, "tokenizer.json")
    loaded = Tokenizer.from_str(source.decode("utf-8"))
    vocab = loaded.get_vocab()
    if not vocab or max(vocab.values()) >= cfg.text.vocab_size:
        raise ValueError("Llama 4 tokenizer.json contains a token ID outside embed_tokens")

    if raw.get("version") != "1.0":
        raise ValueError("Llama 4 tokenizer.json requires version '1.0'")
    for key in ("normalizer", "truncation", "padding"):
        if key not in raw or raw[key] is not None:
            raise ValueError(f"Llama 4 tokenizer.json does not support {key}")

    pre = raw.get("pre_tokenizer")
    expected_pre = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": O200K_SPLIT_PATTERN},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": False,
            },
        ],
    }
    if pre != expected_pre:
        raise ValueError("Llama 4 tokenizer.json has an unsupported pre_tokenizer layout")

    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("Llama 4 tokenizer.json requires ByteLevel decoder")

    post = raw.get("post_processor")
    if (
        not isinstance(post, dict)
        or post.get("type") != "Sequence"
        or not isinstance(post.get("processors"), list)
        or len(post["processors"]) != 2
        or post["processors"][0].get("type") != "ByteLevel"
        or post["processors"][1].get("type") != "TemplateProcessing"
    ):
        raise ValueError("Llama 4 tokenizer.json requires ByteLevel + TemplateProcessing")
    template = post["processors"][1]
    single = template.get("single")
    if not isinstance(single, list) or len(single) != 2:
        raise ValueError("Llama 4 tokenizer.json TemplateProcessing.single must have 2 items")
    if any(not isinstance(op, dict) or len(op) != 1 for op in single):
        raise ValueError("Llama 4 tokenizer template item must contain one operation")
    if "SpecialToken" not in single[0] or "Sequence" not in single[1]:
        raise ValueError("Llama 4 tokenizer template must prepend BOS before Sequence A")
    if (
        single[0]["SpecialToken"].get("type_id") != 0
        or single[1]["Sequence"].get("id") != "A"
        or single[1]["Sequence"].get("type_id") != 0
    ):
        raise ValueError("Llama 4 tokenizer template requires Sequence A with type_id=0")
    bos_name = single[0]["SpecialToken"].get("id")
    special_map = template.get("special_tokens")
    if (
        not isinstance(special_map, dict)
        or len(special_map) != 1
        or bos_name not in special_map
        or special_map[bos_name].get("id") != bos_name
        or special_map[bos_name].get("ids") != [cfg.text.bos_token_id]
        or special_map[bos_name].get("tokens") != [bos_name]
    ):
        raise ValueError("Llama 4 tokenizer template BOS does not match text_config.bos_token_id")

    model = raw.get("model")
    if not isinstance(model, dict):
        raise ValueError("Llama 4 tokenizer.json missing model object")
    for option, expected in (
        ("type", "BPE"),
        ("dropout", None),
        ("unk_token", None),
        ("continuing_subword_prefix", None),
        ("end_of_word_suffix", None),
        ("fuse_unk", False),
        ("byte_fallback", False),
        ("ignore_merges", True),
    ):
        if option not in model or model[option] != expected:
            raise ValueError(f"Llama 4 tokenizer.json has unsupported BPE {option}")

    base_vocab = model.get("vocab")
    if not isinstance(base_vocab, dict) or not base_vocab:
        raise ValueError("Llama 4 tokenizer.json requires a non-empty base vocab")
    if any(not isinstance(k, str) or not k for k in base_vocab):
        raise ValueError("Llama 4 tokenizer.json base vocab tokens must be non-empty strings")
    if any(type(v) is not int for v in base_vocab.values()):
        raise ValueError("Llama 4 tokenizer.json base vocab IDs must be integers")
    if set(base_vocab.values()) != set(range(len(base_vocab))):
        raise ValueError("Llama 4 tokenizer.json base vocab IDs must be contiguous from 0")
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if any(sym not in base_vocab for sym in alphabet):
        raise ValueError("Llama 4 tokenizer.json missing ByteLevel alphabet symbols")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("Llama 4 tokenizer.json merges must be a list")
    seen_merges: set[tuple[str, str]] = set()
    for rule in merges:
        if (
            not isinstance(rule, list)
            or len(rule) != 2
            or not all(isinstance(x, str) for x in rule)
        ):
            raise ValueError("Llama 4 tokenizer.json merges must be string pairs")
        pair = (rule[0], rule[1])
        if (
            pair[0] not in base_vocab
            or pair[1] not in base_vocab
            or (pair[0] + pair[1]) not in base_vocab
            or pair in seen_merges
        ):
            raise ValueError("Llama 4 tokenizer.json contains an invalid or duplicate BPE merge")
        seen_merges.add(pair)

    added = raw.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("Llama 4 tokenizer.json added_tokens must be a list")
    seen_added: set[str] = set()
    added_specials: dict[str, int] = {}
    next_id = len(base_vocab)
    for item in added:
        if not isinstance(item, dict):
            raise ValueError("Llama 4 tokenizer.json added_tokens entry must be an object")
        content = item.get("content")
        tok_id = item.get("id")
        if (
            not isinstance(content, str)
            or not content
            or content in seen_added
            or type(tok_id) is not int
            or tok_id != vocab.get(content)
            or any(
                item.get(flag) is not False
                for flag in ("lstrip", "rstrip", "single_word", "normalized")
            )
            or type(item.get("special")) is not bool
        ):
            raise ValueError("Llama 4 tokenizer.json contains an unsupported added token")
        if content not in base_vocab:
            if tok_id != next_id:
                raise ValueError("Llama 4 tokenizer.json added token IDs must be contiguous")
            next_id += 1
        seen_added.add(content)
        if item["special"]:
            added_specials[content] = tok_id

    required_specials = (
        "<|begin_of_text|>",
        "<|header_start|>",
        "<|header_end|>",
        "<|eot|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|image|>",
        "<|patch|>",
        "<|tile_x_separator|>",
        "<|tile_y_separator|>",
    )
    special_ids: dict[str, int] = {}
    for tok in required_specials:
        if tok not in added_specials:
            raise ValueError(f"Llama 4 tokenizer.json missing added special token {tok!r}")
        special_ids[tok] = added_specials[tok]
    if special_ids["<|begin_of_text|>"] != cfg.text.bos_token_id:
        raise ValueError("<|begin_of_text|> ID disagrees with text_config.bos_token_id")
    if special_ids["<|image_start|>"] != cfg.boi_token_index:
        raise ValueError("<|image_start|> ID disagrees with boi_token_index")
    if special_ids["<|image_end|>"] != cfg.eoi_token_index:
        raise ValueError("<|image_end|> ID disagrees with eoi_token_index")
    if special_ids["<|patch|>"] != cfg.image_token_index:
        raise ValueError("<|patch|> ID disagrees with image_token_index")

    generation = read_checkpoint_json(root, "generation_config.json", required=True)
    assert generation is not None
    if "bos_token_id" in generation:
        if (
            type(generation["bos_token_id"]) is not int
            or generation["bos_token_id"] != cfg.text.bos_token_id
        ):
            raise ValueError("generation_config.json bos_token_id disagrees with config.json")
    for key in (
        "forced_bos_token_id",
        "forced_eos_token_id",
        "min_new_tokens",
        "penalty_alpha",
        "watermarking_config",
        "max_time",
    ):
        if generation.get(key) is not None:
            raise ValueError(f"Llama 4 does not support generation_config.json {key}")
    for key in (
        "suppress_tokens",
        "begin_suppress_tokens",
        "bad_words_ids",
        "stop_strings",
        "exponential_decay_length_penalty",
    ):
        val = generation.get(key)
        if val is not None and (not isinstance(val, list) or len(val) != 0):
            raise ValueError(f"Llama 4 does not support generation_config.json {key}")
    seq_bias = generation.get("sequence_bias")
    if seq_bias is not None and (not isinstance(seq_bias, dict) or len(seq_bias) != 0):
        raise ValueError("Llama 4 does not support generation_config.json sequence_bias")
    if "renormalize_logits" in generation:
        rn = generation["renormalize_logits"]
        if rn is not None and rn is not False:
            raise ValueError("Llama 4 does not support renormalize_logits=true")
    for key, default_int in (
        ("no_repeat_ngram_size", 0),
        ("encoder_no_repeat_ngram_size", 0),
        ("min_length", 0),
        ("num_beams", 1),
        ("num_beam_groups", 1),
        ("num_return_sequences", 1),
    ):
        if key in generation:
            v = generation[key]
            if v is not None and (type(v) is not int or v != default_int):
                raise ValueError(
                    f"Llama 4 does not support non-default generation_config.json {key}"
                )
    for key, default_flt in (
        ("repetition_penalty", 1.0),
        ("diversity_penalty", 0.0),
    ):
        if key in generation:
            v = generation[key]
            if v is not None and (type(v) not in (int, float) or float(v) != default_flt):
                raise ValueError(
                    f"Llama 4 does not support non-default generation_config.json {key}"
                )
    raw_eos = generation.get("eos_token_id", list(cfg.text.eos_token_ids))
    eos_list = raw_eos if isinstance(raw_eos, list) else [raw_eos]
    if (
        not eos_list
        or any(type(v) is not int or not 0 <= v < next_id for v in eos_list)
        or len(set(eos_list)) != len(eos_list)
    ):
        raise ValueError("Llama 4 generation_config.json eos_token_id values are invalid")
    return source, special_ids, next_id, eos_list


def _validate_processor(root: Path, cfg: Llama4Config) -> PreprocessorConfig:
    proc = read_checkpoint_json(root, "processor_config.json", required=False)
    if proc is not None:
        if "patch_size" in proc:
            ps = proc["patch_size"]
            if type(ps) is not int or ps != cfg.vision.patch_size:
                raise ValueError("processor_config.json patch_size must be an int matching vision")
        if "pixel_shuffle_ratio" in proc:
            psr = proc["pixel_shuffle_ratio"]
            if (
                type(psr) not in (int, float)
                or abs(float(psr) - cfg.vision.pixel_shuffle_ratio) > 1e-6
            ):
                raise ValueError(
                    "processor_config.json pixel_shuffle_ratio disagrees with vision_config"
                )
        if proc.get("image_token", "<|image|>") != "<|image|>":
            raise ValueError("processor_config.json image_token must be '<|image|>'")
    pre = read_checkpoint_json(root, "preprocessor_config.json", required=True)
    assert pre is not None
    return PreprocessorConfig.from_dict(pre, cfg.vision.image_size)


def _checkpoint_notices(root: Path) -> dict[str, bytes]:
    max_notice_bytes = 4 << 20
    license_bytes = read_checkpoint_bytes(
        root, "LICENSE", max_bytes=max_notice_bytes, required=False
    )
    if license_bytes is None or not license_bytes.strip():
        raise ValueError("Llama 4 checkpoint must include a non-empty LICENSE file")
    notices: dict[str, bytes] = {
        "checkpoint-LICENSE.txt": license_bytes,
        "family-NOTICE.txt": Path(__file__).with_name("NOTICE").read_bytes(),
    }
    for filename, section in (
        ("NOTICE", "checkpoint-NOTICE.txt"),
        ("USE_POLICY.md", "checkpoint-USE_POLICY.md"),
    ):
        content = read_checkpoint_bytes(root, filename, max_bytes=max_notice_bytes, required=False)
        if content is not None and content.strip():
            notices[section] = content
    return notices


def _build_plan(
    writer: BundleWriter,
    section_name: str,
    weights: CheckpointWeights,
    define: Callable[[Graph], None],
    configure: Callable | None,
    verbose: bool,
    timing_cache_bytes: bytes | None = None,
) -> bytes:
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    timing_cache = options.create_timing_cache(timing_cache_bytes or b"")
    options.set_timing_cache(timing_cache, ignore_mismatch=False)
    graph = Graph(network, weights)
    define(graph)
    if configure is not None:
        configure(builder, options)
    if network.num_inputs == 0 or network.num_outputs == 0:
        raise RuntimeError(f"Llama 4 {section_name} network has empty I/O bindings")
    t0 = time.monotonic()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build Llama 4 {section_name}")
    plan_bytes = memoryview(plan)
    if len(plan_bytes) == 0:
        raise RuntimeError(f"TensorRT returned empty plan for Llama 4 {section_name}")
    logging.getLogger(__name__).info(
        "Built %s in %.1fs (%.2f GiB)",
        section_name,
        time.monotonic() - t0,
        len(plan_bytes) / float(1 << 30),
    )
    writer.add_bytes(section_name, plan_bytes)
    updated_cache = bytes(timing_cache.serialize())
    del plan, graph, timing_cache, options, network, builder
    gc.collect()
    return updated_cache


def _write_embeddings(writer: BundleWriter, weights: CheckpointWeights) -> None:
    embed = weights("language_model.model.embed_tokens.weight")
    with writer.open_section("embeddings.bf16") as out:
        out.write(memoryview(np.ascontiguousarray(embed).view("<u2")))
    del embed
    gc.collect()


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Serialize the Llama 4 vision engine, staged decoder engines, and runtime assets."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("llama4 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("llama4 does not support max_prefill_tokens")
    if (
        request.task != "images_text_to_text"
        or request.backend != "trt"
        or request.precision != "bf16"
        or request.quantization not in (None, "none")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.image_width is not None
        or request.image_height is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "Llama 4 requires single-GPU unquantized BF16 images_text_to_text on TensorRT"
        )

    root = Path(request.model_dir)
    cfg_raw = read_checkpoint_json(root, "config.json", required=True)
    assert cfg_raw is not None
    cfg = Llama4Config.from_dict(cfg_raw)
    capacity = cfg.capacity(request.max_sequence_length)
    preprocessor = _validate_processor(root, cfg)
    tokenizer_bytes, special_ids, tokenizer_vocab_size, eos_ids = _validate_tokenizer(root, cfg)
    notices = _checkpoint_notices(root)
    from .decoder import add_stage_profiles, define_stage
    from .vision import define_vision

    stage_ranges = cfg.stage_ranges(DEFAULT_STAGE_LAYERS)
    if len(stage_ranges) > 64:
        raise ValueError("Llama 4 decoder exceeds maximum 64 stages")
    chunk_size = min(32, capacity)
    stages_meta = [
        {"plan": f"decoder_{stage_idx}.plan", "start_layer": start, "end_layer": end}
        for stage_idx, (start, end) in enumerate(stage_ranges)
    ]
    runtime_payload = {
        "schema_version": 1,
        "capacity": capacity,
        "chunk": chunk_size,
        "hidden_size": cfg.text.hidden_size,
        "vocab_size": cfg.text.vocab_size,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "num_layers": cfg.text.num_hidden_layers,
        "kv_heads": cfg.text.num_key_value_heads,
        "head_dim": cfg.text.head_dim,
        "tile_size": preprocessor.tile_size,
        "max_patches": preprocessor.max_patches,
        "resize_to_max_canvas": preprocessor.resize_to_max_canvas,
        "rescale_factor": preprocessor.rescale_factor,
        "image_mean": list(preprocessor.image_mean),
        "image_std": list(preprocessor.image_std),
        "tokens_per_tile": cfg.vision.output_tokens_per_tile,
        "bos_token_id": special_ids["<|begin_of_text|>"],
        "header_start_id": special_ids["<|header_start|>"],
        "header_end_id": special_ids["<|header_end|>"],
        "eot_token_id": special_ids["<|eot|>"],
        "boi_token_id": special_ids["<|image_start|>"],
        "eoi_token_id": special_ids["<|image_end|>"],
        "image_placeholder_id": special_ids["<|image|>"],
        "patch_token_id": special_ids["<|patch|>"],
        "tile_x_separator_id": special_ids["<|tile_x_separator|>"],
        "tile_y_separator_id": special_ids["<|tile_y_separator|>"],
        "eos_token_ids": eos_ids,
        "stages": stages_meta,
    }
    import json as _json

    if len(_json.dumps(runtime_payload).encode("utf-8")) > 65536:
        raise ValueError("Llama 4 runtime.json exceeds supported 65,536-byte limit")

    weights = CheckpointWeights(root, cfg)

    writer.set_header(family="llama4", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    for section, payload in notices.items():
        writer.add_bytes(section, payload)
    _write_embeddings(writer, weights)

    _build_plan(
        writer,
        "vision.plan",
        weights,
        lambda g: define_vision(g, cfg),
        None,
        request.verbose,
    )

    decoder_timing_cache: bytes | None = None
    for stage_idx, (start, end) in enumerate(stage_ranges):
        plan_name = f"decoder_{stage_idx}.plan"
        chunk_holder: list[int] = []

        def _configure(builder, options, holder=chunk_holder):
            holder.append(add_stage_profiles(builder, options, cfg.text, capacity))

        decoder_timing_cache = _build_plan(
            writer,
            plan_name,
            weights,
            lambda g, s=start, e=end: define_stage(g, cfg.text, s, e, capacity),
            _configure,
            request.verbose,
            timing_cache_bytes=decoder_timing_cache,
        )
        chunk_size = chunk_holder[0]

    runtime_payload["chunk"] = chunk_size
    writer.add_json("runtime.json", runtime_payload)
