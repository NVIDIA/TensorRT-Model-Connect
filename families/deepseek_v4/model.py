# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU DeepSeek-V4 text-continuation bundle with native MXFP4/FP8 weights."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import DeepseekV4Checkpoint
from .config import (
    DEFAULT_LAYERS_PER_STAGE,
    DEFAULT_MAX_SEQUENCE_LENGTH,
    HASH_MOE,
    DeepseekV4Config,
    load_config,
    read_json,
)

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

# Split patterns from deepseek-ai/DeepSeek-V4-Flash-0731 tokenizer.json.
_TOKENIZER_PATTERNS = (
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)


def _extract_token_string(value) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _validate_tokenizer_layout(raw: dict, vocab: dict[str, int], alphabet: list[str]) -> None:
    for name in ("truncation", "padding"):
        if raw.get(name) is not None:
            raise ValueError(f"DeepSeek-V4 tokenizer.json does not support serialized {name}")
    steps = [
        *[
            {
                "type": "Split",
                "pattern": {"Regex": pattern},
                "behavior": "Isolated",
                "invert": False,
            }
            for pattern in _TOKENIZER_PATTERNS
        ],
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ]
    if raw.get("pre_tokenizer") != {"type": "Sequence", "pretokenizers": steps}:
        raise ValueError("DeepSeek-V4 tokenizer.json has an unsupported pre-tokenizer layout")
    if raw.get("version") != "1.0" or raw.get("normalizer") != {
        "type": "Sequence",
        "normalizers": [],
    }:
        raise ValueError("DeepSeek-V4 tokenizer.json has an unsupported version or normalizer")
    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("DeepSeek-V4 tokenizer.json needs the ByteLevel decoder")
    post = raw.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "ByteLevel":
        raise ValueError("DeepSeek-V4 tokenizer.json needs the ByteLevel post-processor")

    model = raw["model"]
    for option, expected in (
        ("type", "BPE"),
        ("continuing_subword_prefix", None),
        ("end_of_word_suffix", None),
        ("dropout", None),
        ("unk_token", None),
        ("fuse_unk", False),
        ("byte_fallback", False),
    ):
        if option not in model or model[option] != expected:
            raise ValueError(f"DeepSeek-V4 tokenizer.json has an unsupported BPE {option}")
    if model.get("ignore_merges", False) is not False:
        raise ValueError("DeepSeek-V4 tokenizer.json does not support ignore_merges=true")

    base = model["vocab"]
    if set(base.values()) != set(range(len(base))) or any(
        symbol not in base for symbol in alphabet
    ):
        raise ValueError("DeepSeek-V4 tokenizer.json needs contiguous base IDs and all ByteLevel symbols")
    merges = model["merges"]
    if not isinstance(merges, list):
        raise ValueError("DeepSeek-V4 tokenizer.json merges must be a list")
    seen_merges: set[tuple[str, str]] = set()
    for rule in merges:
        if isinstance(rule, str):
            parts = rule.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"DeepSeek-V4 tokenizer.json has malformed merge: {rule!r}")
            pair = (parts[0], parts[1])
        elif isinstance(rule, list) and len(rule) == 2 and all(isinstance(p, str) and p for p in rule):
            pair = (rule[0], rule[1])
        else:
            raise ValueError("DeepSeek-V4 tokenizer.json merges must be string or pair rules")
        if pair[0] not in base or pair[1] not in base or (pair[0] + pair[1]) not in base:
            raise ValueError(f"DeepSeek-V4 tokenizer.json merge {pair!r} not in base vocabulary")
        if pair in seen_merges:
            raise ValueError(f"DeepSeek-V4 tokenizer.json repeats merge {pair!r}")
        seen_merges.add(pair)

    seen_added: set[str] = set()
    for added in raw["added_tokens"]:
        content = added.get("content")
        if (
            not isinstance(content, str)
            or not content
            or content in seen_added
            or added.get("id") != vocab.get(content)
            or any(added.get(flag) is not False for flag in ("lstrip", "rstrip", "single_word"))
            or type(added.get("normalized")) is not bool
            or type(added.get("special")) is not bool
        ):
            raise ValueError("DeepSeek-V4 tokenizer.json has an unsupported added token")
        seen_added.add(content)
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("DeepSeek-V4 tokenizer.json IDs must be contiguous")


def _tokenizer_assets(model_dir: Path, vocab_size: int) -> tuple[bytes, list[int]]:
    import json

    from tokenizers import Tokenizer, pre_tokenizers

    tokenizer_path = model_dir / "tokenizer.json"
    source = tokenizer_path.read_bytes()
    text = source.decode("utf-8")

    def _no_dups(pairs):
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {tokenizer_path.name}")
            out[k] = v
        return out

    raw = json.loads(text, object_pairs_hook=_no_dups)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {tokenizer_path.name}")
    tokenizer = Tokenizer.from_str(text)
    vocab = tokenizer.get_vocab()
    if not vocab or max(vocab.values()) >= vocab_size:
        raise ValueError("tokenizer.json contains a token ID outside the embedding table")
    _validate_tokenizer_layout(raw, vocab, pre_tokenizers.ByteLevel.alphabet())
    metadata = read_json(model_dir / "tokenizer_config.json")
    for framing_flag in ("add_bos_token", "add_eos_token"):
        val = metadata.get(framing_flag, False)
        if type(val) is not bool or val:
            raise ValueError(f"DeepSeek-V4 does not support {framing_flag}={val!r} in tokenizer_config.json")
    eos_tok = _extract_token_string(metadata.get("eos_token"))
    if eos_tok is None or eos_tok not in vocab:
        raise ValueError("tokenizer_config.json must identify a valid eos_token")
    gen_path = model_dir / "generation_config.json"
    if not gen_path.is_file():
        raise ValueError("DeepSeek-V4 checkpoint requires generation_config.json with eos_token_id")
    generation = read_json(gen_path)
    if "eos_token_id" not in generation:
        raise ValueError("generation_config.json must explicitly define eos_token_id")
    value = generation["eos_token_id"]
    stop_ids = value if isinstance(value, list) else [value]
    if (
        not stop_ids
        or any(type(item) is not int or not 0 <= item < len(vocab) for item in stop_ids)
        or len(set(stop_ids)) != len(stop_ids)
    ):
        raise ValueError("generation_config.json must contain valid distinct eos_token_id values")
    return source, stop_ids


def _verify_stage_network_contract(
    network, cfg: DeepseekV4Config, start: int, end: int, max_seq_len: int
) -> None:
    """Validate stage I/O names, dtypes, and static shapes before serialization."""
    import tensorrt as trt

    from .config import COMPRESSED_SPARSE_ATTENTION, HASH_MOE, HEAVILY_COMPRESSED_ATTENTION

    max_csa = max(1, max_seq_len // cfg.csa_compress_rate)
    max_hca = max(1, max_seq_len // cfg.hca_compress_rate)
    has_csa = any(cfg.layer_types[i] == COMPRESSED_SPARSE_ATTENTION for i in range(start, end))
    has_hca = any(cfg.layer_types[i] == HEAVILY_COMPRESSED_ATTENTION for i in range(start, end))

    exp_in: dict[str, tuple[object, tuple[int, ...]]] = {
        "hidden": (trt.bfloat16, (1, cfg.hc_mult, cfg.hidden_size)),
        "position_id": (trt.int32, (1,)),
        "sliding_mask": (trt.float32, (1, cfg.sliding_window)),
    }
    if has_csa:
        exp_in["csa_mask"] = (trt.float32, (1, max_csa + 1))
        exp_in["csa_emit_pos"] = (trt.int32, (1,))
    if has_hca:
        exp_in["hca_mask"] = (trt.float32, (1, max_hca + 1))
        exp_in["hca_emit_pos"] = (trt.int32, (1,))
    exp_out: dict[str, tuple[object, tuple[int, ...]]] = (
        {"logits": (trt.float32, (1, cfg.vocab_size))}
        if end == cfg.num_hidden_layers
        else {"next_hidden": (trt.bfloat16, (1, cfg.hc_mult, cfg.hidden_size))}
    )
    for layer in range(start, end):
        exp_in[f"sliding_kv_{layer}"] = (trt.bfloat16, (cfg.sliding_window - 1, cfg.head_dim))
        exp_out[f"present_kv_{layer}"] = (trt.bfloat16, (1, cfg.head_dim))
        kind = cfg.layer_types[layer]
        if kind == COMPRESSED_SPARSE_ATTENTION:
            r, d, idim = cfg.csa_compress_rate, cfg.head_dim, cfg.index_head_dim
            exp_in[f"comp_cache_{layer}"] = (trt.bfloat16, (max_csa, d))
            exp_in[f"comp_buf_kv_{layer}"] = (trt.bfloat16, (r - 1, 2 * d))
            exp_in[f"comp_buf_gate_{layer}"] = (trt.bfloat16, (r - 1, 2 * d))
            exp_in[f"comp_prior_kv_{layer}"] = (trt.bfloat16, (r, d))
            exp_in[f"comp_prior_gate_{layer}"] = (trt.float32, (r, d))
            exp_in[f"idx_cache_{layer}"] = (trt.bfloat16, (max_csa, idim))
            exp_in[f"idx_buf_kv_{layer}"] = (trt.bfloat16, (r - 1, 2 * idim))
            exp_in[f"idx_buf_gate_{layer}"] = (trt.bfloat16, (r - 1, 2 * idim))
            exp_in[f"idx_prior_kv_{layer}"] = (trt.bfloat16, (r, idim))
            exp_in[f"idx_prior_gate_{layer}"] = (trt.float32, (r, idim))
            exp_out[f"comp_step_kv_{layer}"] = (trt.bfloat16, (1, 2 * d))
            exp_out[f"comp_step_gate_{layer}"] = (trt.bfloat16, (1, 2 * d))
            exp_out[f"comp_emitted_kv_{layer}"] = (trt.bfloat16, (1, d))
            exp_out[f"comp_emitted_ca_kv_{layer}"] = (trt.bfloat16, (r, d))
            exp_out[f"comp_emitted_ca_gate_{layer}"] = (trt.float32, (r, d))
            exp_out[f"idx_step_kv_{layer}"] = (trt.bfloat16, (1, 2 * idim))
            exp_out[f"idx_step_gate_{layer}"] = (trt.bfloat16, (1, 2 * idim))
            exp_out[f"idx_emitted_kv_{layer}"] = (trt.bfloat16, (1, idim))
            exp_out[f"idx_emitted_ca_kv_{layer}"] = (trt.bfloat16, (r, idim))
            exp_out[f"idx_emitted_ca_gate_{layer}"] = (trt.float32, (r, idim))
        elif kind == HEAVILY_COMPRESSED_ATTENTION:
            r, d = cfg.hca_compress_rate, cfg.head_dim
            exp_in[f"comp_cache_{layer}"] = (trt.bfloat16, (max_hca, d))
            exp_in[f"comp_buf_kv_{layer}"] = (trt.bfloat16, (r - 1, d))
            exp_in[f"comp_buf_gate_{layer}"] = (trt.bfloat16, (r - 1, d))
            exp_out[f"comp_step_kv_{layer}"] = (trt.bfloat16, (1, d))
            exp_out[f"comp_step_gate_{layer}"] = (trt.bfloat16, (1, d))
            exp_out[f"comp_emitted_kv_{layer}"] = (trt.bfloat16, (1, d))
        if cfg.mlp_layer_types[layer] == HASH_MOE:
            exp_in[f"hash_experts_{layer}"] = (trt.int32, (cfg.num_experts_per_tok,))

    got_in = {
        network.get_input(i).name: (network.get_input(i).dtype, tuple(network.get_input(i).shape))
        for i in range(network.num_inputs)
    }
    got_out = {
        network.get_output(i).name: (network.get_output(i).dtype, tuple(network.get_output(i).shape))
        for i in range(network.num_outputs)
    }
    if got_in != exp_in or got_out != exp_out:
        raise RuntimeError(
            f"DeepSeek-V4 stage [{start}, {end}) I/O contract mismatch before serialization"
        )


def _write_host_tables(
    writer: BundleWriter, ckpt: DeepseekV4Checkpoint, cfg: DeepseekV4Config
) -> list[int]:
    embed = ckpt.get_bf16("embed.weight", "model.embed_tokens.weight")
    with writer.open_section("embeddings.bf16") as section:
        section.write(memoryview(np.ascontiguousarray(embed).view("<u2")))
    del embed

    hash_layers = [i for i, kind in enumerate(cfg.mlp_layer_types) if kind == HASH_MOE]
    if hash_layers:
        with writer.open_section("tid2eid.i32") as section:
            for layer in hash_layers:
                table = ckpt.get_tid2eid(layer)
                section.write(memoryview(np.ascontiguousarray(table).view("<i4")))
    return hash_layers


def _build_stage_plan(
    writer: BundleWriter,
    section_name: str,
    cfg: DeepseekV4Config,
    ckpt: DeepseekV4Checkpoint,
    start: int,
    end: int,
    max_seq_len: int,
    verbose: bool,
    timing_cache_bytes: bytearray,
) -> None:
    import tensorrt as trt

    from .graph import define_stage

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    cache = config.create_timing_cache(bytes(timing_cache_bytes))
    config.set_timing_cache(cache, ignore_mismatch=False)

    graph = define_stage(network, cfg, ckpt, start, end, max_seq_len)
    _verify_stage_network_contract(network, cfg, start, end, max_seq_len)
    plan = builder.build_serialized_network(network, config)
    updated_cache = config.get_timing_cache()
    if updated_cache is not None:
        timing_cache_bytes[:] = bytes(updated_cache.serialize())
    del graph, network, config, builder
    ckpt.close()
    gc.collect()
    if plan is None:
        raise RuntimeError(f"TensorRT failed to serialize DeepSeek-V4 {section_name}")
    with writer.open_section(section_name) as section:
        section.write(memoryview(plan))
    del plan
    gc.collect()


def _bundled_notice_bytes() -> bytes:
    """Return the family's checked-in MIT third-party notice without reading external checkpoint symlinks."""
    notice_path = Path(__file__).parent / "NOTICE"
    if not notice_path.is_file():
        raise ValueError("Missing families/deepseek_v4/NOTICE")
    return notice_path.read_bytes()


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Serialize multi-stage DeepSeek-V4 engines and runtime-owned assets."""
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("DeepSeek-V4 requires task=text_continuation and backend=trt")
    if request.precision != "bf16" or request.quantization not in (None, "none"):
        raise ValueError(
            "DeepSeek-V4 requires precision=bf16 with native checkpoint packing (quantization=none)"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("deepseek_v4 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deepseek_v4 does not support max_prefill_tokens")
    if request.graph_transform is not None:
        raise ValueError("DeepSeek-V4 does not support custom graph_transform")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("DeepSeek-V4 supports single-GPU batch-1 text_continuation")

    root = Path(request.model_dir)
    cfg = load_config(root)
    max_seq = request.max_sequence_length
    if max_seq is None:
        max_seq = min(cfg.max_position_embeddings, DEFAULT_MAX_SEQUENCE_LENGTH)
    if type(max_seq) is not int or not 2 <= max_seq <= min(
        cfg.max_position_embeddings, DEFAULT_MAX_SEQUENCE_LENGTH
    ):
        raise ValueError("max_sequence_length is outside the DeepSeek-V4 bundle limit")

    tokenizer, eos = _tokenizer_assets(root, cfg.vocab_size)
    with DeepseekV4Checkpoint(root, cfg) as ckpt:
        writer.set_header(family="deepseek_v4", task=request.task, backend=request.backend)
        writer.add_bytes("tokenizer.json", tokenizer)
        writer.add_bytes("checkpoint-LICENSE.txt", _bundled_notice_bytes())

        hash_layers = _write_host_tables(writer, ckpt, cfg)
        stages_meta: list[dict] = []
        timing_cache_bytes = bytearray()
        for stage_idx, (start, end) in enumerate(cfg.stage_ranges(DEFAULT_LAYERS_PER_STAGE)):
            plan_name = f"stage_{stage_idx}.plan"
            _build_stage_plan(
                writer, plan_name, cfg, ckpt, start, end, max_seq, request.verbose, timing_cache_bytes
            )
            stages_meta.append({"plan": plan_name, "start_layer": start, "end_layer": end})

    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "head_dim": cfg.head_dim,
            "index_head_dim": cfg.index_head_dim,
            "hc_mult": cfg.hc_mult,
            "sliding_window": cfg.sliding_window,
            "csa_compress_rate": cfg.csa_compress_rate,
            "hca_compress_rate": cfg.hca_compress_rate,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "n_routed_experts": cfg.n_routed_experts,
            "max_sequence_length": max_seq,
            "eos_token_ids": eos,
            "layer_types": list(cfg.layer_types),
            "hash_layers": hash_layers,
            "stages": stages_meta,
        },
    )
