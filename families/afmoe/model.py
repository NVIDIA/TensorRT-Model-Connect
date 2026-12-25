# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU BF16 AFMoE text-continuation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import load_weights
from .config import load_config, read_json

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

DEFAULT_MAX_SEQUENCE_LENGTH = 4096


# Split patterns from the public Trinity-Mini tokenizer.json.
_TOKENIZER_PATTERNS = (
    "\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}",
    "\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)",
    "\\A\\p{Nd}{3}|\\G\\p{Nd}{3}",
    "(?:[\\u4E00-\\u9FFF\\u3040-\\u309F\\u30A0-\\u30FF\\u3400-\\u4DBF\\uf900-\\uFAFF\\uFF65-\\uFF9F\\u2F00-\\u2FDF]+|[\\u0E00-\\u0E7F]+|[\\u0E80-\\u0EFF]+|[\\u1780-\\u17FF]+|[\\u1000-\\u109F\\uAA60-\\uAA7F\\uA9E0-\\uA9FF]+|[\\uAC00-\\uD7AF\\u1100-\\u11FF]+)",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
)


def _validate_tokenizer_layout(raw: dict, vocab: dict[str, int], alphabet: list[str]) -> None:
    for name in ("truncation", "padding"):
        if raw.get(name) is not None:
            raise ValueError(f"AFMoE tokenizer.json does not support serialized {name}")
    steps = [
        {"type": "Digits", "individual_digits": False},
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
        raise ValueError("AFMoE tokenizer.json has an unsupported pre-tokenizer layout")
    if raw.get("version") != "1.0" or raw.get("normalizer") != {
        "type": "Sequence",
        "normalizers": [],
    }:
        raise ValueError("AFMoE tokenizer.json has an unsupported version or normalizer")
    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("AFMoE tokenizer.json needs the ByteLevel decoder")

    model = raw["model"]
    for option, expected in (
        ("type", "BPE"),
        ("continuing_subword_prefix", None),
        ("end_of_word_suffix", None),
        ("dropout", None),
        ("unk_token", None),
        ("fuse_unk", False),
        ("byte_fallback", False),
        ("ignore_merges", False),
    ):
        if option not in model or model[option] != expected:
            raise ValueError(f"AFMoE tokenizer.json has an unsupported BPE {option}")
    base = model["vocab"]
    if set(base.values()) != set(range(len(base))) or any(
        symbol not in base for symbol in alphabet
    ):
        raise ValueError("AFMoE tokenizer.json needs contiguous base IDs and all ByteLevel symbols")
    merges = model["merges"]
    if any(not isinstance(rule, list) or len(rule) != 2 for rule in merges):
        raise ValueError("AFMoE tokenizer.json needs pair-form BPE merges")
    if len(set(map(tuple, merges))) != len(merges):
        raise ValueError("AFMoE tokenizer.json repeats a BPE merge")

    special: dict[str, int] = {}
    seen: set[str] = set()
    for added in raw["added_tokens"]:
        content = added["content"]
        if (
            not content
            or content in seen
            or added["id"] != vocab.get(content)
            or any(
                added.get(flag) is not False
                for flag in ("lstrip", "rstrip", "single_word", "normalized")
            )
        ):
            raise ValueError("AFMoE tokenizer.json has an unsupported added token")
        seen.add(content)
        if added["special"]:
            special[content] = added["id"]
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("AFMoE tokenizer.json IDs must be contiguous")

    post = raw.get("post_processor") or {}
    processors = post.get("processors", [])
    if (
        post.get("type") != "Sequence"
        or len(processors) != 2
        or processors[0].get("type") != "ByteLevel"
        or processors[1].get("type") != "TemplateProcessing"
    ):
        raise ValueError("AFMoE tokenizer.json needs the ByteLevel and template post-processors")
    template = processors[1]
    sequences = 0
    for operation in template["single"]:
        if len(operation) != 1:
            raise ValueError("AFMoE tokenizer template must use a single operation per item")
        if "Sequence" in operation:
            sequences += 1
            if operation["Sequence"]["id"] != "A":
                raise ValueError("AFMoE tokenizer template requires Sequence A")
            continue
        name = operation["SpecialToken"]["id"]
        entry = template["special_tokens"].get(name, {})
        if name not in special or entry.get("ids") != [special[name]]:
            raise ValueError("AFMoE tokenizer template has an invalid special token")
    if sequences != 1:
        raise ValueError("AFMoE tokenizer template requires exactly one Sequence A")


def _tokenizer_assets(model_dir: Path, vocab_size: int) -> tuple[bytes, list[int]]:
    from tokenizers import Tokenizer, pre_tokenizers

    tokenizer_path = model_dir / "tokenizer.json"
    raw = read_json(tokenizer_path)
    source = tokenizer_path.read_bytes()
    tokenizer = Tokenizer.from_str(source.decode("utf-8"))
    vocab = tokenizer.get_vocab()
    if not vocab or max(vocab.values()) >= vocab_size:
        raise ValueError("tokenizer.json contains a token ID outside the embedding table")
    _validate_tokenizer_layout(raw, vocab, pre_tokenizers.ByteLevel.alphabet())
    metadata = read_json(model_dir / "tokenizer_config.json")
    for kind in ("bos_token", "eos_token"):
        if not isinstance(metadata.get(kind), str) or metadata[kind] not in vocab:
            raise ValueError(f"tokenizer_config.json must identify a tokenizer {kind}")
    eos = vocab[metadata["eos_token"]]
    generation = read_json(model_dir / "generation_config.json")
    value = generation.get("eos_token_id", eos)
    stop_ids = value if isinstance(value, list) else [value]
    if (
        not stop_ids
        or any(type(item) is not int or not 0 <= item < len(vocab) for item in stop_ids)
        or len(set(stop_ids)) != len(stop_ids)
    ):
        raise ValueError("generation_config.json must contain valid distinct eos_token_id values")
    return source, stop_ids


def _checkpoint_notices(model_dir: Path) -> dict[str, bytes]:
    license_path = model_dir / "LICENSE"
    license_text = license_path.read_bytes()
    if not license_text.strip():
        raise ValueError("AFMoE checkpoint LICENSE must not be empty")
    notices = {"checkpoint-LICENSE.txt": license_text}
    for name in ("NOTICE", "NOTICE.txt"):
        path = model_dir / name
        if path.is_file():
            notices[f"checkpoint-{name}"] = path.read_bytes()
    return notices


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Serialize the AFMoE engine and its runtime-owned assets."""
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("AFMoE requires task=text_continuation and backend=trt")
    quantization = request.quantization or "none"
    if request.precision != "bf16" or quantization not in ("none", "fp8"):
        raise ValueError("AFMoE requires bf16 precision and quantization none or fp8")
    if request.dynamic_kv_cache:
        raise NotImplementedError("afmoe does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("afmoe does not support max_prefill_tokens")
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
        raise ValueError("AFMoE supports one text request with a static cache on one GPU")

    root = Path(request.model_dir)
    if (root / "hf_quant_config.json").is_file() or "quantization_config" in read_json(
        root / "config.json"
    ):
        raise ValueError(
            "AFMoE checkpoint is already quantized; the builder needs the original BF16 "
            "checkpoint (FP8 quantizes it while the engine is built)"
        )
    model = load_config(root)
    context = request.max_sequence_length
    if context is None:
        context = min(model.max_position_embeddings, DEFAULT_MAX_SEQUENCE_LENGTH)
    if type(context) is not int or not 1 <= context <= min(
        model.max_position_embeddings, DEFAULT_MAX_SEQUENCE_LENGTH
    ):
        raise ValueError("max_sequence_length exceeds the AFMoE engine context limit")
    tokenizer, eos = _tokenizer_assets(root, model.vocab_size)
    notices = _checkpoint_notices(root)

    import tensorrt as trt

    from .graph import add_profiles, define_network

    weights = load_weights(root, model)
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(model, weights["model.norm.weight"], quantization)
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(config)
    graph = define_network(network, model, weights, context, quant)
    chunk = add_profiles(builder, config, context)
    plan = builder.build_serialized_network(network, config)
    del graph, network, weights, quant
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the AFMoE engine")
    writer.set_header(family="afmoe", task=request.task, backend=request.backend)
    with writer.open_section("engine.plan") as section:
        section.write(plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    for name, text in notices.items():
        writer.add_bytes(name, text)
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": model.vocab_size,
            "num_hidden_layers": model.num_hidden_layers,
            "num_key_value_heads": model.num_key_value_heads,
            "head_dim": model.head_dim,
            "eos_token_ids": eos,
            "max_cache_length": context,
            "prefill_chunk_rows": chunk,
        },
    )
