# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-card, two-engine DeepSeek-VL Hybrid bundle."""

from pathlib import Path

from .checkpoint import (
    ALIGNER,
    EARLY_NECK,
    EMBEDDING,
    IMAGE_TOKENS,
    LANGUAGE,
    LOGITS,
    SAM,
    SAM_ALPHA,
    SAM_PROJECTION,
    SIGLIP,
    load_weights,
    read_json,
    validate_checkpoint,
)
from .config import (
    BOS,
    DEFAULT_CAPACITY,
    EOS,
    IMAGE_PLACEHOLDER,
    IMAGE_TOKEN_ID,
    PROMPT_PREFIX,
    PROMPT_SUFFIX,
    max_sequence_length,
    validate_model,
    validate_processor,
)


def _validate_tokenizer(directory):
    from tokenizers import Tokenizer

    path = directory / "tokenizer.json"
    document = read_json(path)
    patterns = [
        "[\r\n]",
        "\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
        "\\s?[!-/:-~！-／：-～‘-‟\u3000-。]+",
        "\\s+$",
        "[一-龥ࠀ-一가-\ud7ff]+",
    ]
    steps = [
        {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}
        for pattern in patterns
    ] + [
        {"type": "Digits", "individual_digits": True},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ]
    model = document["model"]
    if (
        document["version"] != "1.0"
        or document["normalizer"] != {"type": "Sequence", "normalizers": []}
        or document["pre_tokenizer"] != {"type": "Sequence", "pretokenizers": steps}
        or document["decoder"]["type"] != "ByteLevel"
        or model["type"] != "BPE"
        or model["dropout"] is not None
        or model["unk_token"] is not None
        or model["byte_fallback"] is not False
        or model["continuing_subword_prefix"] is not None
        or model["end_of_word_suffix"] is not None
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("DeepSeek-VL Hybrid tokenizer has incompatible BPE or ByteLevel settings")
    vocab = model["vocab"]
    ids = list(vocab.values())
    if (
        len(ids) != BOS
        or any(type(token_id) is not int for token_id in ids)
        or set(ids) != set(range(BOS))
    ):
        raise ValueError("DeepSeek-VL Hybrid requires a contiguous base vocabulary")
    merges = model["merges"]
    if not isinstance(merges, list) or len(merges) > len(vocab):
        raise ValueError("DeepSeek-VL Hybrid tokenizer has an incompatible merge table")
    forms = {type(merge) for merge in merges}
    if forms not in (set(), {str}, {list}):
        raise ValueError("DeepSeek-VL Hybrid tokenizer requires one merge representation")
    seen = set()
    for merge in merges:
        pair = tuple(merge.split(" ") if isinstance(merge, str) else merge)
        if (
            len(pair) != 2
            or any(part not in vocab for part in pair)
            or pair[0] + pair[1] not in vocab
            or pair in seen
        ):
            raise ValueError("DeepSeek-VL Hybrid tokenizer contains an invalid merge")
        seen.add(pair)
    added = document["added_tokens"]
    if len(added) != IMAGE_TOKEN_ID - BOS + 1:
        raise ValueError("DeepSeek-VL Hybrid requires a complete added vocabulary")
    for index, item in enumerate(added, BOS):
        special = index in (BOS, EOS, IMAGE_TOKEN_ID)
        if (
            type(item["id"]) is not int
            or item["id"] != index
            or item["special"] is not special
            or item["single_word"] is not False
            or item["lstrip"] is not False
            or item["rstrip"] is not False
            or item["normalized"] is not (index != IMAGE_TOKEN_ID)
        ):
            raise ValueError("DeepSeek-VL Hybrid tokenizer has incompatible added-token settings")
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.encode("", add_special_tokens=True).ids != [BOS]:
        raise ValueError("DeepSeek-VL Hybrid requires one BOS token at the start of each prompt")
    if tokenizer.encode(IMAGE_PLACEHOLDER * IMAGE_TOKENS, add_special_tokens=False).ids != (
        [IMAGE_TOKEN_ID] * IMAGE_TOKENS
    ):
        raise ValueError("DeepSeek-VL Hybrid requires one image placeholder per patch")
    if tokenizer.token_to_id("<｜end▁of▁sentence｜>") != EOS:
        raise ValueError("DeepSeek-VL Hybrid requires its chat end token")


def build(request, writer):
    if (request.family, request.task, request.backend, request.precision) != (
        "deepseek_vl_hybrid",
        "images_text_to_text",
        "trt",
        "fp16",
    ):
        raise ValueError(
            "DeepSeek-VL Hybrid builds images_text_to_text with FP16 weights on TensorRT"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("DeepSeek-VL Hybrid requires batch 1, TP1 and CP1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("deepseek_vl_hybrid does not support dynamic_kv_cache")
    if request.fp32_layers:
        raise ValueError("DeepSeek-VL Hybrid uses a fixed precision and a request-owned K/V cache")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(
            f"DeepSeek-VL Hybrid quantization must be none or fp8, not {quantization!r}"
        )
    if any(
        value is not None
        for value in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
            request.graph_transform,
        )
    ):
        raise ValueError("DeepSeek-VL Hybrid uses a fixed two-resolution image profile")
    directory = Path(request.model_dir)
    capacity = max_sequence_length(
        DEFAULT_CAPACITY if request.max_sequence_length is None else request.max_sequence_length
    )
    validate_model(read_json(directory / "config.json"))
    validate_processor(read_json(directory / "preprocessor_config.json"))
    _validate_tokenizer(directory)
    files = validate_checkpoint(directory)

    from .graph import build_decoder_engine
    from .vision import build_vision_engine

    writer.set_header(family="deepseek_vl_hybrid", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "format_version": 1,
            "max_sequence_length": capacity,
            "prompt_prefix": PROMPT_PREFIX,
            "prompt_suffix": PROMPT_SUFFIX,
        },
    )
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    vision = load_weights(files, (ALIGNER, EARLY_NECK, SAM, SAM_ALPHA, SAM_PROJECTION, SIGLIP))
    writer.add_bytes("vision.plan", build_vision_engine(vision, verbose=request.verbose))
    del vision
    decoder = load_weights(files, (LANGUAGE, LOGITS))
    writer.add_bytes("embedding.bin", decoder.pop(EMBEDDING).astype("float32").tobytes())
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import decoder_quantization

        quant_ctx = decoder_quantization(decoder[LANGUAGE + "norm.weight"], quantization)
    writer.add_bytes(
        "decoder.plan",
        build_decoder_engine(
            decoder, capacity, capacity - 1, verbose=request.verbose, quant_ctx=quant_ctx
        ),
    )
