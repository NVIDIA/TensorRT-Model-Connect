# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build EXAONE's single-device native BF16 image-to-text pipeline."""

from pathlib import Path

from tokenizers import Tokenizer

from .checkpoint import TEXT, Checkpoint, read_json
from .config import ModelConfig
from .quantization import Fp8Context, quantization_mode

_MAX_CONTEXT = 8192
_MAX_VISION_PATCHES = 4096
_FRAME_TOKENS = {
    "<|system|>": 50,
    "<|user|>": 51,
    "<|assistant|>": 52,
    "<|endofturn|>": 53,
    "<think>": 54,
    "</think>": 55,
    "<|image_pad|>": 67,
    "<|video_pad|>": 68,
    "<vision>": 73,
    "</vision>": 74,
}
_IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
_IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def _validate_preprocessor(directory, config):
    image = read_json(directory / "processor_config.json").get("image_processor")
    expected = {
        "image_processor_type": "Qwen2VLImageProcessor",
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "patch_size": config.patch_size,
        "merge_size": config.merge_size,
        "temporal_patch_size": config.temporal_patch_size,
        "image_mean": _IMAGE_MEAN,
        "image_std": _IMAGE_STD,
    }
    if not isinstance(image, dict) or any(image.get(key) != val for key, val in expected.items()):
        raise ValueError("unsupported EXAONE image processor settings")
    unit = config.merge_size * config.patch_size
    size = image.get("size")
    if not isinstance(size, dict):
        raise ValueError("EXAONE image processor size must be an object")
    minimum, maximum = size.get("shortest_edge"), size.get("longest_edge")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or minimum < unit**2
        or maximum < minimum
    ):
        raise ValueError("invalid EXAONE image processor pixel budget")
    maximum = min(maximum, _MAX_VISION_PATCHES * config.patch_size**2)
    maximum -= maximum % unit**2
    if maximum < minimum:
        raise ValueError("EXAONE minimum image size exceeds the native patch budget")
    return minimum, maximum


def _validate_tokenizer_encoding(data):
    if data.get("normalizer") != {"type": "NFC"}:
        raise ValueError("EXAONE tokenizer requires NFC normalization")
    for key in ("truncation", "padding"):
        if data.get(key) is not None:
            raise ValueError(f"unsupported EXAONE tokenizer {key}")
    post = data.get("post_processor")
    if post is not None and (not isinstance(post, dict) or post.get("type") != "ByteLevel"):
        raise ValueError("unsupported EXAONE tokenizer post_processor")
    model = data["model"]
    if (
        model["type"] != "BPE"
        or model.get("byte_fallback", False)
        or any(
            model.get(key) is not None
            for key in ("unk_token", "dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("unsupported EXAONE tokenizer model")
    pre = data["pre_tokenizer"]
    parts = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(parts) < 2:
        raise ValueError("unsupported EXAONE tokenizer pre_tokenizer")
    if any(
        part.get("type") != "Split"
        or part.get("behavior") != "Isolated"
        or part.get("invert", False)
        or "Regex" not in part.get("pattern", {})
        for part in parts[:-1]
    ):
        raise ValueError("unsupported EXAONE tokenizer split stage")
    byte = parts[-1]
    if (
        byte.get("type") != "ByteLevel"
        or byte.get("add_prefix_space", False)
        or byte.get("use_regex", True)
        or data["decoder"].get("type") != "ByteLevel"
    ):
        raise ValueError("unsupported EXAONE tokenizer byte decoding")
    if any(
        item.get(flag, False)
        for item in data["added_tokens"]
        for flag in ("single_word", "lstrip", "rstrip", "normalized")
    ):
        raise ValueError("unsupported EXAONE tokenizer added-token matching flags")


def _validate_tokenizer(directory, config):
    path = directory / "tokenizer.json"
    data = read_json(path)
    _validate_tokenizer_encoding(data)
    tokenizer = Tokenizer.from_file(str(path))
    if sorted(tokenizer.get_vocab().values()) != list(range(config.vocab_size)):
        raise ValueError("EXAONE tokenizer vocabulary IDs must be contiguous and match the model")
    for marker, token in _FRAME_TOKENS.items():
        if tokenizer.encode(marker, add_special_tokens=False).ids != [token]:
            raise ValueError(f"EXAONE tokenizer cannot encode required marker {marker!r}")
    for marker, token in (
        ("<|image_pad|>", config.image_token_id),
        ("<|video_pad|>", config.video_token_id),
        ("<vision>", config.vision_start_token_id),
        ("</vision>", config.vision_end_token_id),
        ("<|endofturn|>", config.eos_token_id),
    ):
        if _FRAME_TOKENS[marker] != token:
            raise ValueError(f"EXAONE tokenizer and configuration disagree for {marker!r}")
    return path.read_bytes()


def build(request, writer):
    """Write the family-owned engines and their runtime contract."""
    if (
        request.task != "images_text_to_text"
        or request.backend != "trt"
        or request.precision != "bf16"
    ):
        raise ValueError("EXAONE 4.5 requires images_text_to_text, TensorRT and BF16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("EXAONE 4.5 supports batch 1 on one GPU")
    quantization = quantization_mode(request.quantization)
    if request.fp32_layers:
        raise ValueError("EXAONE 4.5 does not accept fp32_layers")
    if request.dynamic_kv_cache:
        raise NotImplementedError("exaone4_5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("exaone4_5 does not support max_prefill_tokens")
    for name, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
        ("graph_transform", request.graph_transform),
    ):
        if value is not None:
            raise ValueError(f"EXAONE 4.5 does not accept {name}")

    directory = Path(request.model_dir)
    config = ModelConfig.from_dict(read_json(directory / "config.json"))
    text, vision = config.text, config.vision
    context_limit = min(_MAX_CONTEXT, text.max_context)
    capacity = context_limit if request.max_sequence_length is None else request.max_sequence_length
    if type(capacity) is not int or not 32 <= capacity <= context_limit:
        raise ValueError(f"EXAONE max_sequence_length must be an integer in [32, {context_limit}]")
    minimum_pixels, maximum_pixels = _validate_preprocessor(directory, vision)
    tokenizer = _validate_tokenizer(directory, config)
    ck = Checkpoint(directory, config)

    from .decoder import PREFILL_CHUNK, build_decoder
    from .vision import build_vision

    writer.set_header(family="exaone4_5", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "version": 1,
            "capacity": capacity,
            "chunk": min(PREFILL_CHUNK, capacity),
            "hidden_size": text.hidden_size,
            "layers": len(text.local_attention),
            "kv_heads": text.kv_heads,
            "head_dim": text.head_dim,
            "vocab_size": config.vocab_size,
            "eos_token_id": config.eos_token_id,
            "image_token_id": config.image_token_id,
            "vision_head_dim": vision.head_dim,
            "patch": vision.patch_size,
            "temporal": vision.temporal_patch_size,
            "merge": vision.merge_size,
            "window": vision.window_merge_cells,
            "min_pixels": minimum_pixels,
            "max_pixels": maximum_pixels,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer)
    embedding = ck.get(f"{TEXT}.embed_tokens.weight")
    with writer.open_section("embedding.bf16") as section:
        section.write(memoryview(embedding.view("uint8")))
    del embedding
    min_patches = vision.merge_size**2
    max_patches = maximum_pixels // vision.patch_size**2
    vision_plan = build_vision(ck, vision, min_patches, max_patches, request.verbose)
    writer.add_bytes("vision.plan", memoryview(vision_plan))
    del vision_plan
    fp8 = None
    if quantization == "fp8":
        from .calibration import calibrate

        fp8 = Fp8Context(
            calibrate(ck, config, Tokenizer.from_file(str(directory / "tokenizer.json")))
        )
    decoder_plan = build_decoder(ck, config, capacity, request.verbose, fp8)
    writer.add_bytes("decoder.plan", memoryview(decoder_plan))
