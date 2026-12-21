# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaVA-NeXT checkpoint mapping and bundle construction."""

from pathlib import Path

import numpy as np
from safetensors import safe_open

from .config import ModelConfig, _matches, check_preprocessor, check_processor, read_config


MAX_CONTEXT = 4096


class Checkpoint:
    def __init__(self, directory):
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            self.mapping = read_config(index)["weight_map"]
        else:
            name = "model.safetensors"
            with safe_open(directory / name, framework="numpy") as shard:
                self.mapping = dict.fromkeys(shard.keys(), name)
        if not isinstance(self.mapping, dict) or any(
            not isinstance(name, str)
            or name != Path(name).name
            or not name.endswith(".safetensors")
            for name in self.mapping.values()
        ):
            raise ValueError("LLaVA-NeXT checkpoint shard names must be local safetensors files")
        self.readers = {
            name: safe_open(directory / name, framework="numpy")
            for name in set(self.mapping.values())
        }
        self.weights = []

    def tensor(self, name, shape, *, keep=True):
        """Read one FP16 tensor; ``keep`` holds it until the plan is serialized."""
        if name not in self.mapping:
            raise ValueError(f"LLaVA-NeXT checkpoint is missing {name}")
        reader = self.readers[self.mapping[name]]
        data = reader.get_slice(name)
        if tuple(data.get_shape()) != shape or data.get_dtype() != "F16":
            raise ValueError(f"LLaVA-NeXT tensor {name} must be FP16 with shape {shape}")
        tensor = reader.get_tensor(name)
        if keep:
            self.weights.append(tensor)
        return tensor

    def quantized_names(self):
        """Tensor names that only a quantized checkpoint has."""
        suffixes = ("weight_scale", "input_scale", "weight_scale_2", "_amax")
        return sorted(name for name in self.mapping if name.endswith(suffixes))


def sequence_length(requested, config):
    limit = min(MAX_CONTEXT, config.max_position)
    length = limit if requested is None else requested
    if type(length) is not int or not config.maximum_image_tokens + 16 <= length <= limit:
        raise ValueError("LLaVA-NeXT context must fit the AnyRes grid and stay within 4096 tokens")
    return length


def _checked_piece_id(value, vocab_size):
    if type(value) is not int or not 0 <= value < vocab_size:
        raise ValueError("LLaVA-NeXT tokenizer has IDs outside the embedding table")
    return value


def _check_special_tokens(added, pieces, vocab_size):
    if not isinstance(added, list) or not 1 <= len(added) <= 32:
        raise ValueError("Invalid LLaVA-NeXT special-token table")
    special = set()
    for item in added:
        token, index = item["content"], _checked_piece_id(item["id"], vocab_size)
        if (
            not isinstance(token, str)
            or not token.startswith("<")
            or not token.endswith(">")
            or len(token.encode("utf-8")) > 256
            or item.get("special") is not True
            or any(
                item.get(flag) is not False
                for flag in ("normalized", "single_word", "lstrip", "rstrip")
            )
            or token in special
            or (token in pieces and pieces[token] != index)
            or (token not in pieces and index != len(pieces))
        ):
            raise ValueError("Unsupported LLaVA-NeXT added token")
        pieces[token] = index
        special.add(token)
    return special


def _check_merges(merges, pieces, special):
    if not isinstance(merges, list) or len(merges) > 65536:
        raise ValueError("Invalid LLaVA-NeXT merge table")
    seen = set()
    for rule in merges:
        if (
            not isinstance(rule, str)
            or rule.count(" ") != 1
            or rule.startswith(" ")
            or rule.endswith(" ")
        ):
            raise ValueError("LLaVA-NeXT merges must be uniform string pairs")
        a, b = rule.split(" ")
        if rule in seen or any(token not in pieces or token in special for token in (a, b, a + b)):
            raise ValueError("Invalid or duplicate LLaVA-NeXT BPE merge")
        seen.add(rule)


def _check_control_tokens(pieces, special, image_id, eos):
    for token, index in (("<s>", 1), ("</s>", eos), ("<image>", image_id)):
        if token not in special or pieces.get(token) != index:
            raise ValueError(f"LLaVA-NeXT tokenizer has an invalid control token for {token}")


def _check_padding(padding, pieces, special):
    if padding is None:
        return
    if (
        not isinstance(padding, dict)
        or padding.get("strategy") != "BatchLongest"
        or padding.get("direction") not in ("Left", "Right")
        or padding.get("pad_to_multiple_of") is not None
        or padding.get("pad_token") != "<pad>"
        or "<pad>" not in special
        or type(padding.get("pad_id")) is not int
        or padding["pad_id"] != pieces.get("<pad>")
        or type(padding.get("pad_type_id")) is not int
        or padding["pad_type_id"] != 0
    ):
        raise ValueError("Unsupported LLaVA-NeXT tokenizer padding")


def check_tokenizer(payload, vocab_size, image_id, eos):
    if payload.get("truncation") is not None:
        raise ValueError("LLaVA-NeXT tokenizer requires untruncated input")
    model = payload["model"]
    post = payload["post_processor"]
    normalizer = {
        "type": "Sequence",
        "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        ],
    }
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    bos_processor = [
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
    ]
    if (
        payload.get("version") != "1.0"
        or payload["pre_tokenizer"] is not None
        or not _matches(payload["normalizer"], normalizer)
        or not _matches(payload["decoder"], decoder)
        or model.get("type") != "BPE"
        or model.get("unk_token") != "<unk>"
        or model.get("byte_fallback") is not True
        or model.get("ignore_merges", False) is not False
        or any(
            model[key] is not None
            for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
        or post.get("type") != "TemplateProcessing"
        or not _matches(post.get("single"), bos_processor)
        or not _matches(post["special_tokens"]["<s>"]["ids"], [1])
    ):
        raise ValueError("Unsupported LLaVA-NeXT tokenizer configuration")
    base = model["vocab"]
    if not isinstance(base, dict) or not base or len(base) > vocab_size:
        raise ValueError("Invalid LLaVA-NeXT base vocabulary")
    ids = {_checked_piece_id(index, vocab_size) for index in base.values()}
    if ids != set(range(len(base))) or any(
        not 0 < len(token.encode("utf-8")) <= 256 for token in base
    ):
        raise ValueError("Malformed or duplicate LLaVA-NeXT base token")
    pieces = base.copy()
    special = _check_special_tokens(payload["added_tokens"], pieces, vocab_size)
    _check_control_tokens(pieces, special, image_id, eos)
    _check_padding(payload.get("padding"), pieces, special)
    _check_merges(model["merges"], pieces, special)
    if (
        pieces.get("<s>") != 1
        or "▁" not in base
        or "▁" in special
        or any(
            token not in base or token in special
            for token in (f"<0x{byte:02X}>" for byte in range(256))
        )
    ):
        raise ValueError("Incomplete LLaVA-NeXT tokenizer vocabulary")


def prompt_parts(directory):
    from transformers import AutoProcessor

    check_processor(read_config(directory / "processor_config.json"))
    processor = AutoProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    probe = "LLaVANextQuestionPlaceholder"
    rendered = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": probe}]}],
        add_generation_prompt=True,
        tokenize=False,
    )
    if rendered != f"[INST] <image>\n{probe} [/INST]":
        raise ValueError("Unsupported LLaVA-NeXT Mistral chat template")
    tokenizer = processor.tokenizer
    if tokenizer.encode("hello") != [
        tokenizer.bos_token_id,
        *tokenizer.encode("hello", add_special_tokens=False),
    ]:
        raise ValueError("LLaVA-NeXT requires a single leading BOS token")
    return (
        tokenizer.bos_token_id,
        tokenizer.convert_tokens_to_ids("<image>"),
        tokenizer.eos_token_id,
    )


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("llava_next does not support dynamic_kv_cache")
    if request.task != "images_text_to_text" or request.backend != "trt":
        raise ValueError("LLaVA-NeXT requires images_text_to_text with backend=trt")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"LLaVA-NeXT quantization must be none or fp8, not {quantization!r}")
    if request.precision != "fp16":
        raise ValueError("LLaVA-NeXT supports FP16 builds (with optional FP8 quantization)")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("LLaVA-NeXT requires one device and the checkpoint's AnyRes configuration")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("llava_next does not support max_prefill_tokens")

    directory = Path(request.model_dir)
    tokenizer = directory / "tokenizer.json"
    if not tokenizer.is_file():
        raise ValueError("LLaVA-NeXT requires tokenizer.json")
    config = ModelConfig.parse(read_config(directory / "config.json"))
    check_preprocessor(read_config(directory / "preprocessor_config.json"))
    length = sequence_length(request.max_sequence_length, config)
    check_tokenizer(read_config(tokenizer), config.vocab, config.image_id, config.eos)
    bos, image, eos = prompt_parts(directory)
    if bos != 1 or image != config.image_id or eos != config.eos:
        raise ValueError("LLaVA-NeXT tokenizer and checkpoint identifiers disagree")

    generation = read_config(directory / "generation_config.json")
    for name, expected in (("bos_token_id", bos), ("eos_token_id", eos)):
        if type(generation.get(name)) is not int or generation[name] != expected:
            raise ValueError(f"LLaVA-NeXT generation configuration disagrees on {name}")

    checkpoint = Checkpoint(directory)
    quant = None
    if quantization != "none":
        quantized = checkpoint.quantized_names()
        if quantized:
            raise ValueError(
                "LLaVA-NeXT checkpoint is already quantized; FP8 self-quantization "
                f"needs the original FP16 checkpoint (found {quantized[0]})"
            )
        from .quantization import decoder_quantization

        norm = checkpoint.tensor("language_model.model.norm.weight", (config.hidden,), keep=False)
        quant = decoder_quantization(config, norm, quantization)
    newline = checkpoint.tensor("image_newline", (config.hidden,)).astype("<f4")
    if not np.isfinite(newline).all():
        raise ValueError("LLaVA-NeXT image newline contains nonfinite values")

    from .decoder import build_decoder
    from .vision import build_vision

    writer.set_header(family="llava_next", task=request.task, backend=request.backend)
    writer.add_bytes("vision.plan", build_vision(checkpoint, config, request.verbose))
    checkpoint.weights.clear()
    writer.add_bytes(
        "decoder.plan", build_decoder(checkpoint, config, length, request.verbose, quant)
    )
    writer.add_bytes("image_newline.bin", newline.tobytes())
    writer.add_bytes("tokenizer.json", tokenizer.read_bytes())
    writer.add_json(
        "runtime.json",
        {
            "length": length,
            "hidden": config.hidden,
            "layers": config.layers,
            "kv_width": config.dim * config.kv_heads,
            "vocab": config.vocab,
            "bos": bos,
            "eos": eos,
            "image": image,
        },
    )
