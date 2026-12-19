# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native, single-GPU Speech2Text LibriSpeech ASR bundle."""

from pathlib import Path

import numpy as np

from .config import MEL_BINS, SAMPLE_RATE, check_values, checkpoint_config, read_json, required_weights
from .quantization import FORMATS, quantize_speech_to_text, reject_quantized_checkpoint


def _load_weights(root, config):
    from safetensors import safe_open

    required = required_weights(config)
    embeddings = "model.decoder.embed_tokens.weight"
    with safe_open(root / "model.safetensors", framework="np") as source:
        keys = set(source.keys())
        if "lm_head.weight" in keys:
            required["lm_head.weight"] = required[embeddings]
        weights = {}
        for name, shape in required.items():
            if name not in keys:
                raise ValueError(f"Speech2Text missing tensor {name}")
            spec = source.get_slice(name)
            if tuple(spec.get_shape()) != shape or spec.get_dtype() != "F32":
                raise ValueError(f"Speech2Text requires FP32 {name} with shape {shape}")
            value = source.get_tensor(name)
            if not np.isfinite(value).all():
                raise ValueError(f"Speech2Text tensor {name} contains nonfinite values")
            weights[name] = value
    if "lm_head.weight" in weights and not np.array_equal(weights["lm_head.weight"], weights[embeddings]):
        raise ValueError("Speech2Text requires a tied output projection")
    weights["lm_head.weight"] = weights[embeddings]
    return weights


def _generation(root):
    config = read_json(root / "generation_config.json")
    check_values(config, {
        "bos_token_id": 0, "pad_token_id": 1, "eos_token_id": 2, "decoder_start_token_id": 2,
        "num_beams": 5, "early_stopping": True, "max_length": 200,
        "length_penalty": 1.0, "do_sample": False, "use_cache": True,
    }, defaults=("length_penalty", "do_sample", "use_cache"))
    unsupported = config.keys() - {
        "_from_model_config", "transformers_version", "bos_token_id", "pad_token_id",
        "eos_token_id", "decoder_start_token_id", "num_beams", "early_stopping", "max_length",
        "length_penalty", "do_sample", "use_cache",
    }
    if unsupported:
        raise ValueError(f"Speech2Text unsupported generation settings: {sorted(unsupported)}")
    return config


def _preprocessor(root):
    config = read_json(root / "preprocessor_config.json")
    expected = {
        "sampling_rate": SAMPLE_RATE, "feature_size": MEL_BINS, "num_mel_bins": MEL_BINS,
        "do_ceptral_normalize": True, "normalize_means": True, "normalize_vars": True,
        "padding_side": "right", "return_attention_mask": True,
    }
    check_values(config, expected, defaults=expected)
    for field in ("padding_value", "dither"):
        value = config.get(field, 0.0)
        if type(value) not in (int, float) or value != 0.0:
            raise ValueError(f"Speech2Text requires {field}=0")


def _token_pieces(root, vocab_size):
    import sentencepiece as spm

    settings = read_json(root / "tokenizer_config.json")
    expected = {
        "do_upper_case": False, "bos_token": "<s>", "pad_token": "<pad>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "</s>", "unk_token": "<unk>",
    }
    check_values(settings, expected, defaults=expected)
    if settings.get("tgt_lang") is not None or settings.get("lang_codes") is not None:
        raise ValueError("Speech2Text supports the English ASR tokenizer")
    vocab = read_json(root / "vocab.json")
    if len(vocab) != vocab_size or any(type(index) is not int for index in vocab.values()):
        raise ValueError("Speech2Text vocabulary geometry does not match the checkpoint")
    pieces = [None] * vocab_size
    for piece, index in vocab.items():
        if "\0" in piece:
            raise ValueError("Speech2Text tokenizer piece contains a NUL character")
        if not piece or not 0 <= index < vocab_size or pieces[index] is not None:
            raise ValueError("Speech2Text requires a contiguous vocabulary with unique token IDs")
        pieces[index] = piece
    if pieces[:4] != ["<s>", "<pad>", "</s>", "<unk>"]:
        raise ValueError("Speech2Text special token mapping does not match the checkpoint")

    processor = spm.SentencePieceProcessor(model_file=str(root / "sentencepiece.bpe.model"))
    for piece in pieces[4:]:
        identifier = processor.piece_to_id(piece)
        if processor.is_control(identifier) or processor.is_byte(identifier):
            raise ValueError("Speech2Text tokenizer contains unsupported control or byte pieces")
        # Native decoding joins the pieces and then expands the word boundary marker.
        if processor.decode([piece]) != piece.replace("▁", " ").removeprefix(" "):
            raise ValueError(f"Speech2Text piece has unsupported decoding semantics: {piece!r}")
    return pieces


def build(request, writer):
    if (request.task, request.precision, request.backend) != ("speech_transcription", "fp32", "trt"):
        raise ValueError("Speech2Text requires speech_transcription, fp32, and the trt backend")
    if request.dynamic_kv_cache:
        raise NotImplementedError("speech_to_text does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("speech_to_text does not support max_prefill_tokens")
    for field, value, default in (
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("max_batch_size", request.max_batch_size, 1),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("image_width", request.image_width, None),
        ("image_height", request.image_height, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"Speech2Text does not support {field}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"Speech2Text quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )

    root = Path(request.model_dir)
    raw_config = read_json(root / "config.json")
    if quantization is not None:
        reject_quantized_checkpoint(raw_config, root)
    config = checkpoint_config(raw_config)
    generation = _generation(root)
    _preprocessor(root)
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = generation["max_length"] - 1
    if type(capacity) is not int or not 1 <= capacity <= config["max_target_positions"]:
        raise ValueError("Speech2Text generation capacity must be in [1, 1024]")
    pieces = _token_pieces(root, config["vocab_size"])
    weights = _load_weights(root, config)
    quant_ctx = None
    if quantization is not None:
        quant_ctx = quantize_speech_to_text(config, weights, quantization)

    from .graph import compile_engine

    writer.set_header(family="speech_to_text", task=request.task, backend=request.backend)
    for component in ("encoder", "decoder"):
        plan = compile_engine(config, weights, capacity, component, request.verbose, quant_ctx)
        writer.add_bytes(component + ".plan", plan)
    writer.add_json("runtime.json", {"version": 1, "max_new_tokens": capacity, "pieces": pieces})
