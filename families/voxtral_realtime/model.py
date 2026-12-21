# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Voxtral Realtime encoder, tied decoder, and native audio contract."""

import base64
import json
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open


def _vocabulary(path, size, special):
    entries = json.loads(path.read_text(encoding="utf-8"))["vocab"]
    pieces = [b""] * special
    for index, entry in enumerate(entries[:size - special]):
        if entry["rank"] != index:
            raise ValueError("Tekken vocabulary must be ordered by rank")
        pieces.append(base64.b64decode(entry["token_bytes"], validate=True))
    if len(pieces) != size:
        raise ValueError("Tekken vocabulary and decoder disagree")
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    return struct.pack(f"<{size + 2}I", size, *offsets) + b"".join(pieces)


def _processor_contract(path, config, capacity):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    extractor = processor.feature_extractor
    instruct = processor.tokenizer.tokenizer.instruct_tokenizer
    encoder = instruct.audio_encoder
    tokenizer = instruct.tokenizer
    left, right = encoder.get_padding_audio()
    stride = config["audio_length_per_tok"] * extractor.hop_length
    prepared = processor(np.zeros(stride, dtype=np.float32), sampling_rate=extractor.sampling_rate,
                         return_tensors="np")
    ids = prepared["input_ids"][0].tolist()
    text = config["text_config"]
    if (tokenizer.n_words != text["vocab_size"] or len(ids) < 2 or ids[0] != text["bos_token_id"]
            or ids[1:] != [ids[1]] * (len(ids) - 1)
            or int(prepared["num_delay_tokens"]) != config["default_num_delay_tokens"]):
        raise ValueError("unsupported Voxtral Realtime delayed transcription prompt")
    left_samples, right_samples = len(left.audio_array), len(right.audio_array)
    if (left_samples % stride or right_samples % stride
            or prepared["input_features"].shape != (1, extractor.feature_size,
                (left_samples + stride + right_samples) // extractor.hop_length)):
        raise ValueError("unsupported Voxtral Realtime audio padding")
    if capacity <= (left_samples + right_samples) // stride:
        raise ValueError("max_sequence_length must leave room for audio and the checkpoint padding")
    metadata = {
        "capacity": capacity,
        "sample_rate": extractor.sampling_rate,
        "n_fft": extractor.n_fft,
        "hop_length": extractor.hop_length,
        "mels": extractor.feature_size,
        "log_mel_floor": extractor.global_log_mel_max - 8.0,
        "frames_per_token": config["audio_length_per_tok"],
        "left_samples": left_samples,
        "right_samples": right_samples,
        "prompt_ids": ids,
        "eos_token_id": text["eos_token_id"],
        "special_tokens": tokenizer.num_special_tokens,
        "width": text["hidden_size"],
        "vocab_size": text["vocab_size"],
        "decoder_layers": text["num_hidden_layers"],
        "cache_width": text["num_key_value_heads"] * text["head_dim"],
    }
    return metadata, np.ascontiguousarray(extractor.mel_filters, dtype="<f4")


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("speech_transcription", "trt", "bf16"):
        raise ValueError("Voxtral Realtime requires speech_transcription with the BF16 TensorRT backend")
    if request.dynamic_kv_cache:
        raise NotImplementedError("voxtral_realtime does not support dynamic_kv_cache")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"Voxtral Realtime quantization must be none or fp8, not {quantization!r}")
    if (request.max_batch_size != 1 or request.tensor_parallel_size != 1
            or request.context_parallel_size != 1 or request.fp32_layers
            or request.image_height or request.image_width or request.video_num_frames
            or request.mtp_seq_len):
        raise ValueError("Voxtral Realtime requires a single fixed-capacity audio decoder")
    from .graph import audio_encoder, text_decoder, write_plan

    path = Path(request.model_dir)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    audio, text = config["audio_config"], config["text_config"]
    if (config["model_type"] != "voxtral_realtime" or config["downsample_factor"] != 4
            or config["audio_length_per_tok"] != 8 or audio["hidden_act"] != "silu"
            or text["hidden_act"] != "silu" or config["projector_hidden_act"] != "gelu"
            or audio["num_attention_heads"] != audio["num_key_value_heads"]
            or not text["tie_word_embeddings"]
            or any(part["rope_parameters"]["rope_type"] != "default" for part in (audio, text))):
        raise ValueError("unsupported Voxtral Realtime checkpoint topology")
    max_rows = min(audio["max_position_embeddings"] // 4, text["sliding_window"])
    capacity = request.max_sequence_length or max_rows
    if not 1 <= capacity <= max_rows:
        raise ValueError(f"Voxtral Realtime max_sequence_length must be between 1 and {max_rows}")
    metadata, mel = _processor_contract(path, config, capacity)
    if mel.shape != (metadata["n_fft"] // 2 + 1, audio["num_mel_bins"]):
        raise ValueError("mel filters have an unexpected shape")
    writer.set_header(family="voxtral_realtime", task=request.task, backend=request.backend)
    with safe_open(path / "model.safetensors", framework="np") as weights:
        quant = None
        if quantization != "none":
            from .quantization import NORM, decoder_quantization

            quantized = [name for name in weights.keys()
                         if name.endswith(("weight_scale", "input_scale", "weight_scale_2", "_amax"))]
            if quantized or "quantization_config" in config or "quantization" in config:
                raise ValueError("Voxtral Realtime checkpoint is already quantized; FP8 self-quantization "
                                 "needs the original checkpoint")
            quant = decoder_quantization(config, weights.get_tensor(NORM), quantization)
        for name, graph, recipe in (("encoder.plan", audio_encoder, None),
                                    ("decoder.plan", text_decoder, quant)):
            with writer.open_section(name) as output:
                write_plan(output, graph, config, weights, capacity, request.verbose, recipe)
    writer.add_json("runtime.json", metadata)
    writer.add_bytes("mel_filters.f32", mel.tobytes())
    writer.add_bytes("vocabulary.bin", _vocabulary(path / "tekken.json", text["vocab_size"],
                                                  metadata["special_tokens"]))
