# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundle builder for Cohere Transcribe 2.0 (cohere_asr_v2)."""

from __future__ import annotations

import json
from pathlib import Path

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter

from .config import PROMPT_LENGTH, ModelSpec, load_checkpoint_spec, slaney_mel_filterbank
from .weights import checkpoint_tensor_names, load_weights

FAMILY = "cohere_asr_v2"
TASK = "speech_transcription"
_SUPPORTED_PRECISIONS = ("bf16", "fp32")
_DEFAULT_OPT_LEVEL = 3
_MAX_PLAN_BYTES = 16 * 1024 * 1024 * 1024


def _build_runtime_json(
    spec: ModelSpec,
    pieces: list[str],
    special_ids: list[int],
    precision: str,
) -> bytes:
    payload = {
        "version": 1,
        "cache_dtype": precision,
        "prompt_length": PROMPT_LENGTH,
        "max_target_positions": spec.max_target_positions,
        "max_enc_frames": spec.max_enc_frames,
        "encoder": {
            "num_mel_bins": spec.encoder.num_mel_bins,
            "subsampling_factor": spec.encoder.subsampling_factor,
        },
        "decoder": {
            "vocab_size": spec.decoder.vocab_size,
            "num_layers": spec.decoder.num_hidden_layers,
            "num_attention_heads": spec.decoder.num_attention_heads,
            "num_key_value_heads": spec.decoder.num_key_value_heads,
            "head_dim": spec.decoder.head_dim,
        },
        "frontend": {
            "feature_size": spec.frontend.feature_size,
            "sampling_rate": spec.frontend.sampling_rate,
            "hop_length": spec.frontend.hop_length,
            "n_fft": spec.frontend.n_fft,
            "win_length": spec.frontend.win_length,
            "preemphasis": spec.frontend.preemphasis,
            "dither": spec.frontend.dither,
            "max_audio_clip_s": spec.frontend.max_audio_clip_s,
            "overlap_chunk_second": spec.frontend.overlap_chunk_second,
            "max_chunk_samples": spec.frontend.max_chunk_samples,
            "overlap_samples": spec.frontend.overlap_samples,
            "min_energy_window_samples": spec.frontend.min_energy_window_samples,
            "max_mel_frames": spec.frontend.max_mel_frames,
        },
        "prompt_ids": {
            "decoder_start_id": spec.prompt_ids.decoder_start_id,
            "start_of_context_id": spec.prompt_ids.start_of_context_id,
            "start_of_transcript_id": spec.prompt_ids.start_of_transcript_id,
            "pnc_id": spec.prompt_ids.pnc_id,
            "verbatim_id": spec.prompt_ids.verbatim_id,
            "clean_id": spec.prompt_ids.clean_id,
            "unklang_id": spec.prompt_ids.unklang_id,
            "eos_id": spec.prompt_ids.eos_id,
            "pad_id": spec.prompt_ids.pad_id,
            "language_ids": spec.prompt_ids.language_ids,
        },
        "special_ids": special_ids,
        "pieces": pieces,
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Validate *request*, build encoder and decoder TensorRT engines, and write bundle sections."""
    if request.task != TASK:
        raise ValueError(f"{FAMILY}: unsupported task {request.task!r}; expected {TASK!r}")
    if request.precision not in _SUPPORTED_PRECISIONS:
        raise ValueError(
            f"{FAMILY}: unsupported precision {request.precision!r}; expected one of {_SUPPORTED_PRECISIONS}"
        )
    if request.backend != "trt":
        raise ValueError(f"{FAMILY}: unsupported backend {request.backend!r}; expected 'trt'")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"{FAMILY} supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("cohere_asr_v2 does not support dynamic_kv_cache")
    if request.tensor_parallel_size != 1:
        raise ValueError(f"{FAMILY}: tensor_parallel_size must be 1")
    if request.context_parallel_size != 1:
        raise ValueError(f"{FAMILY}: context_parallel_size must be 1")
    if request.max_batch_size != 1:
        raise ValueError(f"{FAMILY}: max_batch_size must be 1")
    if request.fp32_layers:
        raise ValueError(f"{FAMILY}: fp32_layers is not supported")
    if request.image_width is not None or request.image_height is not None:
        raise ValueError(f"{FAMILY}: image dimensions are not applicable")
    if request.video_num_frames is not None:
        raise ValueError(f"{FAMILY}: video_num_frames is not applicable")
    if request.mtp_seq_len is not None:
        raise ValueError(f"{FAMILY}: mtp_seq_len is not applicable")
    if getattr(request, "graph_transform", None) is not None:
        raise ValueError(f"{FAMILY}: graph_transform is not supported")

    from .decoder_builder import build_decoder_engine
    from .encoder_builder import build_encoder_engine
    from .trt_ops import BF16, FP32

    model_dir = Path(request.model_dir)
    spec, pieces, special_ids = load_checkpoint_spec(
        model_dir,
        max_sequence_length=request.max_sequence_length,
    )
    mel_filters = slaney_mel_filterbank(
        num_frequency_bins=spec.frontend.n_fft // 2 + 1,
        num_mel_filters=spec.frontend.feature_size,
        sampling_rate=spec.frontend.sampling_rate,
    )
    runtime_json = _build_runtime_json(spec, pieces, special_ids, request.precision)

    weights = load_weights(model_dir, spec, precision=request.precision)
    quant = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(checkpoint_tensor_names(model_dir), spec, "fp8")
    compute_dt = BF16 if request.precision == "bf16" else FP32
    verbose = bool(request.verbose)

    encoder_plan = build_encoder_engine(
        spec,
        weights,
        compute=compute_dt,
        optimization_level=_DEFAULT_OPT_LEVEL,
        verbose=verbose,
        quant=quant,
    )
    decoder_plan = build_decoder_engine(
        spec,
        weights,
        compute=compute_dt,
        optimization_level=_DEFAULT_OPT_LEVEL,
        verbose=verbose,
        quant=quant,
    )

    encoder_view = memoryview(encoder_plan)
    decoder_view = memoryview(decoder_plan)
    if encoder_view.nbytes > _MAX_PLAN_BYTES:
        raise ValueError(
            f"{FAMILY}: encoder.plan ({encoder_view.nbytes} bytes) exceeds 16 GiB runtime limit"
        )
    if decoder_view.nbytes > _MAX_PLAN_BYTES:
        raise ValueError(
            f"{FAMILY}: decoder.plan ({decoder_view.nbytes} bytes) exceeds 16 GiB runtime limit"
        )

    writer.set_header(family="cohere_asr_v2", task=request.task, backend=request.backend)
    writer.add_bytes("runtime.json", runtime_json)
    writer.add_bytes("mel_filters.bin", mel_filters.tobytes())
    writer.add_bytes("encoder.plan", encoder_view)
    writer.add_bytes("decoder.plan", decoder_view)
