# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete dense Llama checkpoint-to-bundle build path."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .edge_llm import dispatch
from .build_routing import (
    dense_attention_mask_profile_error,
    native_kv_architecture_capability,
    native_kv_build_capability,
)
from .checkpoint_mapper import WeightDict, load_standard_weights
from .prepared_quantization import checkpoint_format
from .config import ModelConfig
from .dual_profile_decoder_builder import build_dual_profile_decoder_engine
from .native_kv_contract import validate_native_kv_weights
from .standard_decoder_builder import build_standard_decoder_engine


if TYPE_CHECKING:
    from .build_request import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
)


def _chat_template(model_dir: Path) -> bytes | None:
    template_path = model_dir / "chat_template.jinja"
    if template_path.is_file():
        return template_path.read_bytes()
    config_path = model_dir / "tokenizer_config.json"
    if config_path.is_file():
        document = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("tokenizer_config.json must contain one JSON object")
        template = document.get("chat_template")
        if template is None:
            return None
        if not isinstance(template, str):
            raise ValueError("tokenizer_config.json chat_template must be a string")
        return template.encode("utf-8")
    return None


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _dense_mask_error(
    config: ModelConfig,
    request: "BuildRequest",
    precision: str,
    max_sequence_length: int,
    quantized: bool,
) -> str | None:
    """Return why this request's dense prefill mask exceeds its bound, or None.

    Native KV and runtime-sized KV builds clamp one prefill enqueue to the
    explicit-attention chunk, and FP32 layer overrides use the single-token
    explicit graph. Every other route builds a dense prefill profile whose
    float32 mask spans [cache, 2 * cache].
    """
    if request.dynamic_kv_cache or request.fp32_layers:
        return None
    if native_kv_build_capability(
        config,
        precision=precision,
        max_cache_length=max_sequence_length,
        quantized=quantized,
    ).eligible:
        return None
    return dense_attention_mask_profile_error(max_sequence_length, max_sequence_length)


def _build_engine(
    config: ModelConfig,
    weights: WeightDict,
    max_sequence_length: int,
    *,
    precision: str,
    verbose: bool,
    quant_ctx=None,
    single_forward: bool = False,
) -> bytes:
    if single_forward:
        # Internal single forward pass: one full-sequence enqueue, without KV state.
        if quant_ctx is not None or weights.get("_prepared_quantized", False) or config.raw.get("quantization_config"):
            raise NotImplementedError("single forward requires unquantized weights")
        rope = config.raw.get("rope_parameters") or config.raw.get("rope_scaling")
        if rope:
            kind = rope.get("rope_type", rope.get("type", "default"))
            config.raw["rope_scaling"] = None if kind == "default" else rope
        return build_dual_profile_decoder_engine(
            config, weights, max_sequence_length, precision=precision, verbose=verbose,
            profile_mode="prefill", single_forward=True,
        )
    capability = native_kv_build_capability(
        config,
        precision=precision,
        max_cache_length=max_sequence_length,
        quantized=quant_ctx is not None or bool(weights.get("_prepared_quantized", False)),
        debug_layer_outputs=False,
    )
    if capability.eligible:
        validate_native_kv_weights(config, weights)
        config.raw["_native_kv_cache_metadata"] = {
            "native_kv_contract_version": 1,
            "native_kv_cache": True,
        }
        role = str(config.raw.get("_decoder_engine_role", ""))
        if role not in {"prefill", "decode"}:
            raise ValueError("native Llama build requires an explicit prefill or decode role")
        return build_dual_profile_decoder_engine(
            config,
            weights,
            max_sequence_length,
            precision="bf16",
            verbose=verbose,
            profile_mode=role,
            native_kv_cache=True,
        )

    config.raw.pop("_native_kv_cache_metadata", None)
    return build_standard_decoder_engine(
        config,
        weights,
        max_sequence_length,
        precision=precision,
        verbose=verbose,
        quant_ctx=quant_ctx,
    )


def _eos_token_ids(value: object) -> list[int]:
    """Normalise the stop tokens into a list.

    A checkpoint may name one stop token or several. Llama 3 and MiniCPM5 both
    ship a list, so a scalar cannot be assumed; booleans are rejected because
    `bool` is an `int` subclass and would otherwise pass as a token id.
    """
    values = value if isinstance(value, list) else [value]
    ids: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("llama eos_token_id must be an integer or a list of integers")
        ids.append(int(item))
    if not ids:
        raise ValueError("llama eos_token_id must name at least one token")
    return ids


def _runtime_config(model_dir: Path, config: ModelConfig, **updates) -> dict:
    runtime = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    runtime.update(config.raw.get("_native_kv_cache_metadata", {}))
    eos = config.eos_token_id
    generation_path = model_dir / "generation_config.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        if not isinstance(generation, dict):
            raise ValueError("generation_config.json must contain one JSON object")
        if "eos_token_id" in generation:
            eos = generation["eos_token_id"]
    eos_token_ids = _eos_token_ids(eos)
    # The scalar stays the first id so a bundle stays readable by a runtime that
    # predates multiple stop tokens; the list is written only when it adds
    # something, which keeps single-stop bundles byte-identical to before.
    runtime["eos_token_id"] = eos_token_ids[0]
    if len(eos_token_ids) > 1:
        runtime["eos_token_ids"] = eos_token_ids
    runtime.update(updates)
    return runtime


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Select complete-network offload or preserve the native Llama builder."""
    from .build_request import coerce_request

    request = coerce_request(request)
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Llama does not support MTP speculative decoding")

    from .edge_llm.config import LlamaBuildRequest
    from .edge_llm.dispatch import build_paired

    if isinstance(request, LlamaBuildRequest) and request.execution is not None:
        build_paired(request, writer, request.execution)
        return

    def _build_native(request: "BuildRequest", writer: "BundleWriter") -> None:
        """Build one dense Llama bundle through family-owned code only."""
        if request.image_height is not None:
            raise NotImplementedError("llama does not support image_height")

        if request.image_width is not None:
            raise NotImplementedError("llama does not support image_width")

        if request.video_num_frames is not None:
            raise NotImplementedError("llama does not support video_num_frames")

        if request.max_batch_size != 1:
            raise NotImplementedError("llama does not support max_batch_size")

        if request.context_parallel_size != 1:
            raise ValueError("this family does not support context parallelism")

        if request.task != "text_generation":
            raise ValueError("llama supports only task=text_generation")

        model_dir = Path(request.model_dir)
        config = ModelConfig.from_dir(model_dir)
        if not str(config.model_type).lower().startswith("llama"):
            raise ValueError(f"Llama does not support model_type={config.model_type!r}")
        precision = str(request.precision).lower()
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("Llama precision must be fp32, fp16, or bf16")
        architecture = native_kv_architecture_capability(config)
        if request.quantization not in {None, "none", "fp8", "nvfp4", "int4_awq"}:
            raise NotImplementedError(
                f"Llama does not support quantization={request.quantization!r}"
            )
        from .prepared_quantization import compressed_static_fp8

        embedded = config.raw.get("quantization_config") or {}
        sidecar = model_dir / "hf_quant_config.json"
        declared = json.loads(sidecar.read_text())["quantization"] if sidecar.is_file() else embedded
        source_format = None
        if compressed_static_fp8(embedded):
            source_format = "fp8"
        elif declared.get("quant_algo") in {"FP8", "NVFP4"}:
            source_format = declared["quant_algo"].lower()
        if source_format and request.quantization not in {None, source_format}:
            raise ValueError("Requested quantization conflicts with the prepared Llama source")
        quantized = source_format is not None or request.quantization in {"fp8", "nvfp4", "int4_awq"}
        # A prepared ModelOpt checkpoint may declare its format only in a sidecar file.
        dense_only = quantized or checkpoint_format(model_dir) is not None
        full_context = config.max_position_embeddings
        # Default to the full context only when the route this request takes at
        # that length keeps its prefill mask bounded; otherwise keep the short
        # dense fallback instead of emitting a bundle with an oversized mask.
        # A runtime-sized KV cache bounds prefill on every architecture, so
        # only the native route needs the native architecture contract.
        default_length = (
            full_context
            if (architecture.eligible or request.dynamic_kv_cache)
            and _dense_mask_error(config, request, precision, full_context, dense_only) is None
            else min(full_context, 256)
        )
        max_sequence_length = _positive_int(
            request.max_sequence_length or default_length,
            "max_sequence_length",
        )
        if max_sequence_length > config.max_position_embeddings:
            raise ValueError("Llama max_sequence_length exceeds checkpoint context capacity")
        if request.tensor_parallel_size != 1:
            raise NotImplementedError("Llama does not expose a tensor-parallel builder")
        if quantized and (request.dynamic_kv_cache or request.fp32_layers):
            raise NotImplementedError(
                "quantized Llama builds do not support dynamic_kv_cache or fp32_layers"
            )
        mask_error = _dense_mask_error(config, request, precision, max_sequence_length, dense_only)
        if mask_error is not None:
            alternatives = []
            if architecture.eligible and not dense_only:
                alternatives.append(
                    "use --precision bf16 without --max-sequence-length "
                    "(TensorRT native KV cache at the full context)"
                )
            if not quantized:
                alternatives.append("add --dynamic-kv-cache (bounded prefill chunks)")
            alternatives.append("lower --max-sequence-length")
            raise ValueError(
                f"Llama precision={precision} max_sequence_length={max_sequence_length} "
                f"is rejected before building: {mask_error}. Instead, "
                + ", or ".join(alternatives)
                + "."
            )

        config.raw["_model_dir"] = str(model_dir)
        config.raw["_fp32_layers"] = list(request.fp32_layers)
        config.raw["_resolved_build_precision"] = precision
        config.raw["dynamic_kv_cache"] = request.dynamic_kv_cache
        config.raw["_quantized_build_requested"] = quantized
        quant_ctx = None
        # PreparedLinear consumes these source bytes and scales directly. Do not
        # construct a second quantization context for an explicit FP8 request.
        if quantized and source_format is None:
            from . import graph_ops
            from .quantization import calibrate_llama

            quant_ctx = calibrate_llama(model_dir, config, graph_ops, request.quantization)
        weights = load_standard_weights(
            str(model_dir),
            config,
            precision=precision,
            fp32_layers=request.fp32_layers,
            quant_ctx=quant_ctx,
        )

        if weights.get("_prepared_quantized", False):
            kv_algo = declared.get("kv_cache_quant_algo")
            if kv_algo not in (None, "FP8"):
                raise NotImplementedError(f"Unsupported prepared Llama cache format: {kv_algo!r}")
            scales = [f"layer.{i}.kv_{kind}_scale" in weights
                      for i in range(config.num_hidden_layers) for kind in ("k", "v")]
            if (kv_algo == "FP8" or any(scales)) and not all(scales):
                raise ValueError("Prepared Llama FP8 cache requires calibrated K and V for every layer")
            weights["_fp8_kv_cache"] = all(scales)

        writer.set_header(family="llama", task=request.task, backend=request.backend)
        if request.dynamic_kv_cache:
            if request.fp32_layers:
                raise NotImplementedError(
                    "runtime-sized Llama KV cache does not support FP32 layer overrides"
                )
            config.raw["_decoder_engine_role"] = "dual_profile"
            plan = _build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                quant_ctx=quant_ctx,
            )
            writer.add_bytes("engine.plan", plan)
            layout = "dual_profile"
        elif request.fp32_layers or weights.get("_prepared_quantized", False):
            config.raw["_decoder_engine_role"] = "dual_profile"
            plan = _build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                quant_ctx=quant_ctx,
            )
            writer.add_bytes("engine.plan", plan)
            layout = "dual_profile"
        else:
            config.raw["_decoder_engine_role"] = "prefill"
            prefill = _build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                quant_ctx=quant_ctx,
            )
            # Note (Jiaxin Deng): avoid retaining both plans during decode compilation.
            writer.add_bytes("prefill.plan", prefill)
            del prefill
            config.raw["_decoder_engine_role"] = "decode"
            decode = _build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                quant_ctx=quant_ctx,
            )
            writer.add_bytes("engine.plan", decode)
            layout = "split"
        config.raw.pop("_decoder_engine_role", None)

        runtime_config = _runtime_config(
            model_dir,
            config,
            precision=precision,
            max_cache_length=max_sequence_length,
            decoder_engine_layout=layout,
        )
        if weights.get("_fp8_kv_cache", False):
            runtime_config["fp8_kv_cache"] = True
        if request.dynamic_kv_cache:
            runtime_config["dynamic_kv_cache"] = True
        writer.add_json("runtime.json", runtime_config)
        for filename in _BUNDLE_FILES:
            path = model_dir / filename
            if path.is_file():
                writer.add_bytes(filename, path.read_bytes())
        template = _chat_template(model_dir)
        if template is not None:
            writer.add_bytes("chat_template.jinja", template)

    dispatch.build(request, writer, _build_native)
