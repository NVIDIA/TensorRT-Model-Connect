# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL routed-expert image-language generation."""

from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import ml_dtypes
import numpy as np
import tensorrt as trt
from .config import ModelConfig, get_rope_scaling
from .checkpoint_mapper import WeightDict, _open_safetensors, _load_tensor
from . import graph_ops, graph_blocks
from .moe import add_moe

_DEFAULT_FIXED_IMAGE_SIZE = 448
# Prompt rows per prefill-engine call; longer prompts run as consecutive
# chunks. Measured on B200 and B300 against 128 and 256 rows: 512-row chunks
# with a 128-row optimization shape gave the shortest prefill for 300 to 1500
# prompt rows.
PREFILL_ROWS = 512
_PREFILL_OPT_ROWS = 128
EXPERT_STACKS = ("w_gate", "w_up", "w_down")
_VISION_COMPONENT = 28
_VISION_LAYER_OFFSET = 29


def _is_qwen3_vl(config: ModelConfig) -> bool:
    """Detect Qwen3-VL by the presence of deepstack_visual_indexes."""
    vc = config.raw.get("vision_config", {})
    return bool(vc.get("deepstack_visual_indexes"))


def _add_nan_safe_deepstack_gate(
    network: trt.INetworkDefinition,
    deepstack_embed: trt.ITensor,
    active: trt.ITensor,
) -> trt.ITensor:
    """Hard-zero an inactive DeepStack input without propagating NaNs."""
    zero = graph_ops.add_constant(
        network, (1, 1), np.zeros((1, 1), dtype=np.float32), dtype=np.float32
    )
    if zero.dtype != active.dtype:
        zero = network.add_cast(zero, active.dtype).get_output(0)
    condition = network.add_elementwise(active, zero, trt.ElementWiseOperation.GREATER).get_output(
        0
    )
    return network.add_select(condition, deepstack_embed, zero).get_output(0)


def _fixed_image_dimensions(config: ModelConfig) -> tuple[int, int]:
    """Resolve and validate the fixed Qwen3-VL-MoE vision profile dimensions."""
    family_options = config.raw.get("_family_build_options", {})
    vision_options = (
        family_options.get("qwen3_vl_moe_vision", {}) if isinstance(family_options, dict) else {}
    )
    if not isinstance(vision_options, dict):
        raise ValueError("qwen3_vl_moe_vision build options must be an object")

    height = int(vision_options.get("image_height", _DEFAULT_FIXED_IMAGE_SIZE))
    width = int(vision_options.get("image_width", _DEFAULT_FIXED_IMAGE_SIZE))
    vision_config = config.raw.get("vision_config", {})
    patch_size = int(vision_config.get("patch_size", 14))
    merge_size = int(vision_config.get("spatial_merge_size", 2))
    alignment = patch_size * merge_size
    if height <= 0 or width <= 0:
        raise ValueError("Qwen3-VL-MoE image dimensions must be positive")
    if height % alignment or width % alignment:
        raise ValueError(
            "Qwen3-VL-MoE image dimensions must be divisible by patch_size * "
            f"spatial_merge_size ({alignment}); got {height}x{width}"
        )
    if _is_qwen3_vl(config) and height != width:
        raise ValueError("Rectangular vision profiles currently support Qwen2.5-VL only")
    return height, width


def _vision_build_options(config: ModelConfig) -> dict:
    family_options = config.raw.get("_family_build_options", {})
    vision_options = (
        family_options.get("qwen3_vl_moe_vision", {}) if isinstance(family_options, dict) else {}
    )
    if not isinstance(vision_options, dict):
        raise ValueError("qwen3_vl_moe_vision build options must be an object")
    return vision_options


def _dynamic_vision_profile(
    model_dir: str,
    config: ModelConfig,
) -> tuple[bool, int, int, int]:
    """Resolve dynamic smart-resize limits from build and processor configs."""
    options = _vision_build_options(config)
    enabled = bool(
        options.get(
            "dynamic_resolution", not any(key in options for key in ("image_height", "image_width"))
        )
    )
    processor_config: dict = {}
    processor_path = Path(model_dir) / "preprocessor_config.json"
    if processor_path.exists():
        with processor_path.open(encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            processor_config = loaded

    min_pixels = int(options.get("min_pixels", 0))
    max_pixels = int(options.get("max_pixels", 0))
    if min_pixels <= 0:
        size = processor_config.get("size", {})
        min_pixels = int(
            processor_config.get(
                "min_pixels", size.get("shortest_edge", 65536 if _is_qwen3_vl(config) else 3136)
            )
        )
    if max_pixels <= 0:
        # Preserve the existing 448-square token budget while allowing the
        # checkpoint's smart-resize geometry within that declared build limit.
        # A larger explicit max_pixels, such as the checkpoint's own limit,
        # also enlarges the default text capacity below.
        max_pixels = _DEFAULT_FIXED_IMAGE_SIZE**2
    opt_pixels = int(options.get("opt_pixels", 200704))
    if not min_pixels <= opt_pixels <= max_pixels:
        raise ValueError(
            "qwen3_vl_moe_vision pixel limits must satisfy min_pixels <= opt_pixels <= max_pixels"
        )
    return enabled, min_pixels, opt_pixels, max_pixels


def _default_sequence_length(model_dir: str, config: ModelConfig) -> int:
    """Reserve the largest image the dynamic vision profile admits plus text."""
    from .qwen3_vl_moe_vision_builder import _smart_resize_max_profile_patches

    length = 256
    enabled, minimum, _, maximum = _dynamic_vision_profile(model_dir, config)
    if enabled:
        vision = config.raw.get("vision_config", {})
        patch_size = int(vision.get("patch_size", 16 if _is_qwen3_vl(config) else 14))
        merge_size = int(vision.get("spatial_merge_size", 2))
        patches = _smart_resize_max_profile_patches(minimum, maximum, patch_size, merge_size)
        length += patches // (merge_size * merge_size)
    return min(config.max_position_embeddings, length)


def _load_vision_weights(model_dir: str, config: ModelConfig) -> WeightDict:
    """Load vision encoder weights (visual.* prefix) from safetensors."""
    from pathlib import Path

    model_dir_path = Path(model_dir)
    readers = _open_safetensors(model_dir_path)

    weights = WeightDict()
    for reader in readers:
        for key in reader.keys():
            if key.startswith("visual."):
                weights[key] = _load_tensor(readers, key)
            elif key.startswith("model.visual."):
                # Qwen3-VL uses "model.visual.*" prefix — strip "model." prefix
                canon = key[len("model.") :]
                weights[canon] = _load_tensor(readers, key)

    return weights


def _tokenizer_runtime_contract(model_dir: Path) -> dict[str, object]:
    """Resolve this family's exact native-tokenizer framing."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=False,
        use_fast=True,
    )
    default_ids = list(tokenizer.encode("hello"))
    plain_ids = list(tokenizer.encode("hello", add_special_tokens=False))
    if default_ids == plain_ids:
        prefix_ids, suffix_ids = [], []
    elif not plain_ids:
        prefix_ids, suffix_ids = default_ids, []
    else:
        frame = next(
            (
                start
                for start in range(len(default_ids) - len(plain_ids) + 1)
                if default_ids[start : start + len(plain_ids)] == plain_ids
            ),
            None,
        )
        if frame is None:
            raise RuntimeError("tokenizer special-token framing is not a prefix/suffix")
        prefix_ids = default_ids[:frame]
        suffix_ids = default_ids[frame + len(plain_ids) :]
    return {
        "tokenizer_add_special_tokens": False,
        "tokenizer_prefix_ids": prefix_ids,
        "tokenizer_suffix_ids": suffix_ids,
    }


def _generation_token_contract(model_dir: Path, vocab_size: int) -> dict[str, object]:
    path = model_dir / "generation_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Qwen3-VL-MoE checkpoint has no generation_config.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Qwen3-VL-MoE generation_config.json must contain one object")
    bos = payload.get("bos_token_id")
    raw_eos = payload.get("eos_token_id")
    eos_values = raw_eos if isinstance(raw_eos, list) else [raw_eos]
    if isinstance(bos, bool) or not isinstance(bos, int):
        raise ValueError("Qwen3-VL-MoE generation_config.json requires integer bos_token_id")
    if not eos_values:
        raise ValueError("Qwen3-VL-MoE generation_config.json requires eos_token_id")
    eos_ids: list[int] = []
    for value in eos_values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "Qwen3-VL-MoE generation_config.json eos_token_id must contain integers"
            )
        if value < 0 or value >= vocab_size or value in eos_ids:
            raise ValueError("Qwen3-VL-MoE generation_config.json has invalid eos_token_id")
        eos_ids.append(value)
    return {"id_bos": bos, "id_eos": eos_ids[0], "id_eos_ids": eos_ids}


def _build_qwen3_vl_decoder(
    config: ModelConfig,
    weights: WeightDict,
    max_cache_length: int,
    *,
    deepstack_num_levels: int = 0,
    precision: str = "fp32",
    quant_ctx=None,
    verbose: bool = False,
    debug_layer_outputs: bool = False,
    engine_role: str | None = None,
    prefill_rows: int = PREFILL_ROWS,
) -> memoryview:
    """Build Qwen3-VL text decoder with DeepStack injection.

    Uses graph_blocks composition instead of standard_decoder_builder so
    that DeepStack embeddings can be injected after each of the first N
    complete decoder layers (where N = deepstack_num_levels), matching the
    Hugging Face Qwen3-VL text-model forward order.

    Extra engine inputs (when deepstack_num_levels > 0):
      - deepstack_embed_0..N: [Sq, hidden] per-level embeddings
      - deepstack_active: [Sq, 1] per-position selector

    ``engine_role`` "decode" builds the one-row engine and "prefill" the
    engine for chunks of up to ``prefill_rows`` rows. Both read the routed
    expert stacks from the inputs ``expert_input_name(stem, layer)`` so one
    device copy serves both engines; decode gathers each row's experts and
    prefill runs every expert as batched GEMMs. "dual_profile" keeps the
    experts as constants and gathers in both profiles of one engine.
    """

    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "bf16":
        work_np_dtype, work_trt_dtype = ml_dtypes.bfloat16, trt.bfloat16
    elif precision == "fp32":
        work_np_dtype, work_trt_dtype = np.float32, trt.float32
    else:
        raise ValueError(
            f"Unsupported Qwen3-VL precision {precision!r}; expected fp32, fp16 or bf16"
        )
    selected_fp32_layers = {
        int(index)
        for index in config.raw.get("_fp32_layers", ())
        if 0 <= int(index) < config.num_hidden_layers
    }

    def _cast_work_dtype(tensor: trt.ITensor) -> trt.ITensor:
        # Keep strongly typed operations in the declared work dtype.
        if tensor.dtype == work_trt_dtype:
            return tensor
        return network.add_cast(tensor, work_trt_dtype).get_output(0)

    attention_size: int = weights.get("_attention_size", config.attention_size)
    mlp_size: int = weights.get("_mlp_size", config.intermediate_size)
    hidden = config.hidden_size
    vocab = config.vocab_size
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = attention_size // num_heads
    kv_attention_size = graph_blocks.infer_kv_attention_size(
        weights, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    rope_scaling = get_rope_scaling(config.raw)
    raw_mrope_section = (
        rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None
    )
    mrope_section = (
        tuple(int(value) for value in raw_mrope_section) if raw_mrope_section is not None else None
    )
    mrope_interleaved = bool(
        rope_scaling.get("mrope_interleaved", False) if isinstance(rope_scaling, dict) else False
    )
    if mrope_section is not None:
        graph_ops.mrope_frequency_axis_map(mrope_section, head_dim, interleaved=mrope_interleaved)
    attention_window = max_cache_length + 1
    decoder_engine_role = engine_role or str(config.raw.get("_decoder_engine_role", "dual_profile"))
    if decoder_engine_role not in {"dual_profile", "prefill", "decode"}:
        raise ValueError(f"invalid Qwen3-VL-MoE decoder engine role: {decoder_engine_role!r}")
    expert_inputs = decoder_engine_role != "dual_profile"
    max_prefill_length = min(
        prefill_rows if decoder_engine_role == "prefill" else 64, max_cache_length
    )
    opt_prefill_length = min(
        _PREFILL_OPT_ROWS if decoder_engine_role == "prefill" else 32, max_prefill_length
    )

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    trt_config = builder.create_builder_config()
    trt_config.builder_optimization_level = 1

    # --- Inputs ---
    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    mrope_position_ids = (
        network.add_input("mrope_position_ids", trt.int32, (3, -1))
        if mrope_section is not None
        else None
    )
    attention_mask = network.add_input("attention_mask", trt.float32, (-1, -1))

    # VL embed_input
    input_embed_tensor = network.add_input("input_embed", trt.float32, (-1, hidden))
    use_input_embed_tensor = network.add_input("use_input_embed", trt.float32, (-1, 1))

    # DeepStack inputs
    ds_embed_inputs = []
    ds_active_tensor = None
    if deepstack_num_levels > 0:
        for i in range(deepstack_num_levels):
            ds_in = network.add_input(f"deepstack_embed_{i}", trt.float32, (-1, hidden))
            ds_embed_inputs.append(ds_in)
        ds_active_tensor = network.add_input("deepstack_active", trt.float32, (-1, 1))

    # KV cache inputs, declared at the work dtype so the runtime KV buffer
    # matches the decode precision (bf16/fp16 halves KV size and speeds up
    # decode); the C++ runtime sizes the cache from the engine input dtype.
    # Mirrors the whisper/canary decoder builders.
    cache_k_inputs = []
    cache_v_inputs = []
    for i in range(num_layers):
        ck = network.add_input(
            graph_ops.layer_tensor_name("cache_k", i),
            work_trt_dtype,
            (max_cache_length, kv_attention_size),
        )
        cv = network.add_input(
            graph_ops.layer_tensor_name("cache_v", i),
            work_trt_dtype,
            (max_cache_length, kv_attention_size),
        )
        cache_k_inputs.append(ck)
        cache_v_inputs.append(cv)

    expert_stacks: list[list[trt.ITensor] | None] = [None] * num_layers
    if expert_inputs:
        for i in range(num_layers):
            expert_stacks[i] = [
                network.add_input(
                    expert_input_name(stem, i),
                    work_trt_dtype,
                    weights[f"layer.{i}.experts.{stem}"].shape,
                )
                for stem in EXPERT_STACKS
            ]

    def _add_profile(opt_sq: int, max_sq: int, *, min_sq: int = 1) -> None:
        profile = builder.create_optimization_profile()
        profile.set_shape("token_id", (min_sq,), (opt_sq,), (max_sq,))
        profile.set_shape("position_id", (min_sq,), (opt_sq,), (max_sq,))
        if mrope_position_ids is not None:
            profile.set_shape("mrope_position_ids", (3, min_sq), (3, opt_sq), (3, max_sq))
        profile.set_shape(
            "attention_mask",
            (min_sq, max_cache_length + min_sq),
            (opt_sq, max_cache_length + opt_sq),
            (max_sq, max_cache_length + max_sq),
        )
        profile.set_shape("input_embed", (min_sq, hidden), (opt_sq, hidden), (max_sq, hidden))
        profile.set_shape("use_input_embed", (min_sq, 1), (opt_sq, 1), (max_sq, 1))
        for level in range(deepstack_num_levels):
            profile.set_shape(
                f"deepstack_embed_{level}", (min_sq, hidden), (opt_sq, hidden), (max_sq, hidden)
            )
        if deepstack_num_levels > 0:
            profile.set_shape("deepstack_active", (min_sq, 1), (opt_sq, 1), (max_sq, 1))
        trt_config.add_optimization_profile(profile)

    if decoder_engine_role == "dual_profile":
        _add_profile(opt_prefill_length, max_prefill_length)
    if decoder_engine_role == "prefill":
        # One-row chunks run on the decode engine: TensorRT 11.1 computes the
        # batched expert GEMMs of a single row wrongly when the expert stacks
        # are engine inputs.
        _add_profile(opt_prefill_length, max_prefill_length, min_sq=min(2, max_prefill_length))
    if decoder_engine_role in {"dual_profile", "decode"}:
        _add_profile(1, 1)

    fp32_attention_mask = attention_mask
    fp32_ds_embed_inputs = list(ds_embed_inputs)
    fp32_ds_active_tensor = ds_active_tensor
    # KV inputs are already at the work dtype. The fp16 mixed-precision fp32
    # layers read them through an up-cast; bf16/fp32 leave selected_fp32_layers
    # empty, so these views go unused there.
    if work_trt_dtype != trt.float32 and selected_fp32_layers:
        fp32_cache_k_inputs = [
            network.add_cast(ck, trt.float32).get_output(0) for ck in cache_k_inputs
        ]
        fp32_cache_v_inputs = [
            network.add_cast(cv, trt.float32).get_output(0) for cv in cache_v_inputs
        ]
    else:
        fp32_cache_k_inputs = list(cache_k_inputs)
        fp32_cache_v_inputs = list(cache_v_inputs)
    float_inputs = [attention_mask, input_embed_tensor, use_input_embed_tensor]
    float_inputs.extend(ds_embed_inputs)
    if ds_active_tensor is not None:
        float_inputs.append(ds_active_tensor)
    if work_trt_dtype != trt.float32:
        cast_inputs = [
            network.add_cast(value, work_trt_dtype).get_output(0) for value in float_inputs
        ]
        attention_mask, input_embed_tensor, use_input_embed_tensor = cast_inputs[:3]
        cursor = 3
        ds_embed_inputs = cast_inputs[cursor : cursor + len(ds_embed_inputs)]
        cursor += len(ds_embed_inputs)
        if ds_active_tensor is not None:
            ds_active_tensor = cast_inputs[cursor]
            cursor += 1

    # --- Shared constants ---
    embedding_table = graph_ops.add_constant(
        network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype
    )

    graph_ops.validate_native_rope_dim(head_dim, field_name="head_dim")
    cos_half_np = graph_ops.make_rope_table_half_dim(
        attention_window, head_dim, config.rope_theta, True
    )
    sin_half_np = graph_ops.make_rope_table_half_dim(
        attention_window, head_dim, config.rope_theta, False
    )
    cos_half_tensor = _cast_work_dtype(
        graph_ops.add_constant(network, cos_half_np.shape, cos_half_np, dtype=work_np_dtype)
    )
    sin_half_tensor = _cast_work_dtype(
        graph_ops.add_constant(network, sin_half_np.shape, sin_half_np, dtype=work_np_dtype)
    )
    eps_tensor = _cast_work_dtype(
        graph_ops.add_constant(
            network,
            (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype,
        )
    )
    fp32_cos_half_tensor = None
    fp32_sin_half_tensor = None
    fp32_eps_tensor = None
    if precision == "fp16" and selected_fp32_layers:
        fp32_cos_half_tensor = graph_ops.add_constant(
            network, cos_half_np.shape, cos_half_np, dtype=np.float32
        )
        fp32_sin_half_tensor = graph_ops.add_constant(
            network, sin_half_np.shape, sin_half_np, dtype=np.float32
        )
        fp32_eps_tensor = graph_ops.add_constant(
            network, (1, 1), np.array([config.rms_norm_eps], dtype=np.float32), dtype=np.float32
        )

    # --- Embedding (with input_embed override for VL) ---
    gather = network.add_gather(embedding_table, token_id, 0)
    token_embed = _cast_work_dtype(gather.get_output(0))

    # Conditional: (1 - flag) * token_embed + flag * input_embed
    one_const = _cast_work_dtype(
        graph_ops.add_constant(
            network, (1, 1), np.array([1.0], dtype=work_np_dtype), dtype=work_np_dtype
        )
    )
    inv_flag = network.add_elementwise(
        one_const, use_input_embed_tensor, trt.ElementWiseOperation.SUB
    )
    tok_part = network.add_elementwise(
        inv_flag.get_output(0), token_embed, trt.ElementWiseOperation.PROD
    )
    embed_part = network.add_elementwise(
        use_input_embed_tensor, input_embed_tensor, trt.ElementWiseOperation.PROD
    )
    hidden_sum = network.add_elementwise(
        tok_part.get_output(0), embed_part.get_output(0), trt.ElementWiseOperation.SUM
    )
    hidden_state = hidden_sum.get_output(0)

    if debug_layer_outputs:
        _mark_debug_output(network, hidden_state, "debug_embed")

    # --- Decoder layers with DeepStack injection ---
    present_k_outputs = []
    present_v_outputs = []

    for layer_idx in range(num_layers):
        prefix = f"layer.{layer_idx}"
        layer_is_fp32 = precision == "fp16" and layer_idx in selected_fp32_layers
        layer_np_dtype = np.float32 if layer_is_fp32 else work_np_dtype
        layer_trt_dtype = trt.float32 if layer_is_fp32 else work_trt_dtype
        layer_hidden = graph_blocks.cast_to_dtype(network, hidden_state, layer_trt_dtype)
        layer_cache_k = (
            fp32_cache_k_inputs[layer_idx] if layer_is_fp32 else cache_k_inputs[layer_idx]
        )
        layer_cache_v = (
            fp32_cache_v_inputs[layer_idx] if layer_is_fp32 else cache_v_inputs[layer_idx]
        )
        layer_attention_mask = fp32_attention_mask if layer_is_fp32 else attention_mask
        layer_eps_tensor = fp32_eps_tensor if layer_is_fp32 else eps_tensor
        layer_cos_half_tensor = fp32_cos_half_tensor if layer_is_fp32 else cos_half_tensor
        layer_sin_half_tensor = fp32_sin_half_tensor if layer_is_fp32 else sin_half_tensor
        assert layer_eps_tensor is not None
        assert layer_cos_half_tensor is not None
        assert layer_sin_half_tensor is not None

        # Attention block via graph_blocks
        attn = graph_blocks.add_attention_block(
            network,
            layer_hidden,
            layer_cache_k,
            layer_cache_v,
            layer_attention_mask,
            position_id,
            weights=weights,
            prefix=prefix,
            hidden_size=hidden,
            attention_size=attention_size,
            kv_attention_size=kv_attention_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            max_cache_length=max_cache_length,
            eps_tensor=layer_eps_tensor,
            norm_type="rmsnorm",
            position_type="rope",
            cos_half_tensor=layer_cos_half_tensor,
            sin_half_tensor=layer_sin_half_tensor,
            rotary_embedding_dim=head_dim,
            dtype=layer_np_dtype,
            quant_ctx=quant_ctx,
            sequence_length=None,
            mrope_position_ids=mrope_position_ids,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )

        attn_out = attn["attn_out"]
        present_k_outputs.append(attn["present_k"])
        present_v_outputs.append(attn["present_v"])

        # Residual after attention
        residual1 = network.add_elementwise(layer_hidden, attn_out, trt.ElementWiseOperation.SUM)
        post_attn = residual1.get_output(0)

        # Post-attention norm
        norm2 = graph_blocks.apply_norm(
            network,
            post_attn,
            hidden,
            weights[f"{prefix}.post_attn_norm"],
            weights.get(f"{prefix}.post_attn_norm_beta"),
            layer_eps_tensor,
            "rmsnorm",
            dtype=layer_np_dtype,
        )

        # Routed experts replace the dense text MLP; DeepStack follows the full layer.
        mlp_out = add_moe(
            network,
            norm2,
            weights,
            prefix,
            top_k=config.raw["text_config"]["num_experts_per_tok"],
            dtype=layer_np_dtype,
            batched=decoder_engine_role == "prefill",
            experts=expert_stacks[layer_idx],
        )

        # Final residual
        residual2 = network.add_elementwise(post_attn, mlp_out, trt.ElementWiseOperation.SUM)
        hidden_state = graph_blocks.cast_to_dtype(network, residual2.get_output(0), work_trt_dtype)

        # Hugging Face applies DeepStack after the complete decoder layer,
        # including the MLP residual, before passing state to the next layer.
        if layer_idx < deepstack_num_levels and ds_active_tensor is not None:
            layer_ds_active = fp32_ds_active_tensor if layer_is_fp32 else ds_active_tensor
            layer_ds_embed = (
                fp32_ds_embed_inputs[layer_idx] if layer_is_fp32 else ds_embed_inputs[layer_idx]
            )
            assert layer_ds_active is not None
            ds_gated = _add_nan_safe_deepstack_gate(network, layer_ds_embed, layer_ds_active)
            deepstack_sum = network.add_elementwise(
                hidden_state, ds_gated, trt.ElementWiseOperation.SUM
            )
            hidden_state = graph_blocks.cast_to_dtype(
                network, deepstack_sum.get_output(0), work_trt_dtype
            )

        if debug_layer_outputs:
            _mark_debug_output(network, residual1.get_output(0), f"debug_post_attn_{layer_idx}")
            _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")

    # --- Final norm ---
    final_norm = weights.get("final_norm")
    if final_norm is not None and len(final_norm) > 0:
        hidden_state = graph_blocks.apply_norm(
            network,
            hidden_state,
            hidden,
            final_norm,
            None,
            eps_tensor,
            "rmsnorm",
            dtype=work_np_dtype,
        )

    # --- LM head (last prompt row only) ---
    hidden_shape = network.add_shape(hidden_state).get_output(0)
    one_hidden = graph_ops.add_constant(
        network, (2,), np.array([1, hidden], dtype=np.int64), dtype=np.int64
    )
    last_start = network.add_elementwise(
        hidden_shape, one_hidden, trt.ElementWiseOperation.SUB
    ).get_output(0)
    last_size = graph_ops.add_constant(
        network, (2,), np.array([1, hidden], dtype=np.int64), dtype=np.int64
    )
    last_slice = network.add_slice(hidden_state, start=(0, 0), shape=(0, 0), stride=(1, 1))
    last_slice.set_input(1, last_start)
    last_slice.set_input(2, last_size)
    last_hidden = last_slice.get_output(0)
    logits = graph_ops.add_matmul_rhs_constant(
        network, last_hidden, hidden, vocab, weights["w_out"], dtype=work_np_dtype
    )
    b_out = np.zeros(vocab, dtype=work_np_dtype)
    logits = graph_ops.add_bias_sum(network, logits, vocab, b_out, dtype=work_np_dtype)
    if logits.dtype != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)

    logits.name = "logits"
    network.mark_output(logits)

    # --- Present K/V outputs, marked at the work dtype so they round-trip with
    # the work-dtype KV cache inputs (fp16 fp32-layers emit fp32 and cast down).
    for i in range(num_layers):
        pk = present_k_outputs[i]
        pv = present_v_outputs[i]
        if pk.dtype != work_trt_dtype:
            pk = network.add_cast(pk, work_trt_dtype).get_output(0)
        if pv.dtype != work_trt_dtype:
            pv = network.add_cast(pv, work_trt_dtype).get_output(0)
        pk.name = graph_ops.layer_tensor_name("present_k", i)
        pv.name = graph_ops.layer_tensor_name("present_v", i)
        network.mark_output(pk)
        network.mark_output(pv)

    # --- Build ---
    if verbose:
        print(
            f"[trtmc build] Building Qwen3-VL decoder engine "
            f"({num_layers} layers, hidden={hidden}, attn={attention_size}, "
            f"mlp={mlp_size}, cache={max_cache_length}, "
            f"deepstack_levels={deepstack_num_levels}) ...",
            file=sys.stderr,
        )

    plan = builder.build_serialized_network(network, trt_config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")

    return memoryview(plan)


def expert_input_name(stem: str, layer: int | str) -> str:
    """Engine input carrying one layer's routed expert stack (``w_gate``, ``w_up`` or ``w_down``)."""
    return f"experts_{stem.removeprefix('w_')}_{layer}"


def _write_expert_sections(writer, weights, num_layers: int) -> None:
    """One section per layer: the gate, up and down stacks, contiguous, in the engine input dtype."""
    for i in range(num_layers):
        with writer.open_section(f"experts_{i}.bin") as section:
            for stem in EXPERT_STACKS:
                stack = np.ascontiguousarray(weights[f"layer.{i}.experts.{stem}"])
                section.write(memoryview(stack.view(np.uint8)))


def _mark_debug_output(network, tensor, name):
    tensor.name = name
    network.mark_output(tensor)


class _VisionContract:
    def build_vision_engine(
        self,
        model_dir: str,
        config: ModelConfig,
        weights: WeightDict,
        *,
        precision: str = "fp32",
        verbose: bool = False,
    ) -> bytes | None:
        vision_config = config.raw.get("vision_config")
        if vision_config is None:
            return None

        vision_weights = _load_vision_weights(model_dir, config)
        selected_fp32 = {int(index) for index in config.raw.get("_fp32_layers", ())}
        vision_fp32_layers = {
            index - _VISION_LAYER_OFFSET for index in selected_fp32 if index >= _VISION_LAYER_OFFSET
        }
        # Qwen2.5-VL's vision tower has no BF16 path; Qwen3-VL does and must
        # follow the decoder BF16 precision contract.
        if precision == "bf16" and not _is_qwen3_vl(config):
            vision_precision = "fp32"
        elif precision == "fp16" and _VISION_COMPONENT in selected_fp32:
            vision_precision = "fp32"
        else:
            vision_precision = precision
        fixed_h, fixed_w = _fixed_image_dimensions(config)
        dynamic_resolution, min_pixels, opt_pixels, max_pixels = _dynamic_vision_profile(
            model_dir, config
        )
        config.raw["_qwen3_vl_moe_dynamic_vision_profile"] = {
            "enabled": dynamic_resolution,
            "min_pixels": min_pixels,
            "opt_pixels": opt_pixels,
            "max_pixels": max_pixels,
        }

        if _is_qwen3_vl(config):
            from .qwen3_vl_moe_vision_builder import build_qwen3_vl_vision_engine

            return build_qwen3_vl_vision_engine(
                vision_config,
                vision_weights,
                fixed_image_size=fixed_h,
                dynamic_image_resolution=dynamic_resolution,
                min_image_pixels=min_pixels,
                opt_image_pixels=opt_pixels,
                max_image_pixels=max_pixels,
                precision=vision_precision,
                fp32_layers=vision_fp32_layers,
                verbose=verbose,
            )
        else:
            from .qwen3_vl_moe_vision_builder import build_qwen3_vl_moe_vision_engine

            return build_qwen3_vl_moe_vision_engine(
                vision_config,
                vision_weights,
                fixed_image_size=_DEFAULT_FIXED_IMAGE_SIZE,
                fixed_image_height=fixed_h,
                fixed_image_width=fixed_w,
                dynamic_image_resolution=dynamic_resolution,
                min_image_pixels=min_pixels,
                opt_image_pixels=opt_pixels,
                max_image_pixels=max_pixels,
                precision=vision_precision,
                verbose=verbose,
            )

    def get_vl_config(self, config: ModelConfig) -> dict | None:
        vision_config = config.raw.get("vision_config")
        if vision_config is None:
            return None

        patch_size = vision_config.get("patch_size", 14)
        merge_size = vision_config.get("spatial_merge_size", 2)
        fixed_h, fixed_w = _fixed_image_dimensions(config)

        grid_h = fixed_h // patch_size
        grid_w = fixed_w // patch_size
        num_patches = grid_h * grid_w
        num_merged = num_patches // (merge_size * merge_size)
        profile = config.raw.get("_qwen3_vl_moe_dynamic_vision_profile", {})
        dynamic_resolution = bool(
            profile.get(
                "enabled",
                _vision_build_options(config).get(
                    "dynamic_resolution",
                    not any(
                        key in _vision_build_options(config)
                        for key in ("image_height", "image_width")
                    ),
                ),
            )
        )

        if dynamic_resolution:
            preproc = (
                "qwen3_smart_resize_patchify"
                if _is_qwen3_vl(config)
                else "qwen_smart_resize_patchify"
            )
        else:
            # Rectangular buckets preserve the source aspect ratio before
            # applying Qwen's required merge-group pixel ordering.
            preproc = "aspect_preserve_merge_group_chw" if fixed_h != fixed_w else "merge_group_chw"

        if _is_qwen3_vl(config):
            # Qwen3-VL's checkpoint chat template has no default system turn.
            # Keep the image placeholder before user text exactly as rendered
            # by AutoProcessor so visual positions and text tokens agree.
            prompt_template = (
                "<|im_start|>user\n"
                "<|vision_start|>{image_pads}<|vision_end|>{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:
            # Qwen2.5-VL includes the default system turn, then places the
            # image placeholder before the user text.
            prompt_template = (
                "<|im_start|>system\n"
                "You are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n"
                "<|vision_start|>{image_pads}<|vision_end|>{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        vl_cfg = {
            "image_token_id": 151655,
            "fixed_image_size": _DEFAULT_FIXED_IMAGE_SIZE,
            "fixed_image_height": fixed_h,
            "fixed_image_width": fixed_w,
            "patch_size": patch_size,
            "merge_size": merge_size,
            "temporal_patch_size": 2,
            "num_image_pad_tokens": 0 if dynamic_resolution else num_merged,
            "dynamic_image_resolution": dynamic_resolution,
            "vision_output_dim": config.hidden_size,
            "preprocessor_type": preproc,
            "image_mean": (
                [0.5, 0.5, 0.5] if _is_qwen3_vl(config) else [0.48145466, 0.4578275, 0.40821073]
            ),
            "image_std": (
                [0.5, 0.5, 0.5] if _is_qwen3_vl(config) else [0.26862954, 0.26130258, 0.27577711]
            ),
            "interpolation": "bicubic",
            "vl_prompt_template": prompt_template,
            "image_token_str": "<|image_pad|>",
        }

        if dynamic_resolution:
            options = _vision_build_options(config)
            vl_cfg.update(
                {
                    "min_pixels": int(
                        profile.get(
                            "min_pixels",
                            options.get("min_pixels") or (65536 if _is_qwen3_vl(config) else 3136),
                        )
                    ),
                    "max_pixels": int(
                        profile.get(
                            "max_pixels", options.get("max_pixels") or _DEFAULT_FIXED_IMAGE_SIZE**2
                        )
                    ),
                    "vision_embed_dim": int(
                        vision_config.get("embed_dim", vision_config.get("hidden_size", 1280))
                    ),
                    "vision_num_heads": int(
                        vision_config.get("num_heads", vision_config.get("num_attention_heads", 16))
                    ),
                    "vision_window_size": int(vision_config.get("window_size", 112)),
                    "vision_rope_theta": float(vision_config.get("rope_theta", 10000.0)),
                }
            )

        if dynamic_resolution and _is_qwen3_vl(config):
            position_count = int(vision_config.get("num_position_embeddings", 2304))
            position_side = math.isqrt(position_count)
            if position_side * position_side != position_count:
                raise ValueError("Qwen3-VL learned position table must have a square grid")
            vl_cfg["vision_position_grid_size"] = position_side

        if _is_qwen3_vl(config):
            ds_indexes = vision_config.get("deepstack_visual_indexes", [])
            vl_cfg["deepstack_num_levels"] = len(ds_indexes)

        return vl_cfg


def load_weights(model_dir, config, precision):
    """Read the checkpoint's packed expert layout without another family's mapper."""
    readers = _open_safetensors(Path(model_dir))
    storage = ml_dtypes.bfloat16 if precision == "bf16" else np.float32
    weights = WeightDict()
    text = config.raw["text_config"]
    hidden, experts = config.hidden_size, int(text["num_experts"])
    intermediate = int(text["moe_intermediate_size"])

    def load(name):
        return _load_tensor(readers, name)

    def stage(value):
        result = np.ascontiguousarray(value, dtype=storage)
        if not np.isfinite(result).all():
            raise ValueError("Qwen3-VL-MoE weight staging produced nonfinite values")
        return result

    weights["embedding"] = stage(load("model.language_model.embed_tokens.weight"))
    for i in range(config.num_hidden_layers):
        hf = f"model.language_model.layers.{i}"
        p = f"layer.{i}"
        for source, target in (
            ("input_layernorm", "input_norm"),
            ("post_attention_layernorm", "post_attn_norm"),
        ):
            weights[f"{p}.{target}"] = load(f"{hf}.{source}.weight").astype(np.float32)
        for source, target in (
            ("q_proj", "w_q"),
            ("k_proj", "w_k"),
            ("v_proj", "w_v"),
            ("o_proj", "w_o"),
        ):
            weights[f"{p}.{target}"] = stage(load(f"{hf}.self_attn.{source}.weight").T)
        for name, count in (
            ("q_norm", config.num_attention_heads),
            ("k_norm", config.num_key_value_heads),
        ):
            norm = load(f"{hf}.self_attn.{name}.weight").astype(np.float32)
            weights[f"{p}.{name}"] = np.tile(norm, count)
        weights[f"{p}.router"] = stage(load(f"{hf}.mlp.gate.weight").T)
        gate_up = load(f"{hf}.mlp.experts.gate_up_proj")
        if gate_up.shape != (experts, hidden, 2 * intermediate):
            raise ValueError(f"Invalid packed gate/up shape at layer {i}: {gate_up.shape}")
        weights[f"{p}.experts.w_gate"] = stage(gate_up[:, :, :intermediate])
        weights[f"{p}.experts.w_up"] = stage(gate_up[:, :, intermediate:])
        del gate_up
        down = load(f"{hf}.mlp.experts.down_proj")
        if down.shape != (experts, intermediate, hidden):
            raise ValueError(f"Invalid packed down shape at layer {i}: {down.shape}")
        weights[f"{p}.experts.w_down"] = stage(down)
    weights["final_norm"] = load("model.language_model.norm.weight").astype(np.float32)
    weights["w_out"] = stage(load("lm_head.weight").T)
    weights["_attention_size"] = config.num_attention_heads * config.head_dim
    weights["_kv_attention_size"] = config.num_key_value_heads * config.head_dim
    weights["_mlp_size"] = config.intermediate_size
    return weights


def build(request, writer):
    """Build one native, single-GPU Qwen3-VL MoE bundle."""
    if request.task != "vision_language_generation" or request.backend != "trt":
        raise ValueError("qwen3_vl_moe requires vision_language_generation with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("qwen3_vl_moe does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.graph_transform is not None
    ):
        raise NotImplementedError("qwen3_vl_moe supports one image on one GPU without quantization")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("qwen3_vl_moe does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if precision not in ("bf16", "fp32"):
        raise ValueError("qwen3_vl_moe precision must be bf16 or fp32")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if config.model_type != "qwen3_vl_moe" or config.raw.get("architectures") != [
        "Qwen3VLMoeForConditionalGeneration"
    ]:
        raise ValueError("qwen3_vl_moe requires Qwen3VLMoeForConditionalGeneration")
    if (
        not config.raw["text_config"].get("norm_topk_prob")
        or config.raw["text_config"].get("decoder_sparse_step") != 1
        or config.raw["text_config"].get("mlp_only_layers")
        or not _is_qwen3_vl(config)
        or not get_rope_scaling(config.raw).get("mrope_section")
    ):
        raise ValueError("qwen3_vl_moe requires pure routed experts and DeepStack vision")
    max_length = int(request.max_sequence_length or 512)
    if max_length <= 0 or max_length > config.max_position_embeddings:
        raise ValueError("qwen3_vl_moe sequence capacity exceeds the position contract")
    config.raw["_model_dir"] = str(model_dir)
    weights = load_weights(model_dir, config, precision)
    writer.set_header(family="qwen3_vl_moe", task=request.task, backend=request.backend)
    levels = len(config.raw["vision_config"]["deepstack_visual_indexes"])
    # The decode engine gathers each row's experts; the prefill engine runs
    # every expert on a chunk of rows. Both bind the same device copy of the
    # expert stacks, which the bundle stores once beside the two plans.
    for name, role in (("engine.plan", "decode"), ("prefill.plan", "prefill")):
        writer.add_bytes(
            name,
            _build_qwen3_vl_decoder(
                config,
                weights,
                max_length,
                deepstack_num_levels=levels,
                precision=precision,
                verbose=request.verbose,
                engine_role=role,
            ),
        )
    _write_expert_sections(writer, weights, config.num_hidden_layers)
    del weights
    vision_contract = _VisionContract()
    vision = vision_contract.build_vision_engine(
        str(model_dir), config, {}, precision=precision, verbose=request.verbose
    )
    writer.add_bytes("vision.plan", vision)
    vl = vision_contract.get_vl_config(config)
    runtime = {
        "tensor_parallel_size": 1,
        "num_layers": config.num_hidden_layers,
        "max_cache_length": max_length,
        "vocab_size": config.vocab_size,
        **_generation_token_contract(model_dir, config.vocab_size),
        **vl,
        "prefill_max_length": min(PREFILL_ROWS, max_length),
        "expert_weights": {
            "section_pattern": "experts_{i}.bin",
            "input_patterns": [expert_input_name(stem, "{i}") for stem in EXPERT_STACKS],
        },
        "io_map": {
            "cache_k_pattern": "cache_k_{i}",
            "cache_v_pattern": "cache_v_{i}",
            "present_k_pattern": "present_k_{i}",
            "present_v_pattern": "present_v_{i}",
        },
        **_tokenizer_runtime_contract(model_dir),
    }
    writer.add_json("runtime.json", runtime)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ):
        path = model_dir / name
        if path.is_file():
            writer.add_bytes(name, path.read_bytes())
