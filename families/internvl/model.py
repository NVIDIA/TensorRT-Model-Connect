# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""InternVL3 family plugin — vision-language model.

InternVL3-8B-hf architecture:
  - Vision: InternViT-300M-448px (ViT with learned positions, GELU FFN,
    LayerNorm, layer scaling, absolute position embeddings)
  - Projector: LayerNorm + 2-layer MLP (linear_1 + GELU + linear_2)
    with pixel-shuffle downsampling (downsample_ratio=0.5)
  - Text: Qwen2 backbone (standard decoder with RoPE, RMSNorm, SwiGLU, Q/K/V biases)

Detection: model_type == "internvl"
Weight prefix: vision_tower.*, multi_modal_projector.*, language_model.*
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING


import numpy as np

from .config import ModelConfig
from .torch_checkpoint import _open_torch_checkpoint
from .checkpoint_mapper import (
    WeightDict,
    is_group128_awq,
    _open_safetensors,
    _load_tensor,
    _load_projection,
    _has_tensor,
    _transpose_2d,
)
from . import graph_ops
from .parallel import ParallelConfig, normalize_parallel_config
from .default_decoder import build_standard_decoder_engine
from .quantization import calibrate_internvl, is_prepared_modelopt, load_prepared_fp8

if TYPE_CHECKING:
    pass

_DEFAULT_FIXED_IMAGE_SIZE = 448
# GotOcr2ImageProcessor defaults, used when preprocessor_config.json omits them.
_PROCESSOR_MIN_PATCHES = 1
_PROCESSOR_MAX_PATCHES = 12


def _image_tiling(model_dir: str | None) -> dict[str, object]:
    """InternVLProcessor's crop_to_patches contract for one image.

    The processor always tiles (its images_kwargs default crop_to_patches to
    True) into min_patches..max_patches tiles plus a thumbnail.
    """
    processor: dict = {}
    if model_dir is not None:
        path = Path(model_dir) / "preprocessor_config.json"
        if path.is_file():
            processor = json.loads(path.read_text())
    minimum = processor.get("min_patches", _PROCESSOR_MIN_PATCHES)
    maximum = processor.get("max_patches", _PROCESSOR_MAX_PATCHES)
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum <= 12:
        raise ValueError("InternVL requires a processor grid of 1 to 12 tiles")
    return {
        "preprocessor_type": "dynamic_tiles_chw",
        "min_image_tiles": minimum,
        "max_image_tiles": maximum,
        "use_thumbnail": True,
    }


if TYPE_CHECKING:
    from .build_request import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _InternVLModel:
    embed_input = True

    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
        *,
        quant_ctx=None,
    ) -> WeightDict:
        """Load text decoder weights (Qwen2 pattern).

        InternVL3-8B-hf stores text decoder weights under model.language_model.*
        prefix. Falls back to standard model.layers.* if not found. Projections
        owned by ``quant_ctx`` are not loaded: the engine consumes the FP8 bytes the
        context quantized itself, so the decoder keeps a shape-only placeholder.
        """
        return _load_internvl_text_weights(model_dir, config, quant_ctx=quant_ctx)

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        precision: str = "fp32",
        quant_ctx=None,
        verbose: bool = False,
        debug_layer_outputs: bool = False,
        parallel_config=None,
    ) -> bytes:
        """Build text decoder engine (Qwen2 architecture with embed_input for VL)."""
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            parallel.validate()
            if debug_layer_outputs:
                raise ValueError(
                    "InternVL tensor-parallel builds do not support debug layer outputs"
                )
            from .tp_builder import build_dual_profile_tp_decoder_engine

            return build_dual_profile_tp_decoder_engine(
                config,
                weights,
                max_cache_length,
                precision=precision,
                quant_ctx=quant_ctx,
                norm_type="rmsnorm",
                mlp_type="swiglu",
                position_type="rope",
                activation="silu",
                embed_input=True,
                verbose=verbose,
                parallel_config=parallel,
            )

        return build_standard_decoder_engine(
            config,
            weights,
            max_cache_length,
            precision=precision,
            verbose=verbose,
            quant_ctx=quant_ctx,
            embed_input=True,
            debug_layer_outputs=debug_layer_outputs,
        )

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

        vision_weights = _load_vision_and_projector_weights(model_dir, config)

        from .internvit_vision_builder import build_internvit_vision_engine

        return build_internvit_vision_engine(
            config.raw,
            vision_config,
            vision_weights,
            fixed_image_size=_DEFAULT_FIXED_IMAGE_SIZE,
            precision=precision,
            verbose=verbose,
        )

    def get_vl_config(self, config: ModelConfig) -> dict | None:
        vision_config = config.raw.get("vision_config")
        if vision_config is None:
            return None

        patch_size_raw = vision_config.get("patch_size", 14)
        patch_size = (
            patch_size_raw[0] if isinstance(patch_size_raw, (list, tuple)) else patch_size_raw
        )
        fixed_image_size = _DEFAULT_FIXED_IMAGE_SIZE
        downsample_ratio = config.raw.get("downsample_ratio", 0.5)

        grid_h = fixed_image_size // patch_size
        grid_w = fixed_image_size // patch_size
        num_patches = grid_h * grid_w

        # Pixel-shuffle downsampling reduces token count
        scale = int(1.0 / downsample_ratio)
        num_output_tokens = num_patches // (scale * scale)

        image_token_id = config.raw.get("image_token_id", 151667)
        image_seq_length = config.raw.get("image_seq_length", num_output_tokens)

        return {
            "image_token_id": image_token_id,
            "fixed_image_size": fixed_image_size,
            "patch_size": patch_size,
            "merge_size": 2,
            "temporal_patch_size": 1,
            "num_image_pad_tokens": image_seq_length,
            "vision_output_dim": config.hidden_size,
            "preprocessor_type": "simple_chw",
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225],
            "interpolation": "bicubic",
            # As AutoProcessor renders the checkpoint's chat template: no
            # default system turn, and the image tokens framed by <img></img>.
            "vl_prompt_template": (
                "<|im_start|>user\n"
                "<img>{image_pads}</img>\n"
                "{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            "image_token_str": "<IMG_CONTEXT>",
            # InternVLProcessor always tiles; this replaces the single-tile
            # preprocessor_type above.
            **_image_tiling(config.raw.get("_model_dir")),
        }

    def get_bundle_config_overrides(self, config: ModelConfig) -> dict[str, int]:
        """Expose InternVL's nested text decoder contract at bundle scope."""
        return {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "bos_token_id": config.bos_token_id,
        }


# ---------------------------------------------------------------------------
# Text decoder weight loading
# ---------------------------------------------------------------------------


def _open_checkpoint(model_dir: Path):
    """Select the published disk layout; reader failures never change format."""
    layouts = (
        (
            (
                "model.safetensors",
                "model.safetensors.index.json",
                "diffusion_pytorch_model.safetensors",
                "diffusion_pytorch_model.safetensors.index.json",
            ),
            _open_safetensors,
        ),
        (("pytorch_model.bin", "pytorch_model.bin.index.json"), _open_torch_checkpoint),
    )
    for filenames, reader in layouts:
        if any((model_dir / filename).is_file() for filename in filenames):
            return reader(model_dir)
    raise FileNotFoundError(f"No supported InternVL checkpoint layout in {model_dir}")


def _load_internvl_text_weights(
    model_dir: str,
    config: ModelConfig,
    *,
    quant_ctx=None,
) -> WeightDict:
    """Load InternVL3 text decoder weights.

    InternVL3-8B-hf uses model.language_model.model.layers.{i}.* prefix.
    Falls back to model.layers.{i}.* if language_model prefix not found.
    The text decoder is standard Qwen2 architecture.
    """
    from pathlib import Path

    model_dir_path = Path(model_dir)
    readers = _open_checkpoint(model_dir_path)
    text_config = config.raw.get("text_config") or config.raw.get("llm_config") or config.raw
    quantization = text_config.get("quantization_config")

    hidden = config.hidden_size
    vocab = config.vocab_size
    num_layers = config.num_hidden_layers
    weights = WeightDict()

    # Detect prefix: try language_model.model first
    embed_key = "language_model.model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "model.language_model.model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "model.language_model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "model.embed_tokens.weight"

    embedding = _load_tensor(readers, embed_key)
    assert embedding.shape == (vocab, hidden), (
        f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
    )
    weights["embedding"] = embedding.astype(np.float32)

    # Determine layer prefix
    test_key = "language_model.model.layers.0.input_layernorm.weight"
    if _has_tensor(readers, test_key):
        layer_prefix = "language_model.model.layers"
    elif _has_tensor(readers, "model.language_model.model.layers.0.input_layernorm.weight"):
        layer_prefix = "model.language_model.model.layers"
    elif _has_tensor(readers, "model.language_model.layers.0.input_layernorm.weight"):
        layer_prefix = "model.language_model.layers"
    elif _has_tensor(readers, "model.layers.0.input_layernorm.weight"):
        layer_prefix = "model.layers"
    else:
        raise RuntimeError("Cannot find text decoder layer weights")

    attention_size = 0
    kv_attention_size = 0
    mlp_size = 0

    def _projection(prefix: str, hf_prefix: str, engine_key: str, hf_stem: str) -> np.ndarray:
        """One projection as [in, out], or a shape-only placeholder when it is quantized."""
        name = f"{prefix}.{engine_key}"
        if quant_ctx is not None and quant_ctx.should_quantize(name):
            w = quant_ctx.scales[name].weight
            return np.broadcast_to(np.zeros((), dtype=np.float32), (w.in_features, w.out_features))
        raw = _load_projection(readers, f"{hf_prefix}.{hf_stem}", quantization)
        return _transpose_2d(raw, hf_stem.rsplit(".", 1)[-1])

    for layer_idx in range(num_layers):
        prefix = f"layer.{layer_idx}"
        hf_prefix = f"{layer_prefix}.{layer_idx}"

        # Norms
        input_norm = _load_tensor(readers, f"{hf_prefix}.input_layernorm.weight")
        post_norm = _load_tensor(readers, f"{hf_prefix}.post_attention_layernorm.weight")
        weights[f"{prefix}.input_norm"] = input_norm.astype(np.float32)
        weights[f"{prefix}.post_attn_norm"] = post_norm.astype(np.float32)

        # Q/K/V/O projections
        q_t = _projection(prefix, hf_prefix, "w_q", "self_attn.q_proj")
        k_t = _projection(prefix, hf_prefix, "w_k", "self_attn.k_proj")
        v_t = _projection(prefix, hf_prefix, "w_v", "self_attn.v_proj")
        o_t = _projection(prefix, hf_prefix, "w_o", "self_attn.o_proj")

        if attention_size == 0:
            attention_size = q_t.shape[1]
        if kv_attention_size == 0:
            kv_attention_size = k_t.shape[1]

        weights[f"{prefix}.w_q"] = q_t
        weights[f"{prefix}.w_k"] = k_t
        weights[f"{prefix}.w_v"] = v_t
        weights[f"{prefix}.w_o"] = o_t

        # Optional QKV biases (Qwen2 has q/k biases)
        for proj_name, weight_key in [
            ("q_bias", "self_attn.q_proj.bias"),
            ("k_bias", "self_attn.k_proj.bias"),
            ("v_bias", "self_attn.v_proj.bias"),
        ]:
            full_key = f"{hf_prefix}.{weight_key}"
            if _has_tensor(readers, full_key):
                raw = _load_tensor(readers, full_key).astype(np.float32)
                weights[f"{prefix}.{proj_name}"] = raw

        # InternVL3.5 uses Qwen3 per-head Q/K RMSNorm before rotary embedding.
        for name in ("q_norm", "k_norm"):
            key = f"{hf_prefix}.self_attn.{name}.weight"
            if _has_tensor(readers, key):
                weights[f"{prefix}.{name}"] = _load_tensor(readers, key)

        # SwiGLU MLP
        gate_t = _projection(prefix, hf_prefix, "w_gate", "mlp.gate_proj")
        up_t = _projection(prefix, hf_prefix, "w_up", "mlp.up_proj")
        down_t = _projection(prefix, hf_prefix, "w_down", "mlp.down_proj")

        if mlp_size == 0:
            mlp_size = gate_t.shape[1]

        weights[f"{prefix}.w_gate"] = gate_t
        weights[f"{prefix}.w_up"] = up_t
        weights[f"{prefix}.w_down"] = down_t

    # Final norm
    final_norm_key = f"{layer_prefix.rsplit('.layers', 1)[0]}.norm.weight"
    alt_final_norm_key = "language_model.model.norm.weight"
    if _has_tensor(readers, final_norm_key):
        weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)
    elif _has_tensor(readers, alt_final_norm_key):
        weights["final_norm"] = _load_tensor(readers, alt_final_norm_key).astype(np.float32)
    elif _has_tensor(readers, "model.norm.weight"):
        weights["final_norm"] = _load_tensor(readers, "model.norm.weight").astype(np.float32)
    else:
        weights["final_norm"] = np.ones(hidden, dtype=np.float32)

    # LM head
    lm_head_key = "language_model.lm_head.weight"
    if not _has_tensor(readers, lm_head_key):
        lm_head_key = "lm_head.weight"
    if _has_tensor(readers, lm_head_key):
        weights["w_out"] = _transpose_2d(_load_tensor(readers, lm_head_key), "lm_head")
    else:
        weights["w_out"] = _transpose_2d(embedding.copy(), "embedding_tied")

    weights["_attention_size"] = attention_size
    weights["_kv_attention_size"] = kv_attention_size
    weights["_mlp_size"] = mlp_size

    return weights


# ---------------------------------------------------------------------------
# Vision + projector weight loading
# ---------------------------------------------------------------------------


def _load_vision_and_projector_weights(
    model_dir: str,
    config: ModelConfig,
) -> WeightDict:
    """Load vision encoder + MLP projector weights."""
    from pathlib import Path

    model_dir_path = Path(model_dir)
    readers = _open_checkpoint(model_dir_path)

    weights = WeightDict()
    for reader in readers:
        for source_key in reader.keys():
            key = source_key.removeprefix("model.")
            if (
                key.startswith("vision_tower.")
                or key.startswith("multi_modal_projector.")
                or key.startswith("visual.")
                or key.startswith("mlp1.")
                or key.startswith("vision_model.")
            ):
                weights[_native_vision_key(key)] = _load_tensor(readers, source_key)

    return weights


def _native_vision_key(key: str) -> str:
    """Map original InternVL checkpoints to this family's existing ViT graph."""
    embeddings = {
        "vision_model.embeddings.class_embedding": "vision_tower.embeddings.cls_token",
        "vision_model.embeddings.position_embedding": "vision_tower.embeddings.position_embeddings",
    }
    if key in embeddings:
        return embeddings[key]
    if key.startswith("vision_model.embeddings.patch_embedding."):
        return key.replace(
            "vision_model.embeddings.patch_embedding.",
            "vision_tower.embeddings.patch_embeddings.projection.",
            1,
        )
    if key.startswith("vision_model.encoder.layers."):
        return (
            key.replace("vision_model.encoder.layers.", "vision_tower.encoder.layer.", 1)
            .replace(".norm1.", ".layernorm_before.")
            .replace(".norm2.", ".layernorm_after.")
            .replace(".ls1", ".lambda_1")
            .replace(".ls2", ".lambda_2")
        )
    # Original mlp1 is LayerNorm -> Linear -> GELU -> Linear, not Linear -> LN.
    for source, target in (
        ("mlp1.0.", "layer_norm."),
        ("mlp1.1.", "linear_1."),
        ("mlp1.3.", "linear_2."),
    ):
        if key.startswith(source):
            return key.replace(source, f"multi_modal_projector.{target}", 1)
    return key


def _sequence_length(task: str, requested: int | None, maximum: int, parallel: bool) -> int:
    if requested is None:
        if task == "text_continuation":
            return min(256, maximum)
        return min(384 if parallel else 4096, maximum)
    if not 1 <= requested <= maximum:
        raise ValueError("InternVL sequence length must fit the checkpoint context")
    return int(requested)


def _tokenizer_runtime_contract(
    model_dir: Path, *, image_profile: tuple[dict, int] | None = None
) -> dict[str, object]:
    """Resolve this family's exact native-tokenizer framing."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=False,
        local_files_only=True,
        use_fast=True,
    )
    if image_profile is not None:
        vl, capacity = image_profile
        tiles = vl["min_image_tiles"] if vl["preprocessor_type"] == "dynamic_tiles_chw" else 1
        views = tiles + int(tiles > 1 and vl["use_thumbnail"])
        pads = vl["num_image_pad_tokens"] * views
        if not 0 < pads < capacity or pads > (256 * 1024) // len(vl["image_token_str"]):
            raise ValueError("InternVL context must fit the minimum image grid")
        frame = vl["vl_prompt_template"].format(
            image_pads=vl["image_token_str"] * pads, prompt=""
        )
        ids = tokenizer.encode(frame)
        if ids.count(vl["image_token_id"]) != pads or len(ids) >= capacity:
            raise ValueError("InternVL context must fit the framed image and a generated token")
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
        # Raw InternVL decoder configs can retain the base-model end-of-text
        # token, while the instruction tokenizer stops at end-of-turn.
        "id_eos": int(tokenizer.eos_token_id),
    }


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Select complete-network offload or preserve the native InternVL builder."""
    from .build_request import coerce_request

    request = coerce_request(request)
    if request.mtp_seq_len is not None:
        raise NotImplementedError("InternVL does not support MTP speculative decoding")
    from .edge_llm.dispatch import build as dispatch_build

    def _build_native(request: "BuildRequest", writer: "BundleWriter") -> None:
        """Build one InternVL vision-language bundle."""
        if request.dynamic_kv_cache:
            raise NotImplementedError("internvl does not support dynamic_kv_cache")

        if request.image_height is not None:
            raise NotImplementedError("internvl does not support image_height")

        if request.image_width is not None:
            raise NotImplementedError("internvl does not support image_width")

        if request.video_num_frames is not None:
            raise NotImplementedError("internvl does not support video_num_frames")

        if request.max_batch_size != 1:
            raise NotImplementedError("internvl does not support max_batch_size")

        if request.context_parallel_size != 1:
            raise ValueError("this family does not support context parallelism")

        if request.task not in {"images_text_to_text", "text_continuation", "vision_language_generation"}:
            raise ValueError("InternVL requires its image/text or text continuation task")
        if request.quantization not in {None, "none", "fp8", "int4_awq"}:
            raise NotImplementedError(
                f"InternVL does not support quantization={request.quantization!r}"
            )
        model_dir = Path(request.model_dir)
        config = ModelConfig.from_dir(model_dir)
        text = config.raw.get("text_config") or config.raw.get("llm_config") or config.raw
        awq = is_group128_awq(text.get("quantization_config"))
        if request.quantization == "int4_awq" and not awq:
            raise ValueError("int4_awq requires a group128 GEMM AWQ decoder checkpoint")
        if awq and request.quantization not in {None, "int4_awq"}:
            raise ValueError(f"Cannot run group128 AWQ weights as {request.quantization}")
        prepared = is_prepared_modelopt(config.raw)
        if prepared and request.quantization == "none":
            raise ValueError("Cannot run prepared ModelOpt weights as an unquantized checkpoint")
        quantized = prepared or request.quantization == "fp8"
        if quantized and str(request.precision).lower() != "fp16":
            raise NotImplementedError("internvl fp8 quantization requires precision fp16")
        if quantized and int(request.tensor_parallel_size) != 1:
            raise NotImplementedError(
                "internvl fp8 quantization does not support tensor parallelism"
            )
        if str(config.model_type).lower() not in {"internvl_chat", "internvl3", "internvl"}:
            raise ValueError(f"InternVL does not support model_type={config.model_type!r}")
        precision = str(request.precision).lower()
        parallel = ParallelConfig(tp_size=int(request.tensor_parallel_size))
        parallel.validate()
        max_length = _sequence_length(
            request.task, request.max_sequence_length, config.max_position_embeddings, parallel.enabled
        )
        config.raw["_model_dir"] = str(model_dir)
        model = _InternVLModel()
        model_vl = model.get_vl_config(config) or {}
        if parallel.enabled:
            # The tensor-parallel profile processes one tile.
            model_vl.update({"preprocessor_type": "simple_chw", "max_image_tiles": 1})
        if request.task == "images_text_to_text":
            tokenizer_contract = _tokenizer_runtime_contract(
                model_dir, image_profile=(model_vl, max_length)
            )
        else:
            tokenizer_contract = _tokenizer_runtime_contract(model_dir)
        quant_ctx = None
        if prepared:
            quant_ctx = load_prepared_fp8(model_dir, graph_ops, config)
        elif quantized:
            quant_ctx = calibrate_internvl(model_dir, graph_ops, "fp8", config)
        weights = model.load_weights(str(model_dir), config, quant_ctx=quant_ctx)
        writer.set_header(family="internvl", task=request.task, backend=request.backend)
        if parallel.enabled:
            for rank in range(parallel.tp_size):
                writer.add_bytes(
                    f"engine.rank{rank}.plan",
                    model.build_engine(
                        config,
                        weights,
                        max_length,
                        precision=precision,
                        quant_ctx=quant_ctx,
                        verbose=request.verbose,
                        parallel_config=parallel.for_rank(rank),
                    ),
                )
        else:
            # Both contexts share one engine's weights. Separate serialized
            # prefill/decode engines unnecessarily duplicate decoder residency.
            config.raw["_decoder_engine_role"] = "dual_profile"
            # Attend over the valid cache rows only (runtime.json kv_attention_window).
            config.raw["_valid_prefix_attention"] = True
            # Tune the prefill profile for image prompts (256 tokens per tile),
            # not for 64-token text prompts.
            config.raw["_opt_prefill_length"] = min(2048, max_length)
            decode = model.build_engine(
                config,
                weights,
                max_length,
                precision=precision,
                quant_ctx=quant_ctx,
                verbose=request.verbose,
                parallel_config=parallel,
            )
            config.raw.pop("_decoder_engine_role", None)
            config.raw.pop("_valid_prefix_attention", None)
            config.raw.pop("_opt_prefill_length", None)
            writer.add_bytes("engine.plan", decode)
            del decode
        vision = model.build_vision_engine(
            str(model_dir), config, weights, precision=precision, verbose=request.verbose
        )
        if vision is None:
            raise RuntimeError("InternVL vision build returned no engine")
        writer.add_bytes("vision.plan", vision)
        del vision
        vl = model_vl
        runtime = {
            "tensor_parallel_size": parallel.tp_size,
            "decoder_engine_layout": "dual_profile",
            "kv_attention_window": "full" if parallel.enabled else "valid_prefix",
            "num_layers": config.num_hidden_layers,
            "max_cache_length": max_length,
            "vocab_size": config.vocab_size,
            "id_bos": config.bos_token_id,
            "id_eos": config.eos_token_id,
            "image_token_id": int(vl.get("image_token_id", -1)),
            "vision_output_dim": int(vl.get("vision_output_dim", config.hidden_size)),
            "prefill_max_length": int(vl.get("prefill_max_length", max_length)),
            "io_map": {
                "cache_k_pattern": "cache_k_{i}",
                "cache_v_pattern": "cache_v_{i}",
                "present_k_pattern": "present_k_{i}",
                "present_v_pattern": "present_v_{i}",
            },
        }
        runtime.update(vl)
        runtime.update(tokenizer_contract)
        writer.add_json("runtime.json", runtime)
        for filename in (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer.model",
        ):
            path = model_dir / filename
            if path.is_file():
                writer.add_bytes(filename, path.read_bytes())

    dispatch_build(request, writer, _build_native)
