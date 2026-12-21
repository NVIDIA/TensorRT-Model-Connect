# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a SigLIP 2 NaFlex bundle.

The bundle carries **two** engines, because SigLIP 2 is two towers that meet only at a
dot product: embedding an image runs the vision engine, embedding a text runs the text
engine, and scoring a pair runs both.

The vision engine takes one image's patches with the patch count dynamic up to the
processor's budget, plus the taps that resample the position table to the image's
grid; the runtime owns the NaFlex resize, the patch cut and those taps. Neither engine
normalises its output or applies the scale and bias: the runtime owns the L2
normalisation, ``exp(logit_scale)`` and ``logit_bias``, so that what comes out of an
engine stays comparable with what the reference returns.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import config as config_module, text_builder, vision_builder
from .quantization import calibrate_siglip2

_SUPPORTED_TASKS = ("image_to_embedding", "text_to_embedding", "text_image_to_relevance")
_SENTENCE_PIECE_SPACE = "▁"


def _open_checkpoint(model_dir: Path) -> dict:
    """Load the safetensors checkpoint this family publishes."""
    try:
        from safetensors.numpy import load_file
    except ImportError as error:
        raise RuntimeError("This family requires safetensors in the build environment") from error

    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Required safetensors checkpoint is missing: {path}")
    return dict(load_file(str(path)))


def _require_weights(weights: dict) -> None:
    required = (
        "logit_scale",
        "logit_bias",
        "text_model.embeddings.token_embedding.weight",
        "text_model.embeddings.position_embedding.weight",
        "text_model.final_layer_norm.weight",
        "text_model.head.weight",
        "vision_model.embeddings.patch_embedding.weight",
        "vision_model.embeddings.patch_embedding.bias",
        "vision_model.embeddings.position_embedding.weight",
        "vision_model.post_layernorm.weight",
        "vision_model.head.probe",
        "vision_model.head.attention.in_proj_weight",
        "vision_model.head.attention.in_proj_bias",
    )
    missing = [key for key in required if key not in weights]
    if missing:
        raise KeyError("siglip2 checkpoint is missing expected tensors: " + ", ".join(missing))
    for key, value in weights.items():
        if np.asarray(value).dtype != np.float32:
            raise NotImplementedError(
                f"siglip2 is qualified for the float32 checkpoint; {key} is {value.dtype}")


_ADDED_TOKEN_OPTIONS = ("single_word", "lstrip", "rstrip", "normalized")


def _added_tokens(tokenizer: dict) -> list[dict]:
    """Return the added tokens, each checked the way the runtime checks it on load.

    The runtime matches an added token as it is, anywhere in the raw text, and gives it
    the record's id. The reference does the same only for a token without matching
    options, and gives a token that is in the vocabulary the vocabulary's id.
    """
    entries = tokenizer.get("added_tokens", [])
    if not isinstance(entries, list):
        raise ValueError("siglip2 tokenizer added_tokens must be a list")
    vocab = tokenizer["model"]["vocab"]
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("content"), str):
            raise ValueError(f"siglip2 added token has no string content: {entry!r}")
        content, token_id = entry["content"], entry.get("id")
        if type(token_id) is not int or not 0 <= token_id <= 2**31 - 1:
            raise ValueError(f"siglip2 added token {content!r} has no valid id")
        for flag in (*_ADDED_TOKEN_OPTIONS, "special"):
            if type(entry.get(flag)) is not bool:
                raise ValueError(f"siglip2 added token {content!r} has no boolean {flag}")
        options = [flag for flag in _ADDED_TOKEN_OPTIONS if entry[flag]]
        if options:
            raise NotImplementedError(
                f"siglip2 matches added tokens as they are; {content!r} sets {', '.join(options)}")
        if content not in vocab or type(vocab[content]) is not int or vocab[content] != token_id:
            raise NotImplementedError(
                f"siglip2 added token {content!r} is not the vocabulary entry with id {token_id}")
    return entries


def _check_bpe_options(model: dict) -> None:
    # The runtime merges the checkpoint's way: no dropout, no subword prefix or suffix, and
    # also a word that is a vocabulary entry goes through the merges.
    options = {key: model[key] for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
               if model.get(key) is not None}
    if model.get("ignore_merges", False) is not False:
        options["ignore_merges"] = model["ignore_merges"]
    if options:
        raise NotImplementedError(f"siglip2 does not reproduce the BPE options {options}")


def _check_vocabulary(vocab: dict) -> None:
    # The runtime keeps the vocabulary as ids 0..N-1 and encodes every space as U+2581.
    size = len(vocab)
    owners = {}
    for token, token_id in vocab.items():
        if type(token_id) is not int:
            raise ValueError(f"siglip2 vocabulary id of {token!r} is not an integer: {token_id!r}")
        if not 0 <= token_id < size:
            raise NotImplementedError(
                f"siglip2 vocabulary ids must be integers in [0, {size}); {token!r} has {token_id}")
        # The reference merges by ids and the runtime by tokens, so two tokens with one id
        # would merge differently.
        if token_id in owners:
            raise NotImplementedError(
                f"siglip2 vocabulary id {token_id} is given to more than one token: "
                f"{owners[token_id]!r} and {token!r}")
        owners[token_id] = token
    if _SENTENCE_PIECE_SPACE not in vocab:
        raise NotImplementedError("siglip2 vocabulary has no U+2581 space marker")


def _check_merges(model: dict) -> None:
    # Like the reference, a rule is one pair (two strings, or one string with one space) whose
    # operands and result are vocabulary entries; the reference refuses any other table.
    merges, vocab = model.get("merges"), model["vocab"]
    if not isinstance(merges, list):
        raise ValueError("siglip2 tokenizer model.merges must be a list")
    for index, merge in enumerate(merges):
        pair = merge.split(" ") if isinstance(merge, str) else merge
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(p, str) for p in pair)):
            raise ValueError(f"siglip2 tokenizer merge {index} is not one pair: {merge!r}")
        left, right = pair
        for part in pair:
            if part not in vocab:
                raise ValueError(
                    f"siglip2 tokenizer merge {left} {right}: {part} is not in the vocabulary")
        if left + right not in vocab:
            raise ValueError(f"siglip2 tokenizer merge {left} {right} makes {left + right}, "
                             "which is not in the vocabulary")


def _check_byte_fallback(vocab: dict) -> None:
    # The reference falls back to bytes all or nothing (the unknown token otherwise), and
    # the runtime has no unknown-token path: every byte that a character outside the
    # vocabulary can need must have its token. An ASCII byte needs none when its character
    # is a vocabulary entry itself (this checkpoint's tab).
    missing = [f"<0x{byte:02X}>" for byte in range(256)
               if f"<0x{byte:02X}>" not in vocab and not (byte < 0x80 and chr(byte) in vocab)]
    if missing:
        raise NotImplementedError(
            "siglip2 byte fallback needs a token for every byte; missing " + ", ".join(missing[:4]))


def _token_id(tokenizer: dict, token: str) -> int:
    for entry in tokenizer.get("added_tokens", []):
        if entry.get("content") == token:
            return entry["id"]
    vocab = tokenizer["model"]["vocab"]
    if token in vocab and type(vocab[token]) is int:
        return vocab[token]
    raise ValueError(f"siglip2 token {token!r} is not in the vocabulary")


def _named_token(config: dict, name: str) -> str:
    token = config.get(name)
    if isinstance(token, dict):
        token = token.get("content")
    if not token:
        raise ValueError(f"siglip2 tokenizer declares no {name}")
    return str(token)


def _read_tokenizer(model_dir: Path) -> bytes:
    path = model_dir / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing siglip2 tokenizer: {path}")
    return path.read_bytes()


def _tokenizer_contract(model_dir: Path, embedding_rows: int | None = None,
                        data: bytes | None = None) -> int:
    """Check the tokenizer is the one the runtime reproduces; return the pad id.

    The runtime tokenizer reproduces a SentencePiece-style BPE with byte fallback whose
    only normalisation is the space marker, with no pre-tokenizer, and whose template
    appends one end token. That is what this checkpoint ships and what the reference
    tokenizer runs: it does not lowercase (``do_lower_case`` in
    ``tokenizer_config.json`` is not applied by the reference), so neither does the
    runtime. The checkpoint's files also never need what the runtime leaves out: no BPE
    dropout, subword prefix or suffix, or skipped merges; vocabulary ids 0..N-1, each
    given once, with the U+2581 marker; the byte fallback never needs the unknown token,
    no added token sets a matching option or an id other than its vocabulary id, and the
    end token expands to its own id alone. Anything
    else is refused here rather than tokenised differently; the runtime checks the same
    on load. ``data`` is the ``tokenizer.json`` the caller has read and will package, so
    that the bundle carries the bytes that were checked.
    """
    tokenizer = json.loads((_read_tokenizer(model_dir) if data is None else data).decode("utf-8"))
    model = tokenizer.get("model", {})
    if model.get("type") != "BPE" or model.get("byte_fallback") is not True:
        raise NotImplementedError(
            "siglip2 is qualified for a byte-fallback BPE tokenizer, not "
            f"{model.get('type')!r}")
    if not isinstance(model.get("vocab"), dict):
        raise ValueError("siglip2 tokenizer model.vocab must be an object")
    expected_normalizer = {"type": "Replace", "pattern": {"String": " "},
                           "content": _SENTENCE_PIECE_SPACE}
    if tokenizer.get("normalizer") != expected_normalizer:
        raise NotImplementedError(
            "siglip2 is qualified for a tokenizer whose only normalizer replaces spaces "
            f"with U+2581, not {tokenizer.get('normalizer')!r}")
    if tokenizer.get("pre_tokenizer") is not None:
        raise NotImplementedError("siglip2 is qualified for a tokenizer without a pre-tokenizer")
    template = (tokenizer.get("post_processor") or {}).get("single") or []
    if (tokenizer.get("post_processor") or {}).get("type") != "TemplateProcessing" or not all(
            isinstance(item, dict) and len(item) == 1 for item in template) or [
            next(iter(item)) for item in template] != ["Sequence", "SpecialToken"]:
        # The runtime truncates a long prompt to the window by keeping its head and
        # re-appending the end token, which is what the reference's truncation does
        # with exactly this template.
        raise NotImplementedError(
            "siglip2 is qualified for a template that appends one end token")
    _check_bpe_options(model)
    _check_vocabulary(model["vocab"])
    if embedding_rows is not None and len(model["vocab"]) > embedding_rows:
        # The text engine gathers each id from the checkpoint's embedding rows without a range
        # check, so every id the tokenizer can give must have its row.
        raise ValueError(f"siglip2 tokenizer has {len(model['vocab'])} tokens but the text "
                         f"embedding table has {embedding_rows} rows")
    _check_merges(model)
    _check_byte_fallback(model["vocab"])
    added_tokens = _added_tokens(tokenizer)

    config_path = model_dir / "tokenizer_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing siglip2 tokenizer config: {config_path}")
    tokenizer_config = json.loads(config_path.read_text(encoding="utf-8"))
    eos_token = _named_token(tokenizer_config, "eos_token")
    if template[1]["SpecialToken"].get("id") != eos_token:
        raise NotImplementedError("siglip2 tokenizer template must append the end token")
    eos_id = _token_id(tokenizer, eos_token)
    # The runtime resolves template tokens only among the added tokens marked special; an
    # end token that is not marked would be dropped from every prompt.
    if not any(entry["content"] == eos_token and entry["special"] for entry in added_tokens):
        raise NotImplementedError(
            "siglip2 tokenizer must register its end token as a special token")
    # The template appends the ids its special_tokens entry lists; the runtime appends the
    # end token's one id, and keeps a window's last slot for it.
    special_tokens = tokenizer["post_processor"].get("special_tokens")
    entry = special_tokens.get(eos_token) if isinstance(special_tokens, dict) else None
    expansion = entry.get("ids") if isinstance(entry, dict) else None
    if not (isinstance(expansion, list) and len(expansion) == 1
            and type(expansion[0]) is int and expansion[0] == eos_id):
        raise NotImplementedError(
            f"siglip2 tokenizer template must expand {eos_token!r} to exactly its id {eos_id}")
    return _token_id(tokenizer, _named_token(tokenizer_config, "pad_token"))


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def _work_types(precision):
    """numpy and TensorRT work types of an engine built at ``precision``."""
    if precision == "fp16":
        return np.float16, trt.float16
    return np.float32, trt.float32


def _to(network, tensor, dtype):
    return tensor if tensor.dtype == dtype else network.add_cast(tensor, dtype).get_output(0)


def _builder(verbose, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    if precision == "fp32":
        # TF32 caps a matmul graph near 1e-4 relative error by default, which would hide
        # real graph error behind a plausible number.
        config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    return builder, network, config


def _serialize(builder, network, config, what):
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"siglip2 {what} engine build failed")
    return bytes(plan)


def build_vision_engine(weights, cfg, *, verbose=False, precision="fp32", quant_ctx=None) -> bytes:
    builder, network, config = _builder(verbose, precision, quant_ctx)
    work_np, work_trt = _work_types(precision)
    vision = cfg["vision"]
    budget = vision["max_num_patches"]
    patches = network.add_input("pixel_values", trt.float32, (-1, vision["patch_features"]))
    taps = network.add_input("position_weights", trt.float32, (-1, vision["num_positions"]))
    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", (1, vision["patch_features"]),
                      (budget, vision["patch_features"]), (budget, vision["patch_features"]))
    profile.set_shape("position_weights", (1, vision["num_positions"]),
                      (budget, vision["num_positions"]), (budget, vision["num_positions"]))
    config.add_optimization_profile(profile)
    embeds = vision_builder.build_vision_tower(network, _to(network, patches, work_trt),
                                               _to(network, taps, work_trt), weights, vision,
                                               dtype=work_np, quant_ctx=quant_ctx)
    embeds = _to(network, embeds, trt.float32)
    embeds.name = "image_embeds"
    network.mark_output(embeds)
    return _serialize(builder, network, config, "vision")


def build_text_engine(weights, cfg, *, verbose=False, precision="fp32", quant_ctx=None) -> bytes:
    builder, network, config = _builder(verbose, precision, quant_ctx)
    work_np, _ = _work_types(precision)
    text = cfg["text"]
    input_ids = network.add_input("input_ids", trt.int32, (text["max_text_len"],))
    embeds = text_builder.build_text_tower(network, input_ids, weights, text, dtype=work_np,
                                           quant_ctx=quant_ctx)
    embeds = _to(network, embeds, trt.float32)
    embeds.name = "text_embeds"
    network.mark_output(embeds)
    return _serialize(builder, network, config, "text")


def build(request, writer) -> None:
    """Build one SigLIP 2 NaFlex bundle."""
    if request.task not in _SUPPORTED_TASKS:
        raise ValueError("siglip2 supports only task=" + ", ".join(_SUPPORTED_TASKS))
    if request.backend != "trt":
        raise ValueError("siglip2 supports only backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("siglip2 does not support dynamic_kv_cache")
    if request.max_batch_size != 1:
        raise NotImplementedError("siglip2 does not support max_batch_size")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("siglip2 does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("siglip2 does not support context parallelism")
    if request.video_num_frames is not None:
        raise NotImplementedError("siglip2 does not support video_num_frames")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(
            f"siglip2 supports quantization fp8 or none; got {request.quantization!r}")
    if request.fp32_layers:
        raise NotImplementedError("siglip2 does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("siglip2 does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("siglip2 does not support max_prefill_tokens")
    if request.image_height is not None or request.image_width is not None:
        # NaFlex resizes every image to its own aspect-preserving grid within the
        # patch budget; there is no fixed input size to build for.
        raise NotImplementedError("siglip2 sizes each image itself; image_height/width are not used")

    precision = str(request.precision).lower()
    if precision not in {"fp16", "fp32"}:
        raise NotImplementedError(f"siglip2 builds fp16 or fp32; got {precision}")

    model_dir = Path(request.model_dir)
    weights = _open_checkpoint(model_dir)
    _require_weights(weights)
    cfg = config_module.resolve(model_dir, weights)
    vision, text = cfg["vision"], cfg["text"]

    if request.max_sequence_length is not None:
        if int(request.max_sequence_length) != text["max_text_len"]:
            # Not a capacity: the pooled row is the last row of this window.
            raise NotImplementedError(
                "siglip2 prompt length is fixed at the checkpoint's window of "
                f"{text['max_text_len']}")

    # Read once: the bundle carries the bytes that were checked.
    tokenizer_data = _read_tokenizer(model_dir)
    pad_token_id = _tokenizer_contract(model_dir, text["vocab_size"], tokenizer_data)

    # Stored the way the reference applies them: the scale in log space, used as
    # exp() of it, and the bias added after.
    logit_scale = float(math.exp(float(np.asarray(weights["logit_scale"]).reshape(()))))
    logit_bias = float(np.asarray(weights["logit_bias"]).reshape(()))

    # fp8: the projections are quantized from the original checkpoint, so the weights
    # above stay as shipped and only the Q/DQ constants of quantized projections are new.
    quant_ctx = None
    if request.quantization == "fp8":
        quant_ctx = calibrate_siglip2(weights, cfg, "fp8", precision=precision)
    writer.set_header(family="siglip2", task=request.task, backend=request.backend)
    writer.add_bytes("vision.plan", build_vision_engine(
        weights, cfg, verbose=bool(request.verbose), precision=precision, quant_ctx=quant_ctx))
    writer.add_bytes("text.plan", build_text_engine(
        weights, cfg, verbose=bool(request.verbose), precision=precision, quant_ctx=quant_ctx))
    writer.add_bytes("tokenizer.json", tokenizer_data)
    writer.add_json(
        "runtime.json",
        {
            "patch_size": vision["patch_size"],
            "max_num_patches": vision["max_num_patches"],
            "position_grid": vision["grid"],
            "image_mean": cfg["image_mean"],
            "image_std": cfg["image_std"],
            "resample": cfg["resample"],
            "rescale_factor": cfg["rescale_factor"],
            "max_text_len": text["max_text_len"],
            "pad_token_id": pad_token_id,
            "embedding_dim": text["projection_size"],
            "logit_scale": logit_scale,
            "logit_bias": logit_bias,
        },
    )
