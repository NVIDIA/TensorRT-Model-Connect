# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned Mllama (Llama 3.2 Vision) bundle construction."""

from __future__ import annotations

import json
from pathlib import Path

from .checkpoint import CheckpointWeights
from .config import ModelConfig, eos_token_ids, image_processing, llama3_inverse_frequencies
from .graph import build_decoder, build_vision

DEFAULT_SEQUENCE_CAPACITY = 2048
IMAGE_TOKEN = "<|image|>"
BOS_TOKEN = "<|begin_of_text|>"
# Conversations of every shape the native prompt assembly accepts: user and
# assistant turns, one image in a user turn, text before and after it.
_TEMPLATE_PROBES = (
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe it."}]}],
    [{"role": "user", "content": [{"type": "text", "text": " Look:\n"}, {"type": "image"},
                                  {"type": "text", "text": "and say why. "}]}],
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is it?"}]},
     {"role": "assistant", "content": [{"type": "text", "text": "A car."}]},
     {"role": "user", "content": [{"type": "text", "text": "\tIts color?"}]}],
)


def _expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    vision, text = config.vision, config.text
    width, inner, patch = vision.hidden_size, vision.intermediate_size, vision.patch_size
    ratios, tiles = vision.max_aspect_ratio_id + 1, vision.max_num_tiles
    shapes = {
        "vision.patch_embedding.weight": (width, 3, patch, patch),
        "vision.class_embedding": (width,),
        "vision.gated_positional_embedding.embedding": (vision.num_patches, width),
        "vision.gated_positional_embedding.gate": (1,),
        "vision.gated_positional_embedding.tile_embedding.weight": (ratios, tiles * vision.num_patches * width),
        "vision.layernorm_pre.weight": (width,), "vision.layernorm_pre.bias": (width,),
        "vision.layernorm_post.weight": (width,), "vision.layernorm_post.bias": (width,),
        "projector.weight": (text.hidden_size, vision.vision_output_dim),
        "projector.bias": (text.hidden_size,),
        "text.embed_tokens.weight": (text.embedding_rows, text.hidden_size),
        "text.norm.weight": (text.hidden_size,),
        "lm_head.weight": (text.vocab_size, text.hidden_size),
    }
    for name in ("pre_tile_positional_embedding", "post_tile_positional_embedding"):
        shapes[f"vision.{name}.embedding.weight"] = (ratios, tiles * width)
        shapes[f"vision.{name}.gate"] = (1,)
    for stack, count, gated in (("transformer", vision.num_hidden_layers, False),
                                ("global_transformer", vision.num_global_layers, True)):
        for layer in range(count):
            prefix = f"vision.{stack}.layers.{layer}"
            for kind in ("q", "k", "v", "o"):
                shapes[f"{prefix}.self_attn.{kind}_proj.weight"] = (width, width)
            shapes[f"{prefix}.mlp.fc1.weight"], shapes[f"{prefix}.mlp.fc1.bias"] = (inner, width), (inner,)
            shapes[f"{prefix}.mlp.fc2.weight"], shapes[f"{prefix}.mlp.fc2.bias"] = (width, inner), (width,)
            for name in ("input_layernorm", "post_attention_layernorm"):
                shapes[f"{prefix}.{name}.weight"] = shapes[f"{prefix}.{name}.bias"] = (width,)
            if gated:
                shapes[f"{prefix}.gate_attn"] = shapes[f"{prefix}.gate_ffn"] = (1,)
    hidden, d = text.hidden_size, text.head_dim
    query, key = text.num_attention_heads * d, text.num_key_value_heads * d
    for layer in range(text.num_hidden_layers):
        prefix = f"text.layers.{layer}"
        attn = "cross_attn" if layer in text.cross_attention_layers else "self_attn"
        for name, rows, columns in (
            (f"{attn}.q_proj", query, hidden), (f"{attn}.k_proj", key, hidden),
            (f"{attn}.v_proj", key, hidden), (f"{attn}.o_proj", hidden, query),
            ("mlp.gate_proj", text.intermediate_size, hidden),
            ("mlp.up_proj", text.intermediate_size, hidden),
            ("mlp.down_proj", hidden, text.intermediate_size),
        ):
            shapes[f"{prefix}.{name}.weight"] = (rows, columns)
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[f"{prefix}.{name}.weight"] = (hidden,)
        if attn == "cross_attn":
            shapes[f"{prefix}.cross_attn.q_norm.weight"] = shapes[f"{prefix}.cross_attn.k_norm.weight"] = (d,)
            shapes[f"{prefix}.cross_attn_attn_gate"] = shapes[f"{prefix}.cross_attn_mlp_gate"] = (1,)
    return shapes


def _check_tensors(weights: CheckpointWeights, config: ModelConfig) -> None:
    expected = _expected_shapes(config)
    stored = set(weights.names())
    missing, unexpected = sorted(set(expected) - stored), sorted(stored - set(expected))
    if missing or unexpected:
        raise ValueError(f"Mllama tensors missing={missing[:4]} unexpected={unexpected[:4]}")
    for name, shape in expected.items():
        if weights.shape(name) != shape:
            raise ValueError(f"Mllama tensor {name} has shape {weights.shape(name)}, not {shape}")


def chat_template(root: Path) -> str:
    """The checkpoint's chat template (transformers 4.x chat_template.json or 5.x .jinja)."""
    path = root / "chat_template.jinja"
    if path.is_file():
        return path.read_text(encoding="utf-8")
    document = json.loads((root / "chat_template.json").read_text(encoding="utf-8"))
    template = document.get("chat_template") if isinstance(document, dict) else None
    if not isinstance(template, str):
        raise ValueError("Mllama chat_template.json has no chat_template string")
    return template


def native_chat(messages: list[dict]) -> str:
    """The prompt the C++ runtime renders (runtime/prompt.cpp) for user/assistant turns."""
    text = BOS_TOKEN
    for message in messages:
        text += f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n"
        text += "".join(IMAGE_TOKEN if part["type"] == "image" else part["text"]
                        for part in message["content"])
        text += "<|eot_id|>"
    return text + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def check_chat_template(template: str) -> None:
    """Render the checkpoint's template as transformers does and require the native prompts."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=[jinja2.ext.loopcontrols])
    environment.filters["tojson"] = lambda value, indent=None: json.dumps(value, indent=indent)
    environment.globals["raise_exception"] = raise_exception
    try:
        compiled = environment.from_string(template)
        rendered = [compiled.render(messages=messages, bos_token=BOS_TOKEN, add_generation_prompt=True)
                    for messages in _TEMPLATE_PROBES]
    except jinja2.exceptions.TemplateError as error:
        raise ValueError(f"Mllama chat template does not render: {error}") from error
    if rendered != [native_chat(messages) for messages in _TEMPLATE_PROBES]:
        raise ValueError("Mllama native prompt assembly implements only the released "
                         "Llama 3.2 Vision chat template")


def _tokenizer(root: Path, config: ModelConfig) -> tuple[bytes, dict]:
    """tokenizer.json for the native byte-level BPE, and the ids the prompt uses."""
    data = (root / "tokenizer.json").read_bytes()
    document = json.loads(data)
    added = {token["content"]: token["id"] for token in document.get("added_tokens", [])}
    if added.get(IMAGE_TOKEN) != config.image_token_id:
        raise ValueError("Mllama tokenizer image token does not match image_token_index")
    tokens = {}
    for key, text in (("bos_token_id", "<|begin_of_text|>"), ("eot_token_id", "<|eot_id|>"),
                      ("start_header_token_id", "<|start_header_id|>"),
                      ("end_header_token_id", "<|end_header_id|>")):
        if text not in added:
            raise ValueError(f"Mllama tokenizer lacks the chat token {text}")
        tokens[key] = added[text]
    if any(not 0 <= token < config.text.embedding_rows for token in added.values()):
        raise ValueError("Mllama tokenizer added tokens must lie inside the embedding table")
    # Text the reference tokenizer splits out as an added token. A user prompt
    # that contains one is refused rather than tokenized differently.
    tokens["reserved_text"] = sorted(added)
    # The reference decode removes spaces before punctuation when the
    # tokenizer config asks for it (the transformers 5.2 default is off).
    settings = root / "tokenizer_config.json"
    cleanup = json.loads(settings.read_text(encoding="utf-8")).get(
        "clean_up_tokenization_spaces", False) if settings.is_file() else False
    if not isinstance(cleanup, bool):
        raise ValueError("Mllama clean_up_tokenization_spaces must be a boolean")
    tokens["clean_up_tokenization_spaces"] = cleanup
    return data, tokens


def build(request, writer):
    """Own every build argument, then write the vision and decoder engines and runtime data."""
    if request.backend != "trt":
        raise ValueError("Mllama requires the TensorRT backend")
    if request.task != "images_text_to_text":
        raise ValueError("Mllama supports only images_text_to_text")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mllama does not support dynamic_kv_cache")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("graph_transform", request.graph_transform, None),
    ):
        if value != default:
            raise ValueError(f"Mllama does not support a non-default {name}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"Mllama quantization must be none or fp8, not {quantization!r}")
    if request.precision.lower() != "bf16":
        raise ValueError("Mllama precision must be bf16 (the checkpoint's storage type)")
    root = Path(request.model_dir)
    config = ModelConfig.from_dir(root)
    capacity = (DEFAULT_SEQUENCE_CAPACITY if request.max_sequence_length is None
                else request.max_sequence_length)
    # The smallest chat prompt holds BOS, the user header, the image token,
    # the end of turn and the assistant header.
    if not 16 <= capacity <= config.text.max_position_embeddings:
        raise ValueError("Mllama max_sequence_length must hold a chat prompt and fit the context")
    check_chat_template(chat_template(root))
    processing = image_processing(root, config.vision)
    eos = eos_token_ids(root, config.raw)
    tokenizer, tokens = _tokenizer(root, config)
    weights = CheckpointWeights(root)
    _check_tensors(weights, config)
    inverse_frequency = llama3_inverse_frequencies(config.text)
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(config.text, weights["text.norm.weight"], quantization)

    writer.set_header(family="mllama", task=request.task, backend=request.backend)
    writer.add_bytes("vision.plan", build_vision(config, weights, verbose=request.verbose))
    writer.add_bytes("decoder.plan", build_decoder(config, weights, capacity, verbose=request.verbose,
                                                   quant=quant))
    writer.add_bytes("tokenizer.json", tokenizer)
    text, vision = config.text, config.vision
    writer.add_json("runtime.json", {
        "format": 1,
        "precision": "bf16",
        "max_sequence_length": capacity,
        "vocab_size": text.vocab_size,
        "num_hidden_layers": text.num_hidden_layers,
        "self_attention_layers": list(text.self_attention_layers),
        "cross_attention_layers": list(text.cross_attention_layers),
        "num_key_value_heads": text.num_key_value_heads,
        "head_dim": text.head_dim,
        "rope_inverse_frequency": [float(value) for value in inverse_frequency],
        "image_token_id": config.image_token_id,
        "tile_size": processing.tile_size,
        "max_image_tiles": processing.max_image_tiles,
        "patches_per_tile": vision.num_patches,
        "rescale_factor": processing.rescale_factor,
        "image_mean": list(processing.mean),
        "image_std": list(processing.std),
        "eos_token_ids": list(eos),
        **tokens,
    })
