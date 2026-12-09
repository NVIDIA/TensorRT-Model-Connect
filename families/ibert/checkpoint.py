# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and validate I-BERT masked-LM checkpoint weights."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from .config import IBertConfig, parse_json_object

_ALLOWED_SAFETENSORS_DTYPES = frozenset({"F32", "F16", "BF16"})
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def expected_weight_shapes(config: IBertConfig) -> dict[str, tuple[int, ...]]:
    """Return every required tensor name and exact shape for IBertForMaskedLM."""
    hidden = config.hidden_size
    inter = config.intermediate_size
    vocab = config.vocab_size
    shapes: dict[str, tuple[int, ...]] = {
        "ibert.embeddings.word_embeddings.weight": (vocab, hidden),
        "ibert.embeddings.position_embeddings.weight": (config.max_position_embeddings, hidden),
        "ibert.embeddings.token_type_embeddings.weight": (config.type_vocab_size, hidden),
        "ibert.embeddings.LayerNorm.weight": (hidden,),
        "ibert.embeddings.LayerNorm.bias": (hidden,),
        "lm_head.dense.weight": (hidden, hidden),
        "lm_head.dense.bias": (hidden,),
        "lm_head.layer_norm.weight": (hidden,),
        "lm_head.layer_norm.bias": (hidden,),
        "lm_head.bias": (vocab,),
    }
    for index in range(config.num_hidden_layers):
        prefix = f"ibert.encoder.layer.{index}"
        for proj in ("query", "key", "value"):
            shapes[f"{prefix}.attention.self.{proj}.weight"] = (hidden, hidden)
            shapes[f"{prefix}.attention.self.{proj}.bias"] = (hidden,)
        shapes[f"{prefix}.attention.output.dense.weight"] = (hidden, hidden)
        shapes[f"{prefix}.attention.output.dense.bias"] = (hidden,)
        shapes[f"{prefix}.attention.output.LayerNorm.weight"] = (hidden,)
        shapes[f"{prefix}.attention.output.LayerNorm.bias"] = (hidden,)
        shapes[f"{prefix}.intermediate.dense.weight"] = (inter, hidden)
        shapes[f"{prefix}.intermediate.dense.bias"] = (inter,)
        shapes[f"{prefix}.output.dense.weight"] = (hidden, inter)
        shapes[f"{prefix}.output.dense.bias"] = (hidden,)
        shapes[f"{prefix}.output.LayerNorm.weight"] = (hidden,)
        shapes[f"{prefix}.output.LayerNorm.bias"] = (hidden,)
    return shapes


def _extract_array(raw_state: dict, name: str, shape: tuple[int, ...]) -> np.ndarray:
    import torch

    if name not in raw_state:
        raise KeyError(f"I-BERT checkpoint is missing required tensor {name!r}")
    tensor = raw_state[name]
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"I-BERT checkpoint entry {name!r} is not a tensor")
    if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"I-BERT tensor {name!r} has unsupported dtype {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"I-BERT tensor {name!r} has shape {tuple(tensor.shape)}, expected {shape}"
        )
    array = tensor.detach().cpu().to(torch.float32).numpy()
    if not np.isfinite(array).all():
        raise ValueError(f"I-BERT tensor {name!r} contains non-finite values")
    return np.ascontiguousarray(array, dtype=np.float32)


def validate_state_dict(raw_state: dict, config: IBertConfig) -> dict[str, np.ndarray]:
    """Validate every required weight and tied decoder tensor from a loaded state dict."""
    if not isinstance(raw_state, dict):
        raise ValueError("I-BERT checkpoint must deserialize to a mapping of tensors")

    shapes = expected_weight_shapes(config)
    weights: dict[str, np.ndarray] = {}
    for name, shape in shapes.items():
        if name == "lm_head.bias" and name not in raw_state and "lm_head.decoder.bias" in raw_state:
            weights[name] = _extract_array(raw_state, "lm_head.decoder.bias", shape)
        else:
            weights[name] = _extract_array(raw_state, name, shape)

    # Validate tied / explicit decoder bias.
    if "lm_head.bias" in raw_state and "lm_head.decoder.bias" in raw_state:
        decoder_bias = _extract_array(raw_state, "lm_head.decoder.bias", (config.vocab_size,))
        if not np.array_equal(weights["lm_head.bias"], decoder_bias):
            raise ValueError("I-BERT lm_head.decoder.bias disagrees with lm_head.bias")

    # Validate tied / explicit decoder weight.
    word_emb = weights["ibert.embeddings.word_embeddings.weight"]
    if "lm_head.decoder.weight" in raw_state:
        decoder_weight = _extract_array(
            raw_state, "lm_head.decoder.weight", (config.vocab_size, config.hidden_size)
        )
        if config.tie_word_embeddings and not np.array_equal(word_emb, decoder_weight):
            raise ValueError(
                "I-BERT tie_word_embeddings=true but lm_head.decoder.weight differs from word_embeddings.weight"
            )
        weights["lm_head.decoder.weight"] = decoder_weight
    else:
        if not config.tie_word_embeddings:
            raise KeyError("I-BERT tie_word_embeddings=false requires lm_head.decoder.weight")
        weights["lm_head.decoder.weight"] = word_emb

    return weights


def _read_safetensors_header(path: Path) -> dict:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_bytes = handle.read(header_len)
    return parse_json_object(header_bytes, f"safetensors header ({path.name})")


def _validate_safetensors_header(header: dict, config: IBertConfig) -> list[str]:
    """Validate required tensor names, dtypes, and shapes from the header before loading data."""
    shapes = expected_weight_shapes(config)
    keys_to_load: list[str] = []

    def check_entry(name: str, expected_shape: tuple[int, ...]) -> None:
        meta = header.get(name)
        if not isinstance(meta, dict):
            raise KeyError(f"I-BERT safetensors header is missing required tensor {name!r}")
        dtype = meta.get("dtype")
        if dtype not in _ALLOWED_SAFETENSORS_DTYPES:
            raise ValueError(f"I-BERT tensor {name!r} has unsupported dtype {dtype!r}")
        shape = meta.get("shape")
        if not isinstance(shape, list) or tuple(shape) != expected_shape:
            raise ValueError(
                f"I-BERT tensor {name!r} has shape {shape!r}, expected {expected_shape}"
            )
        keys_to_load.append(name)

    for name, expected_shape in shapes.items():
        if name == "lm_head.bias" and name not in header and "lm_head.decoder.bias" in header:
            check_entry("lm_head.decoder.bias", expected_shape)
        else:
            check_entry(name, expected_shape)

    if "lm_head.bias" in header and "lm_head.decoder.bias" in header:
        check_entry("lm_head.decoder.bias", (config.vocab_size,))
    if "lm_head.decoder.weight" in header:
        check_entry("lm_head.decoder.weight", (config.vocab_size, config.hidden_size))
    elif not config.tie_word_embeddings:
        raise KeyError("I-BERT tie_word_embeddings=false requires lm_head.decoder.weight")
    return keys_to_load


def load_weights(model_dir: str | Path, config: IBertConfig) -> dict[str, np.ndarray]:
    """Load validated float32 weights from model.safetensors or pytorch_model.bin."""
    root = Path(model_dir)
    safetensors_path = root / "model.safetensors"
    bin_path = root / "pytorch_model.bin"

    if safetensors_path.is_file():
        header = _read_safetensors_header(safetensors_path)
        keys_to_load = _validate_safetensors_header(header, config)
        from safetensors import safe_open

        raw_state = {}
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
            for key in keys_to_load:
                raw_state[key] = handle.get_tensor(key)
    elif bin_path.is_file():
        import torch

        raw_state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"I-BERT checkpoint must contain model.safetensors or pytorch_model.bin in {root}"
        )

    return validate_state_dict(raw_state, config)
