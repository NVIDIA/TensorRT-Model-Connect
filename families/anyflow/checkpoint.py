# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the 1.3B checkpoint's topology and load its safetensors."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .model_config import read_json, require_fields

_DIT = {
    "_class_name": "AnyFlowTransformer3DModel",
    "attention_head_dim": 128,
    "cross_attn_norm": True,
    "deltatime_type": "r",
    "eps": 1e-6,
    "ffn_dim": 8960,
    "freq_dim": 256,
    "gate_value": 0.25,
    "image_dim": None,
    "in_channels": 16,
    "num_attention_heads": 12,
    "num_layers": 30,
    "out_channels": 16,
    "patch_size": [1, 2, 2],
    "rope_max_seq_len": 1024,
    "text_dim": 4096,
}
_ENCODER = {
    "architectures": ["UMT5EncoderModel"],
    "d_ff": 10240,
    "d_kv": 64,
    "d_model": 4096,
    "dense_act_fn": "gelu_new",
    "feed_forward_proj": "gated-gelu",
    "layer_norm_epsilon": 1e-6,
    "model_type": "umt5",
    "num_heads": 64,
    "num_layers": 24,
    "relative_attention_max_distance": 128,
    "relative_attention_num_buckets": 32,
    "vocab_size": 256384,
}
_VAE = {
    "_class_name": "AutoencoderKLWan",
    "attn_scales": [],
    "base_dim": 96,
    "decoder_base_dim": None,
    "dim_mult": [1, 2, 4, 4],
    "in_channels": 3,
    "is_residual": False,
    "num_res_blocks": 2,
    "out_channels": 3,
    "patch_size": None,
    "scale_factor_spatial": 8,
    "scale_factor_temporal": 4,
    "temperal_downsample": [False, True, True],
    "z_dim": 16,
}


def validate_checkpoint(root: Path) -> dict:
    pipeline = {
        "_class_name": "AnyFlowPipeline",
        "scheduler": ["diffusers", "FlowMapEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "AnyFlowTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    require_fields(read_json(root / "model_index.json"), pipeline, label="model_index")
    require_fields(read_json(root / "transformer/config.json"), _DIT, label="transformer")
    require_fields(read_json(root / "text_encoder/config.json"), _ENCODER, label="text encoder")
    require_fields(
        read_json(root / "scheduler/scheduler_config.json"),
        {"_class_name": "FlowMapEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 5},
        label="scheduler",
    )
    vae = read_json(root / "vae/config.json")
    require_fields(vae, _VAE, label="VAE")
    for key in ("latents_mean", "latents_std"):
        values = vae.get(key)
        if (
            not isinstance(values, list)
            or len(values) != 16
            or any(type(value) not in (int, float) or not -100 <= value <= 100 for value in values)
        ):
            raise ValueError(f"VAE {key} must have 16 finite channel coefficients")
    if any(value < 1e-6 for value in vae["latents_std"]):
        raise ValueError("VAE latents_std must be positive and at least 1e-6")
    return vae


@contextmanager
def open_weights(directory: Path, stem: str):
    """Open exactly the shards named by the index and check its tensor routing."""
    index = directory / f"{stem}.safetensors.index.json"
    with ExitStack() as stack:
        if not index.is_file():
            reader = stack.enter_context(
                safe_open(directory / f"{stem}.safetensors", framework="numpy")
            )
            yield {name: reader for name in reader.keys()}
            return
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{index.name} must declare a nonempty weight_map")
        files = {}
        for name, filename in mapping.items():
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not filename.endswith(".safetensors")
            ):
                raise ValueError(f"Invalid checkpoint shard for {name}")
            files.setdefault(filename, set()).add(name)
        readers = {}
        for filename, tensor_names in files.items():
            reader = stack.enter_context(safe_open(directory / filename, framework="numpy"))
            if set(reader.keys()) != tensor_names:
                raise ValueError(f"Checkpoint index and shard {filename} disagree")
            readers.update(dict.fromkeys(tensor_names, reader))
        yield readers


def load_tensor(readers, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in readers:
        raise ValueError(f"Missing tensor {name}")
    reader = readers[name]
    header = reader.get_slice(name)
    if tuple(header.get_shape()) != shape or header.get_dtype() not in {"BF16", "F32"}:
        raise ValueError(f"Tensor {name} must have shape {shape} and dtype BF16 or F32")
    values = reader.get_tensor(name)
    if values.dtype not in (np.float32, ml_dtypes.bfloat16):
        raise ValueError(f"Tensor {name} has an unexpected in-memory dtype")
    if not np.isfinite(values).all():
        raise ValueError(f"Tensor {name} contains non-finite weights")
    return values


def expected_vae_tensors() -> set[str]:
    """The full Wan2.1 VAE inventory, including the inactive direction."""
    names = set()

    def affine(prefix: str) -> None:
        names.update((f"{prefix}.weight", f"{prefix}.bias"))

    def residual(prefix: str, shortcut: bool = False) -> None:
        for index in (1, 2):
            affine(f"{prefix}.conv{index}")
            names.add(f"{prefix}.norm{index}.gamma")
        if shortcut:
            affine(f"{prefix}.conv_shortcut")

    for direction in ("encoder", "decoder"):
        affine(f"{direction}.conv_in")
        affine(f"{direction}.conv_out")
        names.add(f"{direction}.norm_out.gamma")
        for index in (0, 1):
            residual(f"{direction}.mid_block.resnets.{index}")
        attention = f"{direction}.mid_block.attentions.0"
        names.add(f"{attention}.norm.gamma")
        affine(f"{attention}.to_qkv")
        affine(f"{attention}.proj")

    affine("quant_conv")
    affine("post_quant_conv")
    for index in (0, 1, 3, 4, 6, 7, 9, 10):
        residual(f"encoder.down_blocks.{index}", shortcut=index in (3, 6))
    for index in (2, 5, 8):
        prefix = f"encoder.down_blocks.{index}"
        affine(f"{prefix}.resample.1")
        if index != 2:
            affine(f"{prefix}.time_conv")
    for level in range(4):
        prefix = f"decoder.up_blocks.{level}"
        for index in range(3):
            residual(f"{prefix}.resnets.{index}", shortcut=level == 1 and index == 0)
        if level < 3:
            affine(f"{prefix}.upsamplers.0.resample.1")
        if level < 2:
            affine(f"{prefix}.upsamplers.0.time_conv")
    return names


def validate_vae_tensors(readers) -> None:
    expected = expected_vae_tensors()
    provided = set(readers)
    if expected != provided:
        raise ValueError(
            f"AnyFlow VAE tensor inventory mismatch: "
            f"missing {sorted(expected - provided)[:8]}, unexpected {sorted(provided - expected)[:8]}"
        )


def validate_tokenizer(root: Path) -> bytes:
    import sentencepiece

    model = root / "tokenizer/spiece.model"
    if not 1 <= model.stat().st_size <= 16 * 1024 * 1024:
        raise ValueError("Invalid AnyFlow SentencePiece model size")
    serialized = model.read_bytes()
    tokenizer = sentencepiece.SentencePieceProcessor()
    if not tokenizer.load_from_serialized_proto(serialized):
        raise ValueError("Invalid AnyFlow SentencePiece model")
    if (
        tokenizer.get_piece_size(),
        tokenizer.eos_id(),
        tokenizer.pad_id(),
        tokenizer.bos_id(),
        tokenizer.unk_id(),
    ) != (256000, 1, 0, 2, 3):
        raise ValueError("AnyFlow requires the 256000-piece UMT5 tokenizer")

    added = read_json(root / "tokenizer/tokenizer_config.json").get("added_tokens_decoder")
    expected = {"0": "<pad>", "1": "</s>", "2": "<s>", "3": "<unk>"}
    expected.update({str(256299 - i): f"<extra_id_{i}>" for i in range(300)})
    if not isinstance(added, dict) or set(added) != set(expected):
        raise ValueError("AnyFlow tokenizer special-token inventory does not match the checkpoint")
    for token_id, token in expected.items():
        value = added[token_id]
        if not isinstance(value, dict):
            raise ValueError(f"AnyFlow tokenizer entry {token_id} must be an object")
        require_fields(
            value,
            {
                "content": token,
                "lstrip": False,
                "rstrip": False,
                "single_word": False,
                "normalized": False,
                "special": True,
            },
            label=f"tokenizer special token {token_id}",
        )
    return serialized
