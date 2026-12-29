# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for strict NeoMME config, tokenizer, weight, and build-request validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorrt_model_connect.build import BuildRequest

from families.neomme.config import (
    BYTE_LEVEL_ALPHABET,
    load_model_config,
    load_preprocess_config,
    validate_tokenizer_contract,
)
from families.neomme.model import _validate_build_request, build
from families.neomme.weights import expected_backbone_shapes, load_validated_weights


def _write_minimal_snapshot(root: Path, *, cfg_overrides: dict | None = None) -> None:
    cfg = {
        "architectures": ["NeoMMEModel"],
        "model_type": "neomme",
        "vocab_size": 272,
        "embedding_rank": 8,
        "hidden_size": 16,
        "intermediate_size": 32,
        "hidden_act": "relu2",
        "mlp_bias": False,
        "attention_bias": False,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 128,
        "norm_eps": 1e-6,
        "patch_size": 4,
        "embedding_dim": 8,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
        "per_layer_config": {
            "01": {"sliding_window": 16},
            "02": {"sliding_window": None},
        },
        "pad_token_id": 0,
        "document_token_id": 2,
        "image_token_id": 3,
        "tie_word_embeddings": True,
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    proc = {
        "image_processor": {
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_processor_type": "NeoMMEImageProcessor",
            "image_std": [0.5, 0.5, 0.5],
            "patch_size": cfg["patch_size"],
            "resample": 2,
            "rescale_factor": 1.0 / 255.0,
        },
        "processor_class": "NeoMMEProcessor",
    }
    (root / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")

    tok_cfg = {
        "pad_token": "<pad>",
        "mask_token": "<mask>",
        "document_token": "<doc>",
        "image_token": "<img>",
        "row_token": "<row>",
    }
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    vocab: dict[str, int] = {
        "<pad>": 0,
        "<mask>": 1,
        "<doc>": 2,
        "<img>": 3,
        "<row>": 4,
    }
    next_id = 5
    for b in range(256):
        vocab[BYTE_LEVEL_ALPHABET[b]] = next_id
        next_id += 1

    added = [
        {
            "id": idx,
            "content": name,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for name, idx in (("<pad>", 0), ("<mask>", 1), ("<doc>", 2), ("<img>", 3), ("<row>", 4))
    ]
    tok = {
        "version": "1.0",
        "normalizer": None,
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": True},
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {},
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (root / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")


def test_valid_snapshot_parses_zero_padded_per_layer_config(tmp_path: Path) -> None:
    _write_minimal_snapshot(tmp_path)
    cfg = load_model_config(tmp_path)
    assert cfg.sliding_windows == (8, 16, None)
    assert cfg.value_embedding_layers == (2,)
    assert cfg.rope_specs["full_attention"].rotary_dim == 4
    assert cfg.rope_specs["sliding_attention"].rotary_dim == 16
    pre = load_preprocess_config(tmp_path, cfg)
    assert pre.patch_size == 4
    tok = validate_tokenizer_contract(tmp_path, cfg)
    assert tok.vocab_entries == 261
    assert tok.pad_token_id == 0


def test_config_rejects_type_coercion_nulls_duplicates_and_bad_rotary(tmp_path: Path) -> None:
    _write_minimal_snapshot(tmp_path, cfg_overrides={"hidden_size": 16.0})
    with pytest.raises(ValueError, match="integer"):
        load_model_config(tmp_path)

    _write_minimal_snapshot(tmp_path, cfg_overrides={"tie_word_embeddings": 1})
    with pytest.raises(ValueError, match="boolean"):
        load_model_config(tmp_path)

    _write_minimal_snapshot(tmp_path, cfg_overrides={"vocab_size": None})
    with pytest.raises(ValueError, match="null"):
        load_model_config(tmp_path)

    # Duplicate layer index via "1" and "01" must fail.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "per_layer_config": {
                "1": {"sliding_window": 16},
                "01": {"sliding_window": 16},
                "02": {"sliding_window": None},
            }
        },
    )
    with pytest.raises(ValueError, match="duplicate per_layer_config"):
        load_model_config(tmp_path)

    # head_dim=8 with partial_rotary_factor=0.25 -> rotary_dim=2 (not multiple of 4).
    _write_minimal_snapshot(tmp_path, cfg_overrides={"head_dim": 8})
    with pytest.raises(ValueError, match="multiple of 4"):
        load_model_config(tmp_path)

    # Positive sliding_window override on a full_attention layer AND truncated rotary_dim (0.26*64=16)
    # must both be accepted, matching NeoMMEConfig in transformers 5.22.2.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "head_dim": 64,
            "per_layer_config": {
                "0": {"sliding_window": 16},
                "1": {"sliding_window": 16},
                "2": {"sliding_window": 8},
            },
            "rope_parameters": {
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.26}
            },
        },
    )
    win_override_cfg = load_model_config(tmp_path)
    assert win_override_cfg.sliding_windows == (16, 16, 8)
    assert win_override_cfg.rope_specs["full_attention"].rotary_dim == 16

    # Explicit null sliding_window on a sliding_attention layer must also be accepted.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "per_layer_config": {
                "0": {"sliding_window": None},
                "1": {"sliding_window": 16},
                "2": {"sliding_window": None},
            }
        },
    )
    assert load_model_config(tmp_path).sliding_windows == (None, 16, None)

    # partial_rotary_factor just below 0.25 at head_dim=64 truncates to 15 and must fail.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "head_dim": 64,
            "rope_parameters": {
                "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25 - 1e-12}
            },
        },
    )
    with pytest.raises(ValueError, match="multiple of 4"):
        load_model_config(tmp_path)

    # Duplicate JSON keys and raw NUL bytes must fail.
    (tmp_path / "config.json").write_text('{"model_type": "neomme", "model_type": "neomme"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_model_config(tmp_path)

    (tmp_path / "config.json").write_bytes(b'{"model_type": "neomme"}\x00')
    with pytest.raises(ValueError, match="NUL"):
        load_model_config(tmp_path)

    # Extreme dimensions must be bounded before allocating layer lists or loops.
    _write_minimal_snapshot(tmp_path, cfg_overrides={"num_hidden_layers": 100_000})
    with pytest.raises(ValueError, match="num_hidden_layers"):
        load_model_config(tmp_path)

    # 400-digit integer in a float field must raise ValueError rather than OverflowError.
    _write_minimal_snapshot(tmp_path, cfg_overrides={"norm_eps": int("9" * 400)})
    with pytest.raises(ValueError, match="norm_eps"):
        load_model_config(tmp_path)

    # Preprocess validation rejects float32 overflow in image_mean or rescale_factor.
    _write_minimal_snapshot(tmp_path)
    cfg = load_model_config(tmp_path)
    bad_proc = json.loads((tmp_path / "processor_config.json").read_text(encoding="utf-8"))
    bad_proc["image_processor"]["do_normalize"] = False
    bad_proc["image_processor"]["image_mean"] = [1e300, 0.5, 0.5]
    (tmp_path / "processor_config.json").write_text(json.dumps(bad_proc), encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        load_preprocess_config(tmp_path, cfg)

    bad_rf = json.loads((tmp_path / "processor_config.json").read_text(encoding="utf-8"))
    bad_rf["image_processor"]["do_normalize"] = True
    bad_rf["image_processor"]["image_mean"] = [0.5, 0.5, 0.5]
    bad_rf["image_processor"]["image_std"] = [1e30, 1e30, 1e30]
    bad_rf["image_processor"]["rescale_factor"] = 1e39
    (tmp_path / "processor_config.json").write_text(json.dumps(bad_rf), encoding="utf-8")
    with pytest.raises(ValueError, match="rescale_factor"):
        load_preprocess_config(tmp_path, cfg)

    # Omitted image_processor.patch_size defaults to 32, failing if model patch_size != 32.
    omitted_ps = json.loads((tmp_path / "processor_config.json").read_text(encoding="utf-8"))
    omitted_ps["image_processor"]["rescale_factor"] = 1.0 / 255.0
    omitted_ps["image_processor"]["image_std"] = [0.5, 0.5, 0.5]
    del omitted_ps["image_processor"]["patch_size"]
    (tmp_path / "processor_config.json").write_text(json.dumps(omitted_ps), encoding="utf-8")
    with pytest.raises(ValueError, match="patch_size"):
        load_preprocess_config(tmp_path, cfg)

    # Tokenizer rejects truncation, BPE dropout, non-ByteLevel base piece, and duplicate merge pairs.
    _write_minimal_snapshot(tmp_path)
    base_tok = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))

    t_trunc = dict(base_tok, truncation={"max_length": 16})
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_trunc), encoding="utf-8")
    with pytest.raises(ValueError, match="truncation"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_drop = json.loads(json.dumps(base_tok))
    t_drop["model"]["dropout"] = 0.1
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_drop), encoding="utf-8")
    with pytest.raises(ValueError, match="dropout"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_non_bl = json.loads(json.dumps(base_tok))
    t_non_bl["model"]["vocab"]["猫"] = len(t_non_bl["model"]["vocab"])
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_non_bl), encoding="utf-8")
    with pytest.raises(ValueError, match="non-ByteLevel"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_dup_merge = json.loads(json.dumps(base_tok))
    t_dup_merge["model"]["vocab"]["ab"] = len(t_dup_merge["model"]["vocab"])
    t_dup_merge["model"]["merges"] = [["a", "b"], ["a", "b"]]
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_dup_merge), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate merge"):
        validate_tokenizer_contract(tmp_path, cfg)

    # Multibyte ByteLevel symbol ('Ġ' for 0x20, UTF-8 0xC4 0xA0) covered via byte_fallback=true
    # requires BOTH <0xC4> and <0xA0> (not <0x20>) and must fail when incomplete or disabled.
    space_sym = BYTE_LEVEL_ALPHABET[0x20]
    t_fb = json.loads(json.dumps(base_tok))
    sp_id = t_fb["model"]["vocab"].pop(space_sym)
    t_fb["model"]["merges"] = []
    t_fb["model"]["vocab"]["<0x20>"] = sp_id
    t_fb["model"]["byte_fallback"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_fb), encoding="utf-8")
    with pytest.raises(ValueError, match="missing ByteLevel base token"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_fb["model"]["vocab"].pop("<0x20>")
    t_fb["model"]["vocab"]["<0xC4>"] = sp_id
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_fb), encoding="utf-8")
    with pytest.raises(ValueError, match="missing ByteLevel base token"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_fb["model"]["vocab"]["<0xA0>"] = len(t_fb["model"]["vocab"])
    t_fb["model"]["byte_fallback"] = False
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_fb), encoding="utf-8")
    with pytest.raises(ValueError, match="missing ByteLevel base token"):
        validate_tokenizer_contract(tmp_path, cfg)

    t_fb["model"]["byte_fallback"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(t_fb), encoding="utf-8")
    assert validate_tokenizer_contract(tmp_path, cfg).vocab_entries > 0

    # Oversized tokenizer.json (> 64 MiB runtime section limit) must be rejected before reading/building.
    with (tmp_path / "tokenizer.json").open("wb") as big_tok:
        big_tok.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="size must be in"):
        validate_tokenizer_contract(tmp_path, cfg)


def test_build_request_validation_rejects_unsupported_options(tmp_path: Path) -> None:
    _write_minimal_snapshot(tmp_path, cfg_overrides={"tie_word_embeddings": False})
    cfg = load_model_config(tmp_path)
    assert not cfg.has_mlm_head

    with pytest.raises(ValueError, match="supports tasks"):
        _validate_build_request(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="masked_text_to_token_scores",
                precision="bf16",
            ),
            cfg,
        )

    with pytest.raises(ValueError, match="quantization fp8 or none"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="image_to_token_features",
                precision="bf16",
                quantization="nvfp4",
            ),
            None,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="bf16 only"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="image_to_token_features",
                precision="fp16",
                quantization="fp8",
            ),
            None,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="tensor_parallel_size"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="image_to_token_features",
                precision="bf16",
                tensor_parallel_size=2,
            ),
            None,  # type: ignore[arg-type]
        )

    # Oversized profile I/O (vocab_size=2_097_152 * max_sequence_length=4096 > 4 GiB) must fail.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "vocab_size": 2_097_152,
            "max_position_embeddings": 16_384,
            "tie_word_embeddings": True,
        },
    )
    huge_cfg = load_model_config(tmp_path)
    with pytest.raises(ValueError, match="exceeds 4 GiB budget"):
        _validate_build_request(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="masked_text_to_token_scores",
                precision="bf16",
                max_sequence_length=4096,
            ),
            huge_cfg,
        )

    # Oversized quadratic attention tensor (1024 heads * 4096^2 > 1,073,741,824 floats) must fail.
    _write_minimal_snapshot(
        tmp_path,
        cfg_overrides={
            "num_attention_heads": 1024,
            "num_key_value_heads": 64,
            "head_dim": 16,
            "max_position_embeddings": 16_384,
            "tie_word_embeddings": False,
        },
    )
    wide_attn_cfg = load_model_config(tmp_path)
    with pytest.raises(ValueError, match="quadratic attention tensor"):
        _validate_build_request(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="neomme",
                task="text_to_token_features",
                precision="bf16",
                max_sequence_length=4096,
            ),
            wide_attn_cfg,
        )


def test_safetensors_weight_validation(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    _write_minimal_snapshot(tmp_path)
    cfg = load_model_config(tmp_path)
    shapes = expected_backbone_shapes(cfg)
    tensors = {k: torch.zeros(shape, dtype=torch.bfloat16) for k, shape in shapes.items()}
    safetensors_torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    loaded = load_validated_weights(tmp_path, cfg, "bf16")
    assert "unembedding_projection.weight" in loaded
    assert "lm_head.weight" in loaded

    # FP16 overflow (> 65504) in BF16 checkpoint must be rejected when building fp16.
    bad_fp16 = dict(tensors)
    bad_fp16["layers.0.lambdas"] = torch.tensor([70000.0, 0.0], dtype=torch.bfloat16)
    safetensors_torch.save_file(bad_fp16, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="overflows float16"):
        load_validated_weights(tmp_path, cfg, "fp16")

    # BF16 overflow (>= 0x1.ff0000p+127 in FP32 safetensors) must be rejected when building bf16.
    bad_bf16 = {k: v.float() for k, v in tensors.items()}
    bad_bf16["layers.0.lambdas"] = torch.tensor(
        [float.fromhex("0x1.ff8000p+127"), 0.0], dtype=torch.float32
    )
    safetensors_torch.save_file(bad_bf16, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="overflows bfloat16"):
        load_validated_weights(tmp_path, cfg, "bf16")
    bad_shape = dict(tensors)
    bad_shape["layers.0.lambdas"] = torch.zeros((3,), dtype=torch.bfloat16)
    safetensors_torch.save_file(bad_shape, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="shape"):
        load_validated_weights(tmp_path, cfg, "bf16")

    # Duplicate key inside safetensors JSON header must be rejected.
    import struct

    raw_bytes = (tmp_path / "model.safetensors").read_bytes()
    orig_hdr_len = struct.unpack("<Q", raw_bytes[:8])[0]
    orig_hdr = raw_bytes[8 : 8 + orig_hdr_len].decode("utf-8")
    dup_hdr = (
        '{"__metadata__":{},'
        + '"__metadata__":{},'
        + orig_hdr.lstrip("{")
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(dup_hdr)) + dup_hdr + raw_bytes[8 + orig_hdr_len :]
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_validated_weights(tmp_path, cfg, "bf16")
    hub_cache = tmp_path / "hub_cache"
    hub_cache.mkdir()
    hub_repo = hub_cache / "models--Hcompany--NeoMME-260M"
    blobs_dir = hub_repo / "blobs"
    snap_dir = hub_repo / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    _write_minimal_snapshot(snap_dir)
    blob_file = blobs_dir / "deadbeef"
    safetensors_torch.save_file(tensors, str(blob_file))
    (snap_dir / "model.safetensors").symlink_to("../../blobs/deadbeef")
    snap_loaded = load_validated_weights(snap_dir, cfg, "bf16")
    assert "layers.0.lambdas" in snap_loaded

    # Two-hop hf-xet layout (snapshots/<rev>/<file> -> ../../blobs/<sha> -> ../../blobs/07/<xet>)
    # inside <cache_root>/blobs must also be accepted while rejecting escapes.
    xet_blob = hub_cache / "blobs" / "07" / "xethash01"
    xet_blob.parent.mkdir(parents=True)
    safetensors_torch.save_file(tensors, str(xet_blob))
    blob_file.unlink()
    blob_file.symlink_to("../../blobs/07/xethash01")
    assert "layers.0.lambdas" in load_validated_weights(snap_dir, cfg, "bf16")
    blob_file.unlink()
    safetensors_torch.save_file(tensors, str(blob_file))

    # Symlink escaping outside blobs/ must still be rejected.
    escape_file = tmp_path / "outside.safetensors"
    safetensors_torch.save_file(tensors, str(escape_file))
    (snap_dir / "model.safetensors").unlink()
    (snap_dir / "model.safetensors").symlink_to(escape_file)
    with pytest.raises(ValueError, match="outside snapshot"):
        load_validated_weights(snap_dir, cfg, "bf16")

    # A symlinked blobs/ directory redirecting outside HF_HUB_CACHE must also be rejected.
    outside_dir = tmp_path / "ext_blobs"
    outside_dir.mkdir()
    safetensors_torch.save_file(tensors, str(outside_dir / "deadbeef"))
    blob_file.unlink()
    blobs_dir.rmdir()
    blobs_dir.symlink_to(outside_dir)
    (snap_dir / "model.safetensors").unlink()
    (snap_dir / "model.safetensors").symlink_to("../../blobs/deadbeef")
    with pytest.raises(ValueError, match="outside snapshot"):
        load_validated_weights(snap_dir, cfg, "bf16")
