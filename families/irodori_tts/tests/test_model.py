# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for Irodori-TTS config parsing, weight folding, asset packing, and E2E selection."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest

from .. import config as cfg_mod
from .. import model as model_mod
from .. import support
from .. import weights as weights_mod
from . import test_e2e


def _write_minimal_safetensors(path: Path, metadata: dict[str, str]) -> None:
    header = {"__metadata__": metadata}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_parse_configs_and_scope_pairs(tmp_path: Path) -> None:
    raw_model = {
        "flow_parameterization": "rf_velocity",
        "latent_dim": 32,
        "model_dim": 1280,
        "num_layers": 12,
        "num_heads": 20,
        "mlp_ratio": 2.875,
        "text_vocab_size": 102400,
        "text_special_tokens": list(cfg_mod.V5_TEXT_SPECIAL_TOKENS),
        "use_duration_predictor": True,
        "sampling": {"max_clip_frames": 1500, "min_frames": 25},
    }
    ckpt = tmp_path / "model.safetensors"
    _write_minimal_safetensors(
        ckpt,
        {
            "config_json": json.dumps(raw_model),
            "text_encoder_config_json": json.dumps(cfg_mod.DEFAULT_MODERNBERT_CONFIG),
        },
    )
    mcfg, bcfg = cfg_mod.load_checkpoint_configs(tmp_path)
    assert mcfg.vocab_size_resolved == 102414
    assert mcfg.head_dim == 64
    assert len(mcfg.scope_pairs) == 7
    assert mcfg.scope_pairs[0] == (102400, 102401)
    assert bcfg.num_hidden_layers == 25
    assert bcfg.head_dim == 64
    assert bcfg.layer_types[0] == "full_attention"
    assert bcfg.layer_types[1] == "sliding_attention"


def test_parse_irodori_config_rejects_meanflow_and_missing_duration_predictor() -> None:
    base = {
        "flow_parameterization": "rf_velocity",
        "latent_dim": 32,
        "model_dim": 1280,
        "num_layers": 12,
        "num_heads": 20,
        "use_duration_predictor": True,
    }
    with pytest.raises(ValueError, match="rf_velocity"):
        cfg_mod.parse_irodori_config({**base, "flow_parameterization": "meanflow"})
    with pytest.raises(ValueError, match="use_duration_predictor"):
        cfg_mod.parse_irodori_config({**base, "use_duration_predictor": False})
    with pytest.raises(ValueError, match="boolean"):
        cfg_mod.parse_irodori_config({**base, "use_duration_predictor": "false"})
    with pytest.raises(ValueError, match="integer"):
        cfg_mod.parse_irodori_config({**base, "model_dim": 1280.9})
    with pytest.raises(ValueError, match="integer"):
        cfg_mod.parse_irodori_config({**base, "text_dim": None})
    with pytest.raises(ValueError, match="min_frames"):
        cfg_mod.parse_irodori_config(
            {**base, "sampling": {"min_frames": 100, "max_clip_frames": 50}}
        )
    with pytest.raises(ValueError, match="norm_eps"):
        cfg_mod.parse_irodori_config({**base, "norm_eps": 0.0})
    with pytest.raises(ValueError, match="FP32"):
        cfg_mod.parse_irodori_config({**base, "norm_eps": 1e-50})
    with pytest.raises(ValueError, match="FP32"):
        cfg_mod.parse_irodori_config({**base, "norm_eps": 1e40})
    too_many_tags = [tok for i in range(65) for tok in (f"<t{i}>", f"</t{i}>")]
    with pytest.raises(ValueError, match="at most 64 scope pairs"):
        cfg_mod.parse_irodori_config({**base, "text_special_tokens": too_many_tags})
    with pytest.raises(ValueError, match="duration_layers"):
        cfg_mod.parse_irodori_config({**base, "duration_layers": 1000000})
    with pytest.raises(ValueError, match="num_layers"):
        cfg_mod.parse_irodori_config({**base, "num_layers": 1000000})


def test_parse_modernbert_config_rejects_malformed_layer_types_and_duplicate_keys() -> None:
    bad_layers = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    bad_layers["layer_types"] = ["full_attention"]
    with pytest.raises(ValueError, match="layer_types"):
        cfg_mod.parse_modernbert_config(bad_layers)

    bad_bool = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    bad_bool["norm_bias"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        cfg_mod.parse_modernbert_config(bad_bool)

    bad_rope = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    bad_rope["rope_parameters"] = {
        "full_attention": {"rope_type": "yarn", "rope_theta": 160000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }
    with pytest.raises(ValueError, match="rope_type='default'"):
        cfg_mod.parse_modernbert_config(bad_rope)

    bad_rope_scaling = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    bad_rope_scaling["rope_scaling"] = {"type": "linear", "factor": 2.0}
    with pytest.raises(ValueError, match="rope_scaling"):
        cfg_mod.parse_modernbert_config(bad_rope_scaling)

    bad_eps = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    bad_eps["norm_eps"] = 1e-50
    with pytest.raises(ValueError, match="FP32"):
        cfg_mod.parse_modernbert_config(bad_eps)

    huge_layers = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    huge_layers.pop("layer_types", None)
    huge_layers["num_hidden_layers"] = 10_000_000
    with pytest.raises(ValueError, match="num_hidden_layers"):
        cfg_mod.parse_modernbert_config(huge_layers)

    with pytest.raises(ValueError, match="duplicate JSON key"):
        cfg_mod._loads_json_object('{"a": 1, "a": 2}', "test")
    with pytest.raises(ValueError, match="embedded NUL"):
        cfg_mod._loads_json_object('{"a": 1}\x00', "test")


def test_fold_weight_norm_matches_exact_formula() -> None:
    rng = np.random.default_rng(7)
    v = rng.standard_normal((4, 3, 7)).astype(np.float32)
    g = np.abs(rng.standard_normal((4, 1, 1))).astype(np.float32) + 0.1
    folded = weights_mod.fold_weight_norm(g, v)
    expected = g * v / np.linalg.norm(v.reshape(4, -1), axis=1).reshape(4, 1, 1)
    np.testing.assert_allclose(folded, expected, rtol=1e-6, atol=1e-6)


def test_build_rejects_unsupported_requests(tmp_path: Path) -> None:
    base = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="irodori_tts",
        task="text_to_speech",
        precision="fp32",
    )
    with pytest.raises(ValueError, match="fp16 and fp32 precision"):
        model_mod.build(BuildRequest(**{**base, "precision": "bf16"}), None)
    with pytest.raises(ValueError, match="single-device"):
        model_mod.build(BuildRequest(**{**base, "tensor_parallel_size": 2}), None)
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        model_mod.build(BuildRequest(**{**base, "dynamic_kv_cache": True}), None)
    with pytest.raises(ValueError, match="quantization"):
        model_mod.build(BuildRequest(**{**base, "quantization": "fp8"}), None)

    # Oversized checkpoint caption length must be rejected instead of silently capped to 256.
    oversized_dir = tmp_path / "oversized"
    oversized_dir.mkdir()
    _write_minimal_safetensors(
        oversized_dir / "model.safetensors",
        {
            "config_json": json.dumps(
                {
                    "flow_parameterization": "rf_velocity",
                    "latent_dim": 32,
                    "model_dim": 1280,
                    "num_layers": 12,
                    "num_heads": 20,
                    "use_duration_predictor": True,
                    "max_voice_len": 2048,
                    "max_style_len": 256,
                }
            ),
            "text_encoder_config_json": json.dumps(cfg_mod.DEFAULT_MODERNBERT_CONFIG),
        },
    )
    with pytest.raises(ValueError, match="aggregate live KV"):
        model_mod.build(BuildRequest(**{**base, "model_dir": oversized_dir}), None)


def test_manifest_pins_both_40_char_shas_and_external_codec() -> None:
    from tools import community_gpu_ci

    manifest = test_e2e.MANIFEST
    assert "hf_id" not in manifest
    by_path = {entry["path"]: entry["url"] for entry in manifest["external_files"]}
    assert by_path == test_e2e._expected_external_files()
    assert len(support.CHECKPOINT_COMMIT_SHA) == 40
    assert len(support.CODEC_COMMIT_SHA) == 40

    repo_root = Path(__file__).resolve().parents[3]
    plan = community_gpu_ci.family_plan(repo_root, "irodori_tts")
    assert plan.checkpoints == ()
    assert dict(plan.external_files) == test_e2e._expected_external_files()


def test_e2e_selection_scope() -> None:
    def _cfg(model: str, testcase: str):
        values = {
            "--e2e-model": [model],
            "--e2e-testcase": [testcase],
            "--e2e-models-file": None,
        }
        return SimpleNamespace(getoption=values.__getitem__)

    assert test_e2e._selected_cases(_cfg("pocket_tts", "irodori-tts-v5-small-fp32-plain")) == []
    assert test_e2e._selected_cases(_cfg("irodori_tts", "irodori-tts-v5-small-fp32-plain")) == [
        "irodori-tts-v5-small-fp32-plain"
    ]
    assert test_e2e._selected_cases(
        _cfg("irodori-tts-v5-small-fp32", "irodori-tts-v5-small-fp32-tagged")
    ) == ["irodori-tts-v5-small-fp32-tagged"]
    # Selecting one testcase via --e2e-model and a different testcase via --e2e-testcase must fail.
    with pytest.raises(pytest.UsageError, match="No Irodori-TTS E2E case"):
        test_e2e._selected_cases(
            _cfg("irodori-tts-v5-small-fp32-plain", "irodori-tts-v5-small-fp32-tagged")
        )
    with pytest.raises(pytest.UsageError, match="No Irodori-TTS E2E case"):
        test_e2e._selected_cases(_cfg("irodori_tts", "nonexistent-case"))

    # Verify pytest actually invokes families/irodori_tts/tests/conftest.py on unknown testcase-only CLI.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-p",
            "no:cacheprovider",
            str(Path(__file__).resolve().parent / "test_e2e.py"),
            "--e2e-testcase",
            "nonexistent-case",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(pytest.ExitCode.USAGE_ERROR), proc.stdout + proc.stderr
    assert "nonexistent-case" in (proc.stdout + proc.stderr)


def test_load_tokenizer_json_validates_unigram_and_size(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    tok_path = tok_dir / "tokenizer.json"
    mcfg = cfg_mod.parse_irodori_config(
        {
            "flow_parameterization": "rf_velocity",
            "latent_dim": 8,
            "model_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "text_vocab_size": 3,
            "text_special_tokens": ["<whisper>", "</whisper>"],
            "use_duration_predictor": True,
        }
    )
    bcfg = cfg_mod.parse_modernbert_config(
        {
            **cfg_mod.DEFAULT_MODERNBERT_CONFIG,
            "vocab_size": 5,
            "bos_token_id": 1,
            "pad_token_id": 2,
        }
    )
    payload = {
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": False,
            "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["a", -1.0]],
        },
        "added_tokens": [
            {"id": 3, "content": "<whisper>"},
            {"id": 4, "content": "</whisper>"},
        ],
    }
    tok_path.write_text(json.dumps(payload), encoding="utf-8")
    raw, unk_id = model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)
    assert unk_id == 0
    assert json.loads(raw.decode("utf-8"))["model"]["type"] == "Unigram"

    # Swapped tag IDs must be rejected.
    swapped = {
        **payload,
        "added_tokens": [
            {"id": 3, "content": "</whisper>"},
            {"id": 4, "content": "<whisper>"},
        ],
    }
    tok_path.write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError, match="added_tokens"):
        model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # Added token reusing a base vocabulary ID with a different spelling must be rejected.
    conflicting_base = {
        **payload,
        "added_tokens": [
            {"id": 1, "content": "<not_bos>"},
            {"id": 3, "content": "<whisper>"},
            {"id": 4, "content": "</whisper>"},
        ],
    }
    tok_path.write_text(json.dumps(conflicting_base), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with base"):
        model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # byte_fallback=true without all 256 byte tokens must be rejected.
    incomplete_bf = {
        **payload,
        "model": {**payload["model"], "byte_fallback": True},
    }
    tok_path.write_text(json.dumps(incomplete_bf), encoding="utf-8")
    with pytest.raises(ValueError, match="byte_fallback=true"):
        model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # Unsupported normalizer, padding, truncation, pre_tokenizer, and added_tokens flags must be rejected.
    for bad_patch, pattern in (
        ({"normalizer": {"type": "NFC"}}, "normalizer"),
        ({"padding": {"direction": "Right"}}, "padding"),
        ({"truncation": {"max_length": 16}}, "truncation"),
        ({"pre_tokenizer": {"type": "Whitespace"}}, "Metaspace"),
        (
            {"pre_tokenizer": {"type": "Metaspace", "prepend_scheme": "sometimes"}},
            "prepend_scheme",
        ),
        (
            {
                "added_tokens": [
                    {"id": 3, "content": "<whisper>", "lstrip": True},
                    {"id": 4, "content": "</whisper>"},
                ]
            },
            "lstrip",
        ),
    ):
        tok_path.write_text(json.dumps({**payload, **bad_patch}), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # Lowercase hex byte fallback token (<0xc3>) must not count toward canonical 256 byte table.
    mcfg_bf = cfg_mod.parse_irodori_config(
        {
            "flow_parameterization": "rf_velocity",
            "latent_dim": 8,
            "model_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "text_vocab_size": 257,
            "text_special_tokens": ["<whisper>", "</whisper>"],
            "use_duration_predictor": True,
        }
    )
    bcfg_bf = cfg_mod.parse_modernbert_config(
        {
            **cfg_mod.DEFAULT_MODERNBERT_CONFIG,
            "vocab_size": 259,
            "bos_token_id": 1,
            "pad_token_id": 2,
        }
    )
    lower_vocab = [["<unk>", 0.0]] + [
        ["<0xc3>" if b == 0xC3 else f"<0x{b:02X}>", 0.0] for b in range(256)
    ]
    lower_payload = {
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": True,
            "vocab": lower_vocab,
        },
        "added_tokens": [
            {"id": 257, "content": "<whisper>"},
            {"id": 258, "content": "</whisper>"},
        ],
    }
    tok_path.write_text(json.dumps(lower_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="255/256"):
        model_mod._load_tokenizer_json(tmp_path, mcfg_bf, bcfg_bf)


def test_checkpoint_reader_validates_dtypes_and_shapes(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    ckpt = tmp_path / "bad.safetensors"
    save_file(
        {
            "duration_predictor.bracket_codes": np.zeros((5,), dtype=np.int32),
            "in_proj.weight": np.zeros((32, 8), dtype=np.int32),
        },
        str(ckpt),
    )
    with weights_mod.CheckpointReader(ckpt) as reader:
        with pytest.raises(ValueError, match="non-float dtype"):
            reader.get_f32("in_proj.weight")
        with pytest.raises(ValueError, match="dtype I8"):
            reader.get_i8("duration_predictor.bracket_codes")

    # Projector hidden width must match upstream round(out_dim * ratio) with distinct dims.
    mcfg = cfg_mod.parse_irodori_config(
        {
            "flow_parameterization": "rf_velocity",
            "latent_dim": 8,
            "model_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "text_dim": 512,
            "caption_dim": 384,
            "pretrained_projector_hidden_ratio": 1.0015,
            "text_vocab_size": 16,
            "text_special_tokens": ["<whisper>", "</whisper>"],
            "use_duration_predictor": True,
        }
    )
    bcfg = cfg_mod.parse_modernbert_config(
        {
            **cfg_mod.DEFAULT_MODERNBERT_CONFIG,
            "hidden_size": 768,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "layer_types": ["full_attention"],
            "vocab_size": 18,
            "bos_token_id": 1,
            "pad_token_id": 2,
        }
    )
    specs = weights_mod._expected_checkpoint_tensors(mcfg, bcfg)
    assert specs["text_encoder.residual_up.weight"][0] == (513, 768)
    assert specs["text_encoder.residual_down.weight"][0] == (512, 513)
    assert specs["caption_encoder.residual_up.weight"][0] == (385, 768)
    assert specs["caption_encoder.residual_down.weight"][0] == (384, 385)


def test_parse_dacvae_config_computes_hop_length_and_rejects_bad_sample_rate() -> None:
    cfg = cfg_mod.parse_dacvae_config(
        {
            "kwargs": {
                "codebook_dim": 32,
                "latent_dim": 1024,
                "decoder_dim": 1536,
                "decoder_rates": [16, 10, 6, 2],
                "encoder_rates": [2, 6, 10, 16],
                "sample_rate": 48000,
            }
        }
    )
    assert cfg.hop_length == 1920
    assert cfg.sample_rate == 48000
    with pytest.raises(ValueError, match="sample_rate"):
        cfg_mod.parse_dacvae_config(
            {
                "codebook_dim": 32,
                "latent_dim": 1024,
                "decoder_dim": 1536,
                "decoder_rates": [16, 10, 6, 2],
                "sample_rate": 1000,
            }
        )


def test_pack_duration_unit_head_roundtrip() -> None:
    class _StubReader:
        def get_f32(self, key: str) -> np.ndarray:
            if key.endswith("unit_out_norm.weight"):
                return np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            if key.endswith("unit_out_proj.weight"):
                return np.array([[0.5, -0.5, 0.25, -0.25]], dtype=np.float32)
            if key.endswith("unit_out_proj.bias"):
                return np.array([2.5], dtype=np.float32)
            raise KeyError(key)

    packed = model_mod._pack_duration_unit_head(_StubReader(), 4)
    arr = np.frombuffer(packed, dtype="<f4")
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0, 4.0, 0.5, -0.5, 0.25, -0.25, 2.5])


@pytest.mark.e2e
def test_native_tokenizer_matches_hf_tokenizers(tmp_path: Path) -> None:
    import os

    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if build_dir is None:
        pytest.skip("TRTMC_NATIVE_BUILD_DIR is not set")
    assert build_dir, "TRTMC_NATIVE_BUILD_DIR is set to an empty string"
    import tokenizers

    root = Path(build_dir)
    candidates = [
        root / "test_irodori_tts_tokenizer",
        root / "families" / "irodori_tts" / "test_irodori_tts_tokenizer",
    ]
    bin_path = next((p for p in candidates if p.is_file()), None)
    assert bin_path is not None, (
        f"TRTMC_NATIVE_BUILD_DIR is set but test_irodori_tts_tokenizer not found in {candidates}"
    )

    vocab = [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["<pad>", 0.0]]
    for b in range(256):
        vocab.append([f"<0x{b:02X}>", 0.0])
    vocab.extend(
        [
            ["\u2581", -1.5],
            ["a", -1.0],
            ["b", -1.0],
            ["\u2581a", -0.8],
            ["\u2581b", -0.8],
            ["a\u2581b", -0.1],
        ]
    )
    added = [
        {
            "id": 0,
            "content": "<unk>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 266,
            "content": "<whisper>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 267,
            "content": "</whisper>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]
    for split in (False, True):
        for scheme in ("never", "first", "always"):
            for bf in (True, False):
                cfg = {
                    "version": "1.0",
                    "truncation": None,
                    "padding": None,
                    "added_tokens": added,
                    "normalizer": None,
                    "pre_tokenizer": {
                        "type": "Metaspace",
                        "replacement": "\u2581",
                        "prepend_scheme": scheme,
                        "split": split,
                    },
                    "post_processor": None,
                    "decoder": None,
                    "model": {
                        "type": "Unigram",
                        "unk_id": 0,
                        "byte_fallback": bf,
                        "vocab": vocab,
                    },
                }
                tok_file = tmp_path / f"tok_{split}_{scheme}_{bf}.json"
                tok_file.write_text(json.dumps(cfg), encoding="utf-8")
                hf_tok = tokenizers.Tokenizer.from_file(str(tok_file))
                for sample in (
                    "a b",
                    "  a  b ",
                    "<whisper>a b</whisper>!",
                    "a!?b",
                    "éa",
                ):
                    ref_ids = hf_tok.encode(sample, add_special_tokens=False).ids
                    proc = subprocess.run(
                        [str(bin_path), "--encode", str(tok_file), sample],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    got_ids = (
                        [int(x) for x in proc.stdout.strip().split()] if proc.stdout.strip() else []
                    )
                    assert got_ids == ref_ids, (
                        f"Mismatch split={split} scheme={scheme} bf={bf} sample={sample!r}: "
                        f"native={got_ids} hf={ref_ids}"
                    )

    # Explicit unsupported version ("2.0") must be rejected by both HF tokenizers and native C++.
    bad_ver_cfg = {
        "version": "2.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "never",
            "split": False,
        },
        "post_processor": None,
        "decoder": None,
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": True, "vocab": vocab},
    }
    bad_ver_raw = json.dumps(bad_ver_cfg)
    with pytest.raises(Exception, match="version"):
        tokenizers.Tokenizer.from_str(bad_ver_raw)
    bad_ver_file = tmp_path / "tok_bad_ver.json"
    bad_ver_file.write_text(bad_ver_raw, encoding="utf-8")
    bad_proc = subprocess.run(
        [str(bin_path), "--encode", str(bad_ver_file), "a b"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2 and "version" in bad_proc.stderr.lower(), (
        f"Expected native version rejection exit code 2, got rc={bad_proc.returncode} "
        f"stdout={bad_proc.stdout!r} stderr={bad_proc.stderr!r}"
    )

    # Added token reusing a base vocabulary ID with a different spelling must be rejected natively.
    conflict_cfg = {
        **bad_ver_cfg,
        "version": "1.0",
        "added_tokens": [
            {
                "id": 1,
                "content": "<wrong_bos>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            *added[1:],
        ],
    }
    conflict_file = tmp_path / "tok_conflict_base.json"
    conflict_file.write_text(json.dumps(conflict_cfg), encoding="utf-8")
    conflict_proc = subprocess.run(
        [str(bin_path), "--encode", str(conflict_file), "<wrong_bos>a"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert conflict_proc.returncode == 2 and "base vocabulary" in conflict_proc.stderr.lower(), (
        f"Expected native conflicting-base-ID rejection exit code 2, got rc={conflict_proc.returncode} "
        f"stdout={conflict_proc.stdout!r} stderr={conflict_proc.stderr!r}"
    )


def test_reference_restores_tf32_flags_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from . import reference as ref_mod

    observed: list[tuple[bool, bool]] = []

    def _failing_impl(*args, **kwargs):
        observed.append(
            (
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
            )
        )
        raise RuntimeError("injected failure")

    monkeypatch.setattr(ref_mod, "_run_reference_impl", _failing_impl)

    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises(RuntimeError, match="injected failure"):
            ref_mod.run_reference(tmp_path, tmp_path / "missing.pt", "hello")
        assert observed == [(False, False)]
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn


def test_staged_external_files_satisfy_support_describe(tmp_path: Path) -> None:
    from tensorrt_model_connect.model_support import load_model_metadata

    raw_model = {
        "flow_parameterization": "rf_velocity",
        "latent_dim": 32,
        "model_dim": 1280,
        "num_layers": 12,
        "num_heads": 20,
        "mlp_ratio": 2.875,
        "text_vocab_size": 102400,
        "text_special_tokens": list(cfg_mod.V5_TEXT_SPECIAL_TOKENS),
        "use_duration_predictor": True,
        "sampling": {"max_clip_frames": 1500, "min_frames": 25},
    }
    manifest = json.loads(
        (
            Path(__file__).resolve().parent / "manifests" / "irodori-tts-v5-small-fp32.json"
        ).read_text(encoding="utf-8")
    )
    for entry in manifest["external_files"]:
        target = tmp_path / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["path"] == "model.safetensors":
            _write_minimal_safetensors(
                target,
                {
                    "config_json": json.dumps(raw_model),
                    "text_encoder_config_json": json.dumps(cfg_mod.DEFAULT_MODERNBERT_CONFIG),
                },
            )
        else:
            target.write_bytes(b"stub")
    assert not (tmp_path / "config.json").exists()
    assert not (tmp_path / "model_index.json").exists()
    desc = support.describe(load_model_metadata(tmp_path))
    assert desc is not None
    assert desc.tasks == ("text_to_speech",)
    assert desc.default_precision == "fp16"


def test_tokenizer_rejects_trailing_newline_byte_token_and_added_unk_id(tmp_path: Path) -> None:
    mcfg = cfg_mod.parse_irodori_config(
        {
            "flow_parameterization": "rf_velocity",
            "latent_dim": 8,
            "model_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "text_vocab_size": 260,
            "text_special_tokens": ["<whisper>", "</whisper>"],
            "use_duration_predictor": True,
        }
    )
    bcfg = cfg_mod.parse_modernbert_config(
        {
            **cfg_mod.DEFAULT_MODERNBERT_CONFIG,
            "vocab_size": 262,
            "bos_token_id": 1,
            "pad_token_id": 3,
        }
    )
    vocab = [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["<pad>", 0.0]]
    for b in range(256):
        vocab.append([f"<0x{b:02X}>", 0.0])
    added = [
        {"id": 260, "content": "<whisper>"},
        {"id": 261, "content": "</whisper>"},
    ]
    base_tok = {
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "never",
            "split": True,
        },
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": True, "vocab": vocab},
    }
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()

    # Trailing newline on a byte token must not match _BYTE_TOKEN_RE.
    bad_byte = json.loads(json.dumps(base_tok))
    bad_byte["model"]["vocab"][4][0] = "<0x00>\n"
    (tok_dir / "tokenizer.json").write_text(json.dumps(bad_byte), encoding="utf-8")
    with pytest.raises(ValueError, match="255/256 byte tokens"):
        model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # unk_id pointing to an added scope token (>= base text_vocab_size) must fail.
    bad_unk = json.loads(json.dumps(base_tok))
    bad_unk["model"]["unk_id"] = 260
    (tok_dir / "tokenizer.json").write_text(json.dumps(bad_unk), encoding="utf-8")
    with pytest.raises(ValueError, match="unk_id"):
        model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)

    # Empty scope tag pair ("<>", "</>") must be rejected before compiling any engines.
    empty_scope_mcfg = cfg_mod.parse_irodori_config(
        {
            "flow_parameterization": "rf_velocity",
            "latent_dim": 8,
            "model_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "text_vocab_size": 260,
            "text_special_tokens": ["<>", "</>"],
            "use_duration_predictor": True,
        }
    )
    empty_scope_tok = json.loads(json.dumps(base_tok))
    empty_scope_tok["added_tokens"] = [{"id": 260, "content": "<>"}, {"id": 261, "content": "</>"}]
    (tok_dir / "tokenizer.json").write_text(json.dumps(empty_scope_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid scope token pair"):
        model_mod._load_tokenizer_json(tmp_path, empty_scope_mcfg, bcfg)

    # Tokenizer JSON version must be omitted or "1.0", matching Hugging Face Tokenizer.from_str.
    ok_ver_tok = json.loads(json.dumps(base_tok))
    ok_ver_tok["version"] = "1.0"
    (tok_dir / "tokenizer.json").write_text(json.dumps(ok_ver_tok), encoding="utf-8")
    _, unk_id = model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)
    assert unk_id == 0
    for bad_ver in ("2.0", None, 1):
        bad_ver_tok = json.loads(json.dumps(base_tok))
        bad_ver_tok["version"] = bad_ver
        raw_bad = json.dumps(bad_ver_tok)
        (tok_dir / "tokenizer.json").write_text(raw_bad, encoding="utf-8")
        with pytest.raises(ValueError, match="version"):
            model_mod._load_tokenizer_json(tmp_path, mcfg, bcfg)
        try:
            import tokenizers
        except ImportError:
            pass
        else:
            hf_bad = {
                "truncation": None,
                "padding": None,
                "normalizer": None,
                "post_processor": None,
                "decoder": None,
                **bad_ver_tok,
                "added_tokens": [],
            }
            with pytest.raises(Exception):
                tokenizers.Tokenizer.from_str(json.dumps(hf_bad))


def test_checkpoint_reader_reads_bf16_and_fold_weight_norm_small_and_zero(tmp_path: Path) -> None:
    import ml_dtypes

    bf16_vals = np.array([1.0, -2.5, 0.25, 4.0], dtype=ml_dtypes.bfloat16)
    raw_bytes = bf16_vals.tobytes()
    header = {
        "__metadata__": {},
        "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, len(raw_bytes)]},
    }
    hdr = json.dumps(header).encode("utf-8")
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw_bytes)

    with weights_mod.CheckpointReader(ckpt) as reader:
        got = reader.get_f32("w")
    np.testing.assert_allclose(got, np.array([[1.0, -2.5], [0.25, 4.0]], dtype=np.float32))

    # Small nonzero channel norm must not be damped by a 1e-12 floor; zero norm must fail.
    g = np.array([[[1.0]], [[2.0]]], dtype=np.float32)
    v = np.array([[[1e-13, 0.0]], [[3.0, 4.0]]], dtype=np.float32)
    folded = weights_mod.fold_weight_norm(g, v)
    np.testing.assert_allclose(folded[0, 0], np.array([1.0, 0.0], dtype=np.float32), rtol=1e-6)
    np.testing.assert_allclose(folded[1, 0], np.array([1.2, 1.6], dtype=np.float32), rtol=1e-6)

    with pytest.raises(ValueError, match="Zero or non-finite"):
        weights_mod.fold_weight_norm(
            np.array([[[1.0]]], dtype=np.float32), np.array([[[0.0, 0.0]]], dtype=np.float32)
        )


def test_reference_fallbacks_rounding_and_suffix_trimming() -> None:
    torch = pytest.importorskip("torch")
    from . import reference as ref_mod

    # Omitted text_special_tokens and text_encoder_config_json fall back to v5 defaults.
    assert ref_mod._resolve_text_special_tokens({}) == list(cfg_mod.V5_TEXT_SPECIAL_TOKENS)
    assert ref_mod._resolve_text_special_tokens({"text_special_tokens": ["<a>", "</a>"]}) == [
        "<a>",
        "</a>",
    ]
    assert ref_mod._resolve_modernbert_config({}) == cfg_mod.DEFAULT_MODERNBERT_CONFIG
    assert (
        ref_mod._resolve_modernbert_config({"text_encoder_config_json": '{"hidden_size": 64}'})[
            "hidden_size"
        ]
        == 64
    )
    # Explicit null special tokens or empty text_encoder_config_json must be rejected.
    with pytest.raises(ValueError, match="text_special_tokens"):
        ref_mod._resolve_text_special_tokens({"text_special_tokens": None})
    with pytest.raises(ValueError, match="text_encoder_config_json"):
        ref_mod._resolve_modernbert_config({"text_encoder_config_json": ""})

    # Checkpoint tensor conversion promotes floating dtypes to FP32, keeps int8, rejects non-finite.
    converted = ref_mod._convert_checkpoint_tensors(
        {
            "w_bf16": torch.tensor([1.0, -2.5], dtype=torch.bfloat16),
            "w_fp16": torch.tensor([0.5, 1.5], dtype=torch.float16),
            "w_fp64": torch.tensor([0.25, -0.75], dtype=torch.float64),
            "brackets": torch.tensor([0, 1, -1], dtype=torch.int8),
        },
        torch.device("cpu"),
    )
    assert converted["w_bf16"].dtype == torch.float32
    assert converted["w_fp16"].dtype == torch.float32
    assert converted["w_fp64"].dtype == torch.float32
    assert converted["brackets"].dtype == torch.int8
    with pytest.raises(ValueError, match="Non-finite"):
        ref_mod._convert_checkpoint_tensors(
            {"bad": torch.tensor([1e308], dtype=torch.float64)}, torch.device("cpu")
        )

    # Native-equivalent half-up rounding (manual + automatic) and pre-multiplication overflow clamp.
    assert (
        ref_mod._manual_target_samples(
            1.0, sample_rate=48000, min_frames=25, max_frames=1500, hop_length=1920
        )
        == 48000
    )
    # 48562.5 is exact in binary (48562.5 / 48000 = 1.01171875); Python round() gives 48562,
    # native std::llround gives 48563.
    assert (
        ref_mod._manual_target_samples(
            48562.5 / 48000.0, sample_rate=48000, min_frames=25, max_frames=1500, hop_length=1920
        )
        == 48563
    )
    assert (
        ref_mod._manual_target_samples(
            1e308, sample_rate=48000, min_frames=25, max_frames=1500, hop_length=1920
        )
        == 1500 * 1920
    )
    # Automatic duration tie above min_frames: 26.5 -> 27 (half-up, matching native std::llround).
    assert ref_mod._auto_duration_frames(26.5, min_frames=25, max_frames=1500) == 27
    assert (
        ref_mod._auto_duration_frames(1e308, min_frames=25, max_frames=1500, duration_scale=10.0)
        == 1500
    )

    # Flattening trims only trailing flat suffix, keeping speech after an internal pause and
    # preserving an active final frame without zero-padding dilution.
    single_tail = torch.zeros((55, 4), dtype=torch.float32)
    single_tail[:30, 0] = 1.0
    single_tail[:30, 1] = -1.0
    assert ref_mod._find_flattening_point(single_tail, window=20) == 30

    paused = torch.zeros((80, 4), dtype=torch.float32)
    paused[:20, 0] = 1.0
    paused[:20, 1] = -1.0
    paused[40:60, 0] = 1.0
    paused[40:60, 1] = -1.0
    assert ref_mod._find_flattening_point(paused, window=20) == 60

    final_active = torch.zeros((31, 4), dtype=torch.float32)
    final_active[30] = torch.tensor([0.2, -0.2, 0.2, -0.2], dtype=torch.float32)
    assert ref_mod._find_flattening_point(final_active, window=20) == 31

    # Short active frame (+/-0.2) followed by 19 zero frames has window stdev ~0.045 (< 0.05),
    # so per-frame quietness must preserve frame 10 and trim only frames 11..29.
    short_active_tail = torch.zeros((30, 4), dtype=torch.float32)
    short_active_tail[10] = torch.tensor([0.2, -0.2, 0.2, -0.2], dtype=torch.float32)
    assert ref_mod._find_flattening_point(short_active_tail, window=20) == 11

    # Non-finite duration predictor outputs (NaN logits, scope alpha, or unit logit) must raise
    # instead of being masked by scope-rate clamping or max(0.0, total).
    dp = "duration_predictor"
    brackets = torch.zeros((8,), dtype=torch.int8)
    brackets[2] = 0x05  # open + inside_after
    brackets[3] = 0x02  # close_first
    base_dp_sd = {
        f"{dp}.bracket_codes": brackets,
        f"{dp}.null_speaker": torch.zeros((2,), dtype=torch.float32),
        f"{dp}.token_input_proj.weight": torch.zeros((2, 2), dtype=torch.float32),
        f"{dp}.token_input_proj.bias": torch.zeros((2,), dtype=torch.float32),
        f"{dp}.token_out_norm.weight": torch.ones((2,), dtype=torch.float32),
        f"{dp}.token_out_proj.weight": torch.zeros((1, 2), dtype=torch.float32),
        f"{dp}.token_out_proj.bias": torch.zeros((1,), dtype=torch.float32),
        f"{dp}.scope_rate_norm.weight": torch.ones((2,), dtype=torch.float32),
        f"{dp}.scope_rate_out_proj.weight": torch.zeros((1, 2), dtype=torch.float32),
        f"{dp}.scope_rate_out_proj.bias": torch.zeros((1,), dtype=torch.float32),
        f"{dp}.unit_out_norm.weight": torch.ones((2,), dtype=torch.float32),
        f"{dp}.unit_out_proj.weight": torch.zeros((1, 2), dtype=torch.float32),
        f"{dp}.unit_out_proj.bias": torch.zeros((1,), dtype=torch.float32),
    }
    dp_cfg = {
        "duration_layers": 0,
        "text_vocab_size": 6,
        "text_special_tokens": ["<fast>", "</fast>"],
    }
    for bad_key in (
        f"{dp}.token_out_proj.bias",
        f"{dp}.scope_rate_out_proj.bias",
        f"{dp}.unit_out_proj.bias",
    ):
        bad_sd = {**base_dp_sd, bad_key: torch.tensor([float("nan")], dtype=torch.float32)}
        with pytest.raises(ValueError, match="Non-finite duration"):
            ref_mod._predict_duration_frames(
                bad_sd,
                dp_cfg,
                torch.zeros((1, 5, 2), dtype=torch.float32),
                [6, 1, 2, 3, 7],
                torch.zeros((1, 2), dtype=torch.float32),
                torch.zeros((1, 2), dtype=torch.float32),
            )


def test_dacvae_conv_weight_completeness_and_ambiguity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from . import reference as ref_mod

    def _make_dacvae_payload(*, use_weight_norm: bool) -> dict:
        meta = {
            "kwargs": {
                "codebook_dim": 2,
                "latent_dim": 4,
                "decoder_dim": 8,
                "decoder_rates": [2],
                "sample_rate": 48000,
            }
        }
        sd: dict[str, torch.Tensor] = {}

        def _add_conv(prefix: str, shape: tuple[int, int, int], bias_len: int) -> None:
            w = torch.full(shape, 0.1, dtype=torch.float32)
            if use_weight_norm:
                norm = torch.linalg.vector_norm(w, dim=(1, 2), keepdim=True)
                sd[f"{prefix}.weight_g"] = norm.clone()
                sd[f"{prefix}.weight_v"] = w.clone()
            else:
                sd[f"{prefix}.weight"] = w
            sd[f"{prefix}.bias"] = torch.zeros((bias_len,), dtype=torch.float32)

        _add_conv("quantizer.out_proj", (4, 2, 1), 4)
        _add_conv("decoder.model.0", (8, 4, 7), 8)
        sd["decoder.model.1.block.0.alpha"] = torch.ones((1, 8, 1), dtype=torch.float32)
        _add_conv("decoder.model.1.block.1", (8, 4, 4), 4)
        for ru_idx in (4, 5, 8):
            rp = f"decoder.model.1.block.{ru_idx}.block"
            sd[f"{rp}.0.alpha"] = torch.ones((1, 4, 1), dtype=torch.float32)
            _add_conv(f"{rp}.1", (4, 4, 7), 4)
            sd[f"{rp}.2.alpha"] = torch.ones((1, 4, 1), dtype=torch.float32)
            _add_conv(f"{rp}.3", (4, 4, 1), 4)
        sd["decoder.wm_model.encoder_block.pre.0.alpha"] = torch.ones(
            (1, 4, 1), dtype=torch.float32
        )
        _add_conv("decoder.wm_model.encoder_block.pre.1", (1, 4, 7), 1)
        return {"metadata": meta, "state_dict": sd}

    latents = torch.zeros((1, 2, 3), dtype=torch.float32)
    # Both complete weight_norm and complete plain-weight checkpoints must load in builder and ref.
    for tag, use_wn in (("wn", True), ("plain", False)):
        ckpt = tmp_path / f"dacvae_{tag}.pth"
        torch.save(_make_dacvae_payload(use_weight_norm=use_wn), ckpt)
        codec_cfg, loaded = weights_mod.load_dacvae_decoder_weights(ckpt)
        assert codec_cfg.hop_length == 2
        assert loaded["stage.1.up.weight"].shape == (8, 4, 4)
        pcm = ref_mod._decode_dacvae(ckpt, latents, torch.device("cpu"))
        assert pcm.ndim == 1 and pcm.size > 0 and np.isfinite(pcm).all()

    # Plain weight + stray weight_g (incomplete), stray weight_v only (incomplete), and
    # plain weight + both weight_g/weight_v (ambiguous) must fail in BOTH builder and reference.
    for label, mutate, pattern in (
        (
            "plain_plus_g",
            lambda sd: sd.__setitem__(
                "quantizer.out_proj.weight_g", torch.ones((4, 1, 1), dtype=torch.float32)
            ),
            "Incomplete weight_norm",
        ),
        (
            "plain_plus_v",
            lambda sd: sd.__setitem__(
                "decoder.model.1.block.1.weight_v", torch.ones((8, 4, 4), dtype=torch.float32)
            ),
            "Incomplete weight_norm",
        ),
        (
            "ambiguous_both",
            lambda sd: (
                sd.__setitem__(
                    "quantizer.out_proj.weight_g", torch.ones((4, 1, 1), dtype=torch.float32)
                ),
                sd.__setitem__(
                    "quantizer.out_proj.weight_v", torch.ones((4, 2, 1), dtype=torch.float32)
                ),
            ),
            "Ambiguous DACVAE",
        ),
    ):
        payload = _make_dacvae_payload(use_weight_norm=False)
        mutate(payload["state_dict"])
        bad_ckpt = tmp_path / f"dacvae_{label}.pth"
        torch.save(payload, bad_ckpt)
        with pytest.raises(ValueError, match=pattern):
            weights_mod.load_dacvae_decoder_weights(bad_ckpt)
        with pytest.raises(ValueError, match=pattern):
            ref_mod._decode_dacvae(bad_ckpt, latents, torch.device("cpu"))


def test_conftest_testcase_collection_single_and_multi_family(tmp_path: Path) -> None:
    from .conftest import pytest_collection_modifyitems

    def _cfg(testcases):
        opts = {"--e2e-model": [], "--e2e-models-file": None, "--e2e-testcase": testcases}
        return SimpleNamespace(getoption=lambda key: opts.get(key))

    def _item(
        path: Path,
        case_name: str,
        *,
        skipped: bool = False,
        extra_params: dict | None = None,
        call_id: str | None = None,
        originalname: str = "test_independent_reference_e2e",
    ):
        params = {"case_name": case_name, **(extra_params or {})}
        return SimpleNamespace(
            path=path,
            originalname=originalname,
            callspec=SimpleNamespace(params=params, id=call_id or case_name),
            get_closest_marker=lambda name: object() if (skipped and name == "skip") else None,
        )

    own_e2e = Path(__file__).resolve().parent / "test_e2e.py"
    sibling_e2e = tmp_path / "other_family" / "tests" / "test_e2e.py"
    renamed_e2e = tmp_path / "other_family" / "tests" / "e2e_suite.py"

    # Multi-family collection never interferes with sibling families regardless of their naming/param style.
    pytest_collection_modifyitems(
        _cfg(["other-case"]),
        [_item(renamed_e2e, "ignored", originalname="test_custom_sibling_runner")],
    )
    pytest_collection_modifyitems(
        _cfg(["other-case"]),
        [
            _item(sibling_e2e, "other-case", originalname="test_sibling_e2e"),
            _item(own_e2e, "irodori-tts-v5-small-fp32-plain", skipped=True),
        ],
    )
    # Single-family collection: matching unskipped Irodori-TTS E2E item passes.
    pytest_collection_modifyitems(
        _cfg(["irodori-tts-v5-small-fp32-plain"]),
        [_item(own_e2e, "irodori-tts-v5-small-fp32-plain")],
    )
    # Unrelated helper function in families/irodori_tts/tests/ must NOT satisfy --e2e-testcase.
    with pytest.raises(pytest.UsageError, match="helper-case"):
        pytest_collection_modifyitems(
            _cfg(["helper-case"]),
            [_item(own_e2e, "helper-case", originalname="test_helper_validation")],
        )
    # Unrelated string parameter or generated pytest ID must NOT satisfy --e2e-testcase.
    with pytest.raises(pytest.UsageError, match="typo-param"):
        pytest_collection_modifyitems(
            _cfg(["typo-param"]),
            [
                _item(
                    own_e2e,
                    "irodori-tts-v5-small-fp32-plain",
                    extra_params={"unrelated": "typo-param"},
                    call_id="typo-id",
                )
            ],
        )
    with pytest.raises(pytest.UsageError, match="typo-id"):
        pytest_collection_modifyitems(
            _cfg(["typo-id"]),
            [
                _item(
                    own_e2e,
                    "irodori-tts-v5-small-fp32-plain",
                    extra_params={"unrelated": "value"},
                    call_id="typo-id",
                )
            ],
        )
    # Single-family collection with skipped or missing testcase raises UsageError.
    with pytest.raises(pytest.UsageError, match="irodori-tts-v5-small-fp32-plain"):
        pytest_collection_modifyitems(
            _cfg(["irodori-tts-v5-small-fp32-plain"]),
            [_item(own_e2e, "irodori-tts-v5-small-fp32-plain", skipped=True)],
        )
    with pytest.raises(pytest.UsageError, match="bogus-case"):
        pytest_collection_modifyitems(_cfg(["bogus-case"]), [])


def test_e2e_verify_pinned_assets_validates_size_and_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import struct
    import zipfile

    from . import test_e2e as e2e_mod

    (tmp_path / "tokenizer").mkdir()
    st_hdr = b'{"__metadata__":{}}'
    codec_path = tmp_path / support.CODEC_WEIGHTS_FILE
    with zipfile.ZipFile(codec_path, "w") as zf:
        zf.writestr("archive/data.pkl", b"ok")
    codec_bytes = codec_path.read_bytes()

    sample_contents = {
        "model.safetensors": struct.pack("<Q", len(st_hdr)) + st_hdr,
        "architecture.svg": b"<svg></svg>",
        "tokenizer/tokenizer.json": b'{"version":"1.0","model":{"type":"Unigram"}}',
        "tokenizer/tokenizer_config.json": b"{}",
        support.CODEC_WEIGHTS_FILE: codec_bytes,
    }
    for rel, data in sample_contents.items():
        (tmp_path / rel).write_bytes(data)

    monkeypatch.setattr(
        e2e_mod,
        "EXPECTED_FILE_BYTES",
        {rel: len(data) for rel, data in sample_contents.items()},
    )
    obs_bytes = e2e_mod._verify_pinned_assets(tmp_path, codec_path)
    assert obs_bytes["architecture.svg"] == len(sample_contents["architecture.svg"])

    # Same-size replacement with invalid structure must be rejected.
    (tmp_path / "architecture.svg").write_bytes(b"not-an-svg!")
    with pytest.raises(ValueError, match="valid SVG"):
        e2e_mod._verify_pinned_assets(tmp_path, codec_path)
    (tmp_path / "architecture.svg").write_bytes(sample_contents["architecture.svg"])

    (tmp_path / "tokenizer" / "tokenizer.json").write_bytes(
        b'{"version":"2.0","model":{"type":"Unigram"}}'
    )
    with pytest.raises(ValueError, match="version 1.0 Unigram"):
        e2e_mod._verify_pinned_assets(tmp_path, codec_path)


def test_torch_zip_checkpoint_reader_rejects_unsafe_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    torch = pytest.importorskip("torch")
    from . import reference as ref_mod

    readers = (weights_mod.read_torch_zip_checkpoint, ref_mod._read_torch_zip_checkpoint)

    # 1. Valid archive with FP32 + BF16 + non-zero storage_offset view roundtrips cleanly.
    base = torch.arange(12, dtype=torch.float32)
    valid_path = tmp_path / "valid.pth"
    torch.save(
        {
            "metadata": {
                "kwargs": {
                    "decoder_rates": [2, 4],
                    "flag_true": True,
                    "flag_false": False,
                    "empty": None,
                }
            },
            "state_dict": {
                "fp32": base[2:8].reshape(2, 3),
                "bf16": torch.tensor([1.0, -0.5], dtype=torch.bfloat16),
                "fp64": torch.tensor([1e-50, -2.5e-50], dtype=torch.float64),
            },
        },
        valid_path,
    )
    np_payload = weights_mod.read_torch_zip_checkpoint(valid_path)
    th_payload = ref_mod._read_torch_zip_checkpoint(valid_path)
    assert np_payload["metadata"]["kwargs"] == {
        "decoder_rates": [2, 4],
        "flag_true": True,
        "flag_false": False,
        "empty": None,
    }
    assert th_payload["metadata"]["kwargs"] == np_payload["metadata"]["kwargs"]
    np.testing.assert_allclose(np_payload["state_dict"]["fp32"], base[2:8].reshape(2, 3).numpy())
    np.testing.assert_allclose(
        np.asarray(np_payload["state_dict"]["bf16"], dtype=np.float32),
        np.array([1.0, -0.5], dtype=np.float32),
    )
    assert np_payload["state_dict"]["fp64"].dtype == np.float64
    np.testing.assert_array_equal(
        np_payload["state_dict"]["fp64"], np.array([1e-50, -2.5e-50], dtype=np.float64)
    )
    assert torch.equal(th_payload["state_dict"]["fp32"], base[2:8].reshape(2, 3))
    assert th_payload["state_dict"]["bf16"].dtype == torch.bfloat16
    assert th_payload["state_dict"]["fp64"].dtype == torch.float64
    assert torch.equal(
        th_payload["state_dict"]["fp64"], torch.tensor([1e-50, -2.5e-50], dtype=torch.float64)
    )

    # 2. Non-ZIP raw pickle is rejected without ever invoking pickle.
    raw_pkl = tmp_path / "raw.pth"
    raw_pkl.write_bytes(b"\x80\x02cos\nsystem\n(X\x04\x00\x00\x00echo\ntR.")
    for reader in readers:
        with pytest.raises(ValueError, match="ZIP archive"):
            reader(raw_pkl)

    # 3. ZIP archive whose data.pkl references a disallowed global (os.system) is rejected.
    evil_zip = tmp_path / "evil.pth"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02cos\nsystem\n(X\x04\x00\x00\x00echo\ntR.")
    for reader in readers:
        with pytest.raises(ValueError, match="Disallowed global"):
            reader(evil_zip)

    # 4. Path-traversal ZIP member is rejected.
    trav_zip = tmp_path / "traversal.pth"
    with zipfile.ZipFile(trav_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsafe ZIP member path"):
            reader(trav_zip)

    # 5. Non-little-endian byteorder is rejected.
    be_zip = tmp_path / "big_endian.pth"
    with zipfile.ZipFile(be_zip, "w") as zf:
        zf.writestr("archive/byteorder", b"big")
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsupported DACVAE byteorder"):
            reader(be_zip)

    # 6. Symlink ZIP entry is rejected.
    sym_zip = tmp_path / "symlink.pth"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("archive/link")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, b"/etc/passwd")
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    for reader in readers:
        with pytest.raises(ValueError, match="Symlink entry disallowed"):
            reader(sym_zip)

    # 7. Zero-stride broadcast expansion beyond backing storage is rejected before allocation.
    broadcast_path = tmp_path / "broadcast_bomb.pth"
    tiny = torch.tensor([1.0], dtype=torch.float32)
    expanded = tiny.as_strided((1000, 1000), (0, 0))
    torch.save({"state_dict": {"bomb": expanded}}, broadcast_path)
    for reader in readers:
        with pytest.raises(ValueError, match="logical size exceeds backing storage"):
            reader(broadcast_path)

    # 8. Cumulative decoded tensor bytes across aliased views are bounded before materialization.
    alias_path = tmp_path / "alias_bomb.pth"
    shared = torch.ones((64,), dtype=torch.float32)
    torch.save(
        {"state_dict": {f"v{i}": shared.view(64) for i in range(4)}},
        alias_path,
    )
    monkeypatch.setattr(weights_mod, "_MAX_DACVAE_DECODED_BYTES", 512)
    monkeypatch.setattr(ref_mod, "_MAX_ZIP_DECODED_BYTES", 512)
    for reader in readers:
        with pytest.raises(ValueError, match="cumulative decoded tensor bytes"):
            reader(alias_path)

    # 9. Non-STORED/DEFLATED compression methods (e.g. LZMA) are rejected before decompression.
    lzma_zip = tmp_path / "lzma.pth"
    with zipfile.ZipFile(lzma_zip, "w", compression=zipfile.ZIP_LZMA) as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsupported ZIP compression method"):
            reader(lzma_zip)

    # 10. Compound (tuple) dictionary keys are rejected without hashing arbitrary graphs.
    tuple_key_zip = tmp_path / "tuple_key.pth"
    with zipfile.ZipFile(tuple_key_zip, "w") as zf:
        # Protocol 2: EMPTY_DICT, EMPTY_TUPLE, BININT1 1, SETITEM, STOP -> {(): 1}
        zf.writestr("archive/data.pkl", b"\x80\x02})K\x01s.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsupported DACVAE dictionary key type"):
            reader(tuple_key_zip)

    def _forbid_zipfile(*args: object, **kwargs: object) -> None:
        raise AssertionError("zipfile.ZipFile must not be opened when EOCD preflight fails")

    # 11. Excess ZIP entry count is rejected in EOCD validation before opening ZipFile.
    many_zip = tmp_path / "many.pth"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for i in range(5):
            zf.writestr(f"archive/f{i}", b"x")
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    monkeypatch.setattr(weights_mod, "_MAX_DACVAE_ZIP_ENTRIES", 4)
    monkeypatch.setattr(ref_mod, "_MAX_ZIP_ENTRIES", 4)
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _forbid_zipfile)
        for reader in readers:
            with pytest.raises(ValueError, match="ZIP entry count"):
                reader(many_zip)

    # 12. Oversized tokenizer.json is rejected by bounded read before decoding.
    tok_dir = tmp_path / "tok_limit"
    (tok_dir / "tokenizer").mkdir(parents=True)
    (tok_dir / "tokenizer" / "tokenizer.json").write_bytes(b"{" + b" " * 128 + b"}")
    monkeypatch.setattr(model_mod, "_MAX_TOKENIZER_JSON_BYTES", 64)
    mcfg = cfg_mod.parse_irodori_config(
        {
            "latent_dim": 4,
            "model_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "text_vocab_size": 16,
            "text_special_tokens": ["<c>", "</c>"],
            "use_duration_predictor": True,
        }
    )
    bcfg = cfg_mod.parse_modernbert_config(
        {
            "model_type": "modernbert",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 16,
            "layer_types": ["full_attention"],
        }
    )
    with pytest.raises(ValueError, match="tokenizer.json exceeds 64 byte limit"):
        model_mod._load_tokenizer_json(tok_dir, mcfg, bcfg)

    # 13. ZIP archive with trailing comment is rejected before opening ZipFile.
    comment_zip = tmp_path / "comment.pth"
    with zipfile.ZipFile(comment_zip, "w") as zf:
        zf.comment = b"trailing comment"
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _forbid_zipfile)
        for reader in readers:
            with pytest.raises(ValueError, match="comment-free ZIP archive"):
                reader(comment_zip)

    # 14. OrderedDict with non-empty iterable arguments is rejected.
    od_iter_zip = tmp_path / "od_iter.pth"
    with zipfile.ZipFile(od_iter_zip, "w") as zf:
        # Protocol 2: GLOBAL collections OrderedDict, EMPTY_LIST, TUPLE1, REDUCE, STOP
        zf.writestr("archive/data.pkl", b"\x80\x02ccollections\nOrderedDict\n]\x85R.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsupported OrderedDict arguments"):
            reader(od_iter_zip)

    # 15. Integer dictionary keys and out-of-range memo indices are rejected.
    int_key_zip = tmp_path / "int_key.pth"
    with zipfile.ZipFile(int_key_zip, "w") as zf:
        # Protocol 2: EMPTY_DICT, BININT1 7, NONE, SETITEM, STOP
        zf.writestr("archive/data.pkl", b"\x80\x02}K\x07Ns.")
    for reader in readers:
        with pytest.raises(ValueError, match="Unsupported DACVAE dictionary key type"):
            reader(int_key_zip)

    bad_memo_zip = tmp_path / "bad_memo.pth"
    with zipfile.ZipFile(bad_memo_zip, "w") as zf:
        # Protocol 2: EMPTY_DICT, LONG_BINPUT 0x100000, STOP
        zf.writestr("archive/data.pkl", b"\x80\x02}r\x00\x00\x10\x00.")
    for reader in readers:
        with pytest.raises(ValueError, match="memo index out of bounds"):
            reader(bad_memo_zip)

    # 16. Non-adjacent ZIP64 locator offset is rejected before opening ZipFile.
    bad_z64_zip = tmp_path / "bad_z64.pth"
    fake_z64_eocd = b"PK\x06\x06" + struct.pack("<QHHIIQQQQ", 44, 45, 45, 0, 0, 1, 1, 16, 0)
    fake_z64_loc = b"PK\x06\x07" + struct.pack("<IQI", 0, 0, 1)
    fake_eocd = b"PK\x05\x06" + struct.pack(
        "<HHHHIIH", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0
    )
    bad_z64_zip.write_bytes(fake_z64_eocd + b"\x00" * 16 + fake_z64_eocd + fake_z64_loc + fake_eocd)
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _forbid_zipfile)
        for reader in readers:
            with pytest.raises(ValueError, match="Unsupported or malformed ZIP64 locator"):
                reader(bad_z64_zip)

    # 17. Conflicting storage descriptor on cache hit (same key, different dtype or numel).
    def _persid_bytes(storage_cls: str, key: str, numel: int) -> bytes:
        return (
            b"("
            + b"X\x07\x00\x00\x00storage"
            + f"ctorch\n{storage_cls}\n".encode()
            + b"X"
            + struct.pack("<I", len(key))
            + key.encode()
            + b"X\x03\x00\x00\x00cpu"
            + b"K"
            + bytes([numel])
            + b"tQ"
        )

    for label, second_cls, second_numel in (
        ("dtype", "DoubleStorage", 2),
        ("numel", "FloatStorage", 1),
    ):
        conflict_zip = tmp_path / f"conflict_{label}.pth"
        pkl = (
            b"\x80\x02}X\x01\x00\x00\x00a"
            + _persid_bytes("FloatStorage", "0", 2)
            + b"sX\x01\x00\x00\x00b"
            + _persid_bytes(second_cls, "0", second_numel)
            + b"s."
        )
        with zipfile.ZipFile(conflict_zip, "w") as zf:
            zf.writestr("archive/data.pkl", pkl)
            zf.writestr("archive/data/0", np.zeros((2,), dtype="<f4").tobytes())
        for reader in readers:
            with pytest.raises(ValueError, match="Conflicting storage descriptor"):
                reader(conflict_zip)

    # 18. Understated EOCD entry count whose central directory exceeds the limit is rejected
    # before opening ZipFile.
    spoofed_zip = tmp_path / "spoofed_eocd.pth"
    raw_many = bytearray(many_zip.read_bytes())
    # Patch EOCD n_disk and n_total (at file_size - 22 + 8..12) from 6 down to 1.
    eocd_off = len(raw_many) - 22
    assert raw_many[eocd_off : eocd_off + 4] == b"PK\x05\x06"
    struct.pack_into("<HH", raw_many, eocd_off + 8, 1, 1)
    spoofed_zip.write_bytes(bytes(raw_many))
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _forbid_zipfile)
        for reader in readers:
            with pytest.raises(ValueError, match="ZIP entry count"):
                reader(spoofed_zip)

    # 19. Prepended / offset-mismatched ZIP where cd_off + cd_size != eocd_pos (which would cause
    # ZipFile to read from a different central-directory offset than preflight) is rejected before
    # opening ZipFile.
    shifted_zip = tmp_path / "shifted_cd_off.pth"
    small_zip = tmp_path / "small_valid.pth"
    with zipfile.ZipFile(small_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02}.")
    # Prepend a 16-byte prefix so EOCD shifts right by 16 while its declared cd_off stays unshifted.
    shifted_zip.write_bytes(b"0123456789abcdef" + small_zip.read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _forbid_zipfile)
        for reader in readers:
            with pytest.raises(ValueError, match="central directory offset or size"):
                reader(shifted_zip)

    # 20. Duplicate ZIP member names are rejected before indexing storage.
    import warnings

    dup_zip = tmp_path / "duplicate_member.pth"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dup_zip, "w") as zf:
            zf.writestr("archive/data.pkl", b"\x80\x02}.")
            zf.writestr("archive/data/0", np.zeros((2,), dtype="<f4").tobytes())
            zf.writestr("archive/data/0", np.ones((2,), dtype="<f4").tobytes())
    for reader in readers:
        with pytest.raises(ValueError, match="Duplicate ZIP member"):
            reader(dup_zip)


def test_loads_json_object_rejects_nonstandard_constants(tmp_path: Path) -> None:
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="non-standard JSON constant"):
            cfg_mod._loads_json_object(f'{{"x": {token}}}', "tokenizer.json")
    for raw_num in ("1e400", "-1e400"):
        with pytest.raises(ValueError, match="out-of-range JSON float"):
            cfg_mod._loads_json_object(f'{{"x": {raw_num}}}', "tokenizer.json")
    with pytest.raises(ValueError, match="out-of-range JSON integer"):
        cfg_mod._loads_json_object(f'{{"x": {1 << 70}}}', "tokenizer.json")

    # Verify the builder's tokenizer loader rejects overflowing floats even in ignored fields.
    tok_dir = tmp_path / "tok_bad_num"
    (tok_dir / "tokenizer").mkdir(parents=True)
    (tok_dir / "tokenizer" / "tokenizer.json").write_text(
        '{"version": "1.0", "extra_meta": 1e400, "model": {"type": "Unigram"}}',
        encoding="utf-8",
    )
    mcfg = cfg_mod.parse_irodori_config(
        {
            "latent_dim": 4,
            "model_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "text_vocab_size": 16,
            "text_special_tokens": ["<c>", "</c>"],
            "use_duration_predictor": True,
        }
    )
    bcfg = cfg_mod.parse_modernbert_config(
        {
            "model_type": "modernbert",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 16,
            "layer_types": ["full_attention"],
        }
    )
    with pytest.raises(ValueError, match="out-of-range JSON float"):
        model_mod._load_tokenizer_json(tok_dir, mcfg, bcfg)

    # Unpaired UTF-16 surrogates in either values or keys must be rejected, while
    # valid surrogate pairs and Japanese text remain accepted.
    with pytest.raises(ValueError, match="unpaired surrogate"):
        cfg_mod._loads_json_object(
            '{"metadata": {"bad": "\\uD800"}}',
            label="tokenizer.json",
        )
    with pytest.raises(ValueError, match="unpaired surrogate"):
        cfg_mod._loads_json_object(
            '{"metadata": {"\\uDC00": "ok"}}',
            label="tokenizer.json",
        )
    ok_parsed = cfg_mod._loads_json_object(
        '{"metadata": {"emoji": "\\uD83D\\uDE00", "jp": "こんにちは"}}',
        label="tokenizer.json",
    )
    assert ok_parsed["metadata"]["emoji"] == "\U0001f600"
    assert ok_parsed["metadata"]["jp"] == "こんにちは"


def test_e2e_checkpoint_evidence_distinguishes_verified_and_staged_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    from . import test_e2e as e2e_mod

    obs = {"model.safetensors": 123}
    monkeypatch.setattr(e2e_mod, "_verify_pinned_assets", lambda _m, _c: dict(obs))

    # Branch 1: staged local directory via TRTMC_IRODORI_TTS_MODEL_DIR.
    staged_root = tmp_path / "staged"
    for entry in e2e_mod.MANIFEST["external_files"]:
        file_path = staged_root / entry["path"]
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"stub")
    monkeypatch.setenv("TRTMC_IRODORI_TTS_MODEL_DIR", str(staged_root))
    resolved_dir, resolved_codec, staged_source, staged_obs = e2e_mod._resolve_model_and_codec()
    assert resolved_dir == staged_root.resolve()
    assert resolved_codec == staged_root.resolve() / support.CODEC_WEIGHTS_FILE
    assert staged_source == "TRTMC_IRODORI_TTS_MODEL_DIR"
    staged = e2e_mod._build_checkpoint_evidence(staged_source, staged_obs)
    assert staged["revision_verified"] is False
    assert staged["expected_hf_revision"] == support.CHECKPOINT_COMMIT_SHA
    assert "hf_revision" not in staged

    # Branch 2: Hugging Face Hub cache when TRTMC_IRODORI_TTS_MODEL_DIR is unset.
    monkeypatch.delenv("TRTMC_IRODORI_TTS_MODEL_DIR", raising=False)
    hf_dir = tmp_path / "hf_cache"
    hf_dir.mkdir()
    hf_codec = tmp_path / "hf_codec" / support.CODEC_WEIGHTS_FILE
    hf_codec.parent.mkdir(parents=True)
    hf_codec.write_bytes(b"stub")
    snapshot_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    hub_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_snapshot_download(*args: object, **kwargs: object) -> str:
        snapshot_calls.append((args, dict(kwargs)))
        return str(hf_dir)

    def _fake_hf_hub_download(*args: object, **kwargs: object) -> str:
        hub_calls.append((args, dict(kwargs)))
        return str(hf_codec)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_hub_download)
    resolved_dir, resolved_codec, verified_source, verified_obs = e2e_mod._resolve_model_and_codec()
    assert resolved_dir == hf_dir
    assert resolved_codec == hf_codec
    assert verified_source == "huggingface_hub_cache"
    assert snapshot_calls == [
        (
            (support.CHECKPOINT_REPO_ID,),
            {
                "revision": support.CHECKPOINT_COMMIT_SHA,
                "local_files_only": True,
                "token": False,
            },
        )
    ]
    assert hub_calls == [
        (
            (support.CODEC_REPO_ID, support.CODEC_WEIGHTS_FILE),
            {
                "revision": support.CODEC_COMMIT_SHA,
                "local_files_only": True,
                "token": False,
            },
        )
    ]
    verified = e2e_mod._build_checkpoint_evidence(verified_source, verified_obs)
    assert verified["revision_verified"] is True
    assert verified["hf_revision"] == support.CHECKPOINT_COMMIT_SHA
    assert "expected_hf_revision" not in verified


def test_dacvae_weight_norm_folds_extreme_fp64_scales_without_underflow_or_overflow() -> None:
    g = np.ones((2, 1, 1), dtype=np.float64)
    v_tiny = np.array([[[1e-200], [0.0]], [[0.0], [1e-200]]], dtype=np.float64)
    v_huge = np.array([[[1e200], [0.0]], [[0.0], [1e200]]], dtype=np.float64)
    expected = np.array([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=np.float32)

    np.testing.assert_allclose(
        weights_mod.fold_weight_norm(g, v_tiny), expected, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        weights_mod.fold_weight_norm(g, v_huge), expected, rtol=1e-6, atol=1e-6
    )

    with pytest.raises(ValueError, match="Zero or non-finite channel norm"):
        weights_mod.fold_weight_norm(g, np.zeros((2, 2, 1), dtype=np.float64))
    with pytest.raises(ValueError, match="Non-finite weights"):
        weights_mod.fold_weight_norm(g, np.array([[[np.inf], [0.0]], [[0.0], [1.0]]]))


def test_dacvae_weight_norm_folds_float64_before_fp32_narrowing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    # Verify DoubleStorage archive decoding preserves FP64 values (1e-50 would underflow to 0 in FP32).
    raw_fp64 = np.array([1e-50, -2.5e-50], dtype="<f8")
    fp64_zip = tmp_path / "fp64_storage.pth"
    fp64_pkl = (
        b"\x80\x02}"
        b"X\x04\x00\x00\x00fp64"
        b"ctorch._utils\n_rebuild_tensor_v2\n"
        b"("
        b"(X\x07\x00\x00\x00storage"
        b"ctorch\nDoubleStorage\n"
        b"X\x01\x00\x00\x000"
        b"X\x03\x00\x00\x00cpu"
        b"K\x02tQ"
        b"K\x00"
        b"K\x02\x85"
        b"K\x01\x85"
        b"\x89"
        b"ccollections\nOrderedDict\n)R"
        b"tR"
        b"s."
    )
    with zipfile.ZipFile(fp64_zip, "w") as zf:
        zf.writestr("archive/data.pkl", fp64_pkl)
        zf.writestr("archive/data/0", raw_fp64.tobytes())
    decoded_archive = weights_mod.read_torch_zip_checkpoint(fp64_zip)
    assert decoded_archive["fp64"].dtype == np.float64
    np.testing.assert_array_equal(decoded_archive["fp64"], raw_fp64)

    tiny_v = np.full((2, 2, 1), 1e-50, dtype=np.float64)
    g = np.full((2, 1, 1), 2.0, dtype=np.float64)

    def _conv_sd(prefix: str, shape: tuple[int, int, int], use_wn: bool = False) -> dict:
        out: dict[str, np.ndarray] = {f"{prefix}.bias": np.zeros((shape[0],), dtype=np.float32)}
        if use_wn:
            out[f"{prefix}.weight_g"] = np.full((shape[0], 1, 1), 2.0, dtype=np.float64)
            out[f"{prefix}.weight_v"] = np.full(shape, 1e-50, dtype=np.float64)
        else:
            out[f"{prefix}.weight"] = np.ones(shape, dtype=np.float32)
        return out

    sd: dict[str, np.ndarray] = {}
    sd.update(_conv_sd("quantizer.out_proj", (2, 2, 1), use_wn=True))
    sd.update(_conv_sd("decoder.model.0", (4, 2, 7)))
    sd["decoder.model.1.block.0.alpha"] = np.ones((1, 4, 1), dtype=np.float32)
    sd.update(_conv_sd("decoder.model.1.block.1", (4, 2, 4)))
    sd["decoder.model.1.block.1.bias"] = np.zeros((2,), dtype=np.float32)
    for ru in (4, 5, 8):
        rp = f"decoder.model.1.block.{ru}.block"
        sd[f"{rp}.0.alpha"] = np.ones((1, 2, 1), dtype=np.float32)
        sd.update(_conv_sd(f"{rp}.1", (2, 2, 7)))
        sd[f"{rp}.2.alpha"] = np.ones((1, 2, 1), dtype=np.float32)
        sd.update(_conv_sd(f"{rp}.3", (2, 2, 1)))
    sd["decoder.wm_model.encoder_block.pre.0.alpha"] = np.ones((1, 2, 1), dtype=np.float32)
    sd.update(_conv_sd("decoder.wm_model.encoder_block.pre.1", (1, 2, 7)))

    payload = {
        "metadata": {
            "kwargs": {
                "codebook_dim": 2,
                "latent_dim": 2,
                "decoder_dim": 4,
                "decoder_rates": [2],
                "encoder_rates": [2],
                "sample_rate": 24000,
            }
        },
        "state_dict": sd,
    }
    monkeypatch.setattr(weights_mod, "read_torch_zip_checkpoint", lambda _p: payload)
    codec_cfg, weights = weights_mod.load_dacvae_decoder_weights(tmp_path / "dummy.pth")
    assert codec_cfg.sample_rate == 24000
    assert codec_cfg.hop_length == 2
    expected = (g * (tiny_v / np.sqrt(np.sum(tiny_v * tiny_v, axis=(1, 2), keepdims=True)))).astype(
        np.float32
    )
    np.testing.assert_allclose(weights["out_proj.weight"], expected, rtol=1e-6, atol=1e-6)


def test_modernbert_config_rope_theta_and_local_attention_validation() -> None:
    import importlib.util

    # 1. Flat rope_parameters.rope_theta is unsupported (Transformers ModernBertConfig reads
    # per-layer rope_parameters or top-level global_rope_theta/local_rope_theta) and is rejected,
    # while per-layer overrides remain supported.
    flat_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    flat_raw["rope_parameters"] = {"rope_type": "default", "rope_theta": 32000.0}
    with pytest.raises(ValueError, match="unsupported keys"):
        cfg_mod.parse_modernbert_config(flat_raw)

    per_layer_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    per_layer_raw["rope_parameters"] = {
        "full_attention": {"rope_type": "default", "rope_theta": 64000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 12000.0},
    }
    per_layer_cfg = cfg_mod.parse_modernbert_config(per_layer_raw)
    assert per_layer_cfg.full_rope_theta == 64000.0
    assert per_layer_cfg.sliding_rope_theta == 12000.0

    # 2. RoPE theta values that overflow RoPE table frequencies are rejected in O(1) time even for
    # oversized head dimensions.
    tiny_theta_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    tiny_theta_raw["rope_parameters"] = {
        "full_attention": {"rope_type": "default", "rope_theta": 1e-320},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }
    with pytest.raises(ValueError, match="non-finite RoPE frequencies"):
        cfg_mod.parse_modernbert_config(tiny_theta_raw)
    oversized_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    oversized_raw["hidden_size"] = 12 * 10**9
    oversized_raw["num_attention_heads"] = 12
    assert cfg_mod.parse_modernbert_config(oversized_raw).head_dim == 10**9
    if importlib.util.find_spec("tensorrt") is not None:
        from .. import graphs as graphs_mod

        with pytest.raises(ValueError, match="Non-finite RoPE table"):
            graphs_mod._make_rope_tables(16, 64, 1e-320)
        # Sequence-length-dependent finiteness: 5e-315 is finite at 256 positions but overflows
        # at 16384 positions; config parsing allows it and _make_rope_tables validates the build's
        # selected encoder length.
        borderline_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
        borderline_raw["rope_parameters"] = {
            "full_attention": {"rope_type": "default", "rope_theta": 5e-315},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        }
        assert cfg_mod.parse_modernbert_config(borderline_raw).full_rope_theta == 5e-315
        cos_ok, sin_ok = graphs_mod._make_rope_tables(256, 64, 5e-315)
        assert np.isfinite(cos_ok).all() and np.isfinite(sin_ok).all()
        with pytest.raises(ValueError, match="Non-finite RoPE table"):
            graphs_mod._make_rope_tables(16384, 64, 5e-315)

    # 3. local_attention // 2 + 1 must fit in int32.
    overflow_window_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    overflow_window_raw["local_attention"] = 4294967294
    with pytest.raises(ValueError, match="local_attention"):
        cfg_mod.parse_modernbert_config(overflow_window_raw)

    max_window_raw = dict(cfg_mod.DEFAULT_MODERNBERT_CONFIG)
    max_window_raw["local_attention"] = 4294967292
    assert cfg_mod.parse_modernbert_config(max_window_raw).local_attention == 4294967292


def test_read_torch_zip_checkpoint_rejects_duplicate_member_names(tmp_path: Path) -> None:
    import warnings
    import zipfile

    dup_zip = tmp_path / "dup.pth"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dup_zip, "w") as zf:
            zf.writestr("archive/data.pkl", b"\x80\x02}.")
            zf.writestr("archive/data/0", b"\x00\x00\x00\x00")
            zf.writestr("archive/data/0", b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="Duplicate ZIP member"):
        weights_mod.read_torch_zip_checkpoint(dup_zip)


def test_reference_parse_dacvae_audio_params_dynamic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from . import reference as ref_mod

    payload = {"metadata": {"kwargs": {"sample_rate": 24000, "decoder_rates": [8, 4, 2]}}}
    assert ref_mod._parse_dacvae_audio_params(payload) == (24000, 64)
    # 0.05 s at 24 kHz = 1200 samples -> ceil(1200 / 64) = 19 frames (vs 48 kHz / 1920 -> 2 frames).
    assert ref_mod._resolve_manual_duration_from_payload(
        0.05, payload, min_frames=2, max_frames=100
    ) == (1200, 19)
    with pytest.raises(ValueError, match="sample_rate"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": True, "decoder_rates": [2]}}}
        )
    with pytest.raises(ValueError, match="sample_rate"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": 10**9, "decoder_rates": [2]}}}
        )
    with pytest.raises(ValueError, match="decoder_rates"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": 24000, "decoder_rates": []}}}
        )
    with pytest.raises(ValueError, match="decoder_rates"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": 24000, "decoder_rates": [128]}}}
        )
    with pytest.raises(ValueError, match="decoder_rates"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": 24000, "decoder_rates": [2] * 17}}}
        )
    with pytest.raises(ValueError, match="hop_length"):
        ref_mod._parse_dacvae_audio_params(
            {"metadata": {"kwargs": {"sample_rate": 24000, "decoder_rates": [32, 32, 32, 32]}}}
        )
    with pytest.raises(ValueError, match="decoder_rates"):
        ref_mod._decode_dacvae(
            tmp_path / "unused.pth",
            torch.zeros((1, 4, 2)),
            torch.device("cpu"),
            payload={
                "metadata": {"kwargs": {"sample_rate": 48000, "decoder_rates": [128]}},
                "state_dict": {},
            },
        )
    with pytest.raises(ValueError, match="decoded output length"):
        ref_mod._decode_dacvae(
            tmp_path / "unused.pth",
            torch.zeros((1, 4, 1025)),
            torch.device("cpu"),
            payload={
                "metadata": {"kwargs": {"sample_rate": 48000, "decoder_rates": [64, 64, 8]}},
                "state_dict": {},
            },
        )

    # Also verify run_reference itself drives manual duration from DACVAE metadata (not 48k/1920).
    import struct as _st

    model_dir = tmp_path / "tiny_model"
    (model_dir / "tokenizer").mkdir(parents=True)
    cfg = {
        "latent_dim": 4,
        "model_dim": 8,
        "num_layers": 1,
        "num_heads": 2,
        "text_dim": 8,
        "caption_dim": 8,
        "timestep_embed_dim": 8,
        "text_vocab_size": 16,
        "text_special_tokens": [],
        "use_duration_predictor": False,
        "sampling": {"min_frames": 2, "max_clip_frames": 100},
    }
    raw_tensors = {
        "text_encoder.projector.weight": np.zeros((8, 8), dtype=np.float32),
        "text_encoder.projector.bias": np.zeros((8,), dtype=np.float32),
        "text_encoder.residual_norm.weight": np.ones((8,), dtype=np.float32),
        "text_encoder.residual_up.weight": np.zeros((8, 8), dtype=np.float32),
        "text_encoder.residual_up.bias": np.zeros((8,), dtype=np.float32),
        "text_encoder.residual_down.weight": np.zeros((8, 8), dtype=np.float32),
        "text_encoder.residual_down.bias": np.zeros((8,), dtype=np.float32),
        "text_norm.weight": np.ones((8,), dtype=np.float32),
        "cond_module.0.weight": np.zeros((8, 8), dtype=np.float32),
        "cond_module.2.weight": np.zeros((8, 8), dtype=np.float32),
        "cond_module.4.weight": np.zeros((24, 8), dtype=np.float32),
        "in_proj.weight": np.zeros((8, 4), dtype=np.float32),
        "in_proj.bias": np.zeros((8,), dtype=np.float32),
        "out_norm.weight": np.ones((8,), dtype=np.float32),
        "out_proj.weight": np.zeros((4, 8), dtype=np.float32),
        "out_proj.bias": np.zeros((4,), dtype=np.float32),
        "blocks.0.attention.wq.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.wk.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.wv.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.wk_text.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.wv_text.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.q_norm.weight": np.ones((4,), dtype=np.float32),
        "blocks.0.attention.k_norm.weight": np.ones((4,), dtype=np.float32),
        "blocks.0.attention.gate.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.attention.wo.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.mlp.w1.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.mlp.w2.weight": np.zeros((8, 8), dtype=np.float32),
        "blocks.0.mlp.w3.weight": np.zeros((8, 8), dtype=np.float32),
    }
    for pref in ("blocks.0.attention_adaln", "blocks.0.mlp_adaln"):
        for part in ("shift", "scale", "gate"):
            raw_tensors[f"{pref}.{part}_down.weight"] = np.zeros((4, 8), dtype=np.float32)
            raw_tensors[f"{pref}.{part}_up.weight"] = np.zeros((8, 4), dtype=np.float32)
            raw_tensors[f"{pref}.{part}_up.bias"] = np.zeros((8,), dtype=np.float32)
    header: dict[str, object] = {
        "__metadata__": {
            "config_json": json.dumps(cfg),
            "text_backbone_config_json": json.dumps({"bos_token_id": 1}),
        }
    }
    blob = bytearray()
    for name, arr in raw_tensors.items():
        start = len(blob)
        blob.extend(arr.tobytes())
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [start, len(blob)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(
        _st.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(blob)
    )
    (model_dir / "tokenizer" / "tokenizer.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": None,
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["a", -1.0]],
                },
            }
        ),
        encoding="utf-8",
    )

    class _StubBackbone:
        def __init__(self, _cfg) -> None:
            pass

        def to(self, **_k):
            return self

        def eval(self):
            return self

        def load_state_dict(self, _sd, strict: bool = True):
            return None

        def __call__(self, *, input_ids, attention_mask):
            return type(
                "_Out",
                (),
                {
                    "last_hidden_state": torch.zeros(
                        (1, input_ids.shape[1], 8), device=input_ids.device
                    )
                },
            )()

    monkeypatch.setattr(ref_mod, "ModernBertConfig", lambda **kw: type("_Cfg", (), kw)())
    monkeypatch.setattr(ref_mod, "ModernBertModel", _StubBackbone)
    zip_loads = 0

    def _stub_read_zip(_p):
        nonlocal zip_loads
        zip_loads += 1
        return payload

    seen_payloads: list[object] = []

    def _stub_decode(_p, latents, _dev, payload=None):
        seen_payloads.append(payload)
        return np.zeros((latents.shape[2] * 64,), dtype=np.float32)

    monkeypatch.setattr(ref_mod, "_read_torch_zip_checkpoint", _stub_read_zip)
    monkeypatch.setattr(ref_mod, "_decode_dacvae", _stub_decode)
    pcm, diag = ref_mod.run_reference(
        model_dir,
        tmp_path / "codec.pth",
        "a",
        num_steps=1,
        seconds=0.05,
    )
    assert zip_loads == 1
    assert seen_payloads == [payload]
    assert diag["num_frames"] == 19
    assert diag["num_samples"] == 1200
    assert pcm.shape == (1200,)

    # Verify run_reference enforces the decoded sample budget BEFORE allocating noise or denoising.
    noise_called = False

    def _forbid_noise(*_a, **_k):
        nonlocal noise_called
        noise_called = True
        raise AssertionError("_splitmix64_noise should not run when sample budget is exceeded")

    big_payload = {"metadata": {"kwargs": {"sample_rate": 48000, "decoder_rates": [64, 64, 6]}}}
    monkeypatch.setattr(ref_mod, "_read_torch_zip_checkpoint", lambda _p: big_payload)
    monkeypatch.setattr(ref_mod, "_splitmix64_noise", _forbid_noise)
    # Requested 16,777,200 samples fits _MAX_DACVAE_DECODE_SAMPLES (16,777,216), while
    # 683 padded frames * 24,576 hop = 16,785,408 exceeds it; must fail before _splitmix64_noise.
    assert round(349.525 * 48000) <= ref_mod._MAX_DACVAE_DECODE_SAMPLES < 683 * (64 * 64 * 6)
    big_cfg = dict(cfg, sampling={"min_frames": 1, "max_clip_frames": 1000})
    big_header = dict(header)
    big_header["__metadata__"] = {
        "config_json": json.dumps(big_cfg),
        "text_backbone_config_json": json.dumps({"bos_token_id": 1}),
    }
    big_hdr_bytes = json.dumps(big_header).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(
        _st.pack("<Q", len(big_hdr_bytes)) + big_hdr_bytes + bytes(blob)
    )
    with pytest.raises(ValueError, match="decoded output length"):
        ref_mod.run_reference(
            model_dir,
            tmp_path / "codec.pth",
            "a",
            num_steps=1,
            seconds=349.525,
        )
    assert not noise_called

    # Verify ModernBERT config bounds reject oversized or mismatched backbone metadata.
    with pytest.raises(ValueError, match="vocab_size out of bounds"):
        ref_mod._validate_modernbert_config_bounds({"vocab_size": 10**8}, {})
    with pytest.raises(ValueError, match="estimated parameter count"):
        ref_mod._validate_modernbert_config_bounds(
            {
                "vocab_size": 500_000,
                "hidden_size": 8192,
                "num_attention_heads": 16,
                "num_hidden_layers": 1,
            },
            {},
        )
    with pytest.raises(ValueError, match="tok_embeddings.weight shape"):
        ref_mod._validate_modernbert_config_bounds(
            {"vocab_size": 16, "hidden_size": 8, "num_attention_heads": 2},
            {
                "pretrained_text_backbone.backbone.embeddings.tok_embeddings.weight": torch.zeros(
                    (32, 8)
                )
            },
        )

    # Verify CLI output path validation rejects escapes, symlinks, hardlinks/existing files, and wrong extensions.
    work_dir = tmp_path / "out_work"
    work_dir.mkdir()
    ok_out = ref_mod._resolve_safe_output_path(work_dir / "ref.npy", work_dir, ".npy")
    assert ok_out == (work_dir / "ref.npy").resolve()
    with ref_mod._open_exclusive_output(work_dir / "fresh.npy", work_dir, ".npy", "wb") as fh:
        fh.write(b"ok")
    with pytest.raises(FileExistsError):
        ref_mod._open_exclusive_output(work_dir / "fresh.npy", work_dir, ".npy", "wb")
    with pytest.raises(ValueError, match="escapes"):
        ref_mod._resolve_safe_output_path(tmp_path / "escape.npy", work_dir, ".npy")
    with pytest.raises(ValueError, match="must end with"):
        ref_mod._resolve_safe_output_path(work_dir / "bad.txt", work_dir, ".npy")
    sym = work_dir / "link.npy"
    sym.symlink_to(tmp_path / "target.npy")
    with pytest.raises(ValueError, match="symlink"):
        ref_mod._resolve_safe_output_path(sym, work_dir, ".npy")


def test_conftest_multi_family_scope_survives_deselection(tmp_path: Path) -> None:
    import importlib.util
    import types

    conftest_path = Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("irodori_tts_conftest_test", conftest_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Cfg:
        def __init__(self, testcase: list[str]) -> None:
            self._tc = testcase

        def getoption(self, name: str):
            if name == "--e2e-testcase":
                return self._tc
            return None

    cfg = _Cfg(["sibling-family-case"])
    ext_item = types.SimpleNamespace(path=tmp_path / "other_family" / "test_e2e.py", config=cfg)
    own_item = types.SimpleNamespace(
        path=conftest_path.parent / "test_model.py",
        name="test_something",
        originalname="test_something",
        config=cfg,
    )
    # Simulate -k deselecting all sibling-family items before pytest_collection_modifyitems runs.
    mod.pytest_deselected([ext_item])
    mod.pytest_collection_modifyitems(cfg, [own_item])

    # Single-family invocation with an unmatched --e2e-testcase must still raise UsageError.
    single_cfg = _Cfg(["nonexistent-case"])
    with pytest.raises(pytest.UsageError, match="match no collected case"):
        mod.pytest_collection_modifyitems(single_cfg, [own_item])
