# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Inkling2-Loop discovery, config validation, and manifest integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.inkling2_loop.config import Inkling2ImageProcessorConfig, Inkling2LoopConfig
from families.inkling2_loop.model import (
    _validate_tokenizer_doc,
    validate_tokenizer_and_specials,
)
from families.inkling2_loop.model import build as build_inkling2_loop
from families.inkling2_loop.support import describe
from families.inkling2_loop.tests.synthetic_checkpoint import write_synthetic_checkpoint
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata


def _metadata_from_dir(model_dir: Path) -> ModelMetadata:
    return ModelMetadata(
        config=json.loads((model_dir / "config.json").read_text(encoding="utf-8")),
        model_index=None,
    )


def test_describe_accepts_synthetic_and_rejects_mismatches(tmp_path: Path) -> None:
    ckpt = write_synthetic_checkpoint(tmp_path / "ckpt")
    sup = describe(_metadata_from_dir(ckpt))
    assert sup is not None
    assert sup.default_task == "images_text_to_text"
    assert sup.default_precision == "bf16"
    assert "text_continuation" in sup.tasks

    raw = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    raw["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    assert describe(ModelMetadata(config=raw, model_index=None)) is not None

    raw["quantization_config"] = {"quant_method": "fp8"}
    assert describe(ModelMetadata(config=raw, model_index=None)) is None

    raw.pop("quantization_config")
    raw["text_config"]["model_type"] = "qwen2"
    assert describe(ModelMetadata(config=raw, model_index=None)) is None


def test_config_and_tokenizer_validation(tmp_path: Path) -> None:
    ckpt = write_synthetic_checkpoint(tmp_path / "ckpt")
    cfg = Inkling2LoopConfig.from_dir(ckpt)
    assert cfg.text.num_loop_layers == 2
    assert cfg.text.effective_num_layers == 8
    assert cfg.text.num_blocks_before_layer(0) == 0
    assert cfg.text.num_blocks_before_layer(1) == 1

    specials = validate_tokenizer_and_specials(ckpt / "tokenizer.json", cfg)
    assert specials["image_token"] == cfg.image_token_id
    assert specials["message_user"] == 260

    # Reject misaligned loop span, non-string layer_types, spatial_merge_size != 2, and bad eos_token_id
    cfg_path = ckpt / "config.json"
    orig_raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"]["loop_num_passes"] = 1
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="loop_num_passes"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"]["layer_types"][0] = 123
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported inkling2_loop layer type"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"]["spatial_merge_size"] = 3
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="spatial_merge_size"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"]["hidden_size"] = 1032
    raw["vision_config"]["num_attention_heads"] = 2
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="<= 512"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"]["eos_token_id"] = [267, 267]
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate entries in eos_token_id"):
        Inkling2LoopConfig.from_dir(ckpt)

    for bad_eos in (None, True):
        raw = json.loads(json.dumps(orig_raw))
        raw["text_config"]["eos_token_id"] = bad_eos
        cfg_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid eos_token_id"):
            Inkling2LoopConfig.from_dir(ckpt)

    # Restore valid config.json and test FP32 visual normalization collapse/overflow checks.
    cfg_path.write_text(json.dumps(orig_raw), encoding="utf-8")
    preproc_path = ckpt / "preprocessor_config.json"
    orig_preproc = json.loads(preproc_path.read_text(encoding="utf-8"))
    bad_preproc = json.loads(json.dumps(orig_preproc))
    bad_preproc["image_std"] = [1.0e-38, 0.5, 0.5]
    bad_preproc["image_mean"] = [1.0e30, 0.5, 0.5]
    preproc_path.write_text(json.dumps(bad_preproc), encoding="utf-8")
    with pytest.raises(ValueError, match="overflows FP32"):
        Inkling2LoopConfig.from_dir(ckpt)

    bad_preproc = json.loads(json.dumps(orig_preproc))
    bad_preproc["rescale_factor"] = 1.0e-38
    bad_preproc["image_mean"] = [1.0, 0.5, 0.5]
    preproc_path.write_text(json.dumps(bad_preproc), encoding="utf-8")
    with pytest.raises(ValueError, match="collapses pixel range"):
        Inkling2LoopConfig.from_dir(ckpt)
    preproc_path.write_text(json.dumps(orig_preproc), encoding="utf-8")

    # Checkpoint field names: route_scale, nested loop_config, local_layer_ids, and unpadded_vocab_size default.
    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"].pop("routed_scaling_factor", None)
    raw["text_config"]["route_scale"] = 4.5
    raw["text_config"].pop("loop_layer_index_start", None)
    raw["text_config"].pop("loop_layer_index_end", None)
    raw["text_config"].pop("loop_num_passes", None)
    raw["text_config"].pop("loop_gate_rank", None)
    raw["text_config"]["loop_config"] = {
        "core_start": 1,
        "core_end": 3,
        "num_passes": 4,
        "gate_rank": 12,
        "is_varloop": False,
    }
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    parsed = Inkling2LoopConfig.from_dir(ckpt)
    assert parsed.text.routed_scaling_factor == 4.5
    assert parsed.text.loop_num_passes == 4
    assert parsed.text.loop_gate_rank == 12

    # Conflicting aliases & unsupported loop_config flags must be rejected.
    raw["text_config"]["routed_scaling_factor"] = 8.0
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting config fields"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw["text_config"].pop("routed_scaling_factor")
    raw["text_config"]["loop_config"]["is_varloop"] = True
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="is_varloop"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw["text_config"]["loop_config"]["is_varloop"] = False
    raw["text_config"]["loop_config"]["mode"] = "dynamic"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported loop_config.mode"):
        Inkling2LoopConfig.from_dir(ckpt)

    # Omitting unpadded_vocab_size defaults to Transformers' 200058 (not vocab_size=201024).
    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"]["vocab_size"] = 201024
    raw["text_config"].pop("unpadded_vocab_size", None)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    assert Inkling2LoopConfig.from_dir(ckpt).text.unpadded_vocab_size == 200058

    raw["text_config"]["unpadded_vocab_size"] = 200500
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    assert Inkling2LoopConfig.from_dir(ckpt).text.unpadded_vocab_size == 200500

    # FP64 values that underflow to 0 in FP32 or overflow vision RoPE angles must be rejected.
    raw = json.loads(json.dumps(orig_raw))
    raw["text_config"]["rms_norm_eps"] = 1.0e-50
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="underflows to non-positive in FP32"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"]["rope_parameters"] = {"rope_type": "axial", "rope_theta": 1.0e-50}
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="FP32|RoPE"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"]["hidden_size"] = 256
    raw["vision_config"]["num_attention_heads"] = 4
    raw["vision_config"]["rope_parameters"] = {"rope_type": "axial", "rope_theta": 1.0e-38}
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="FP32|RoPE"):
        Inkling2LoopConfig.from_dir(ckpt)
    cfg_path.write_text(json.dumps(orig_raw), encoding="utf-8")

    # Reject non-dict processor_config.json image_processor and non-bool image flags.
    proc_path = ckpt / "processor_config.json"
    proc_path.write_text(json.dumps({"image_processor": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError, match="image_processor"):
        Inkling2LoopConfig.from_dir(ckpt)
    proc_path.write_text(json.dumps({"image_processor": {"do_resize": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        Inkling2LoopConfig.from_dir(ckpt)
    proc_path.unlink()

    # Reject unsupported added_token matching flags (lstrip=True / single_word=True).
    tok_path = ckpt / "tokenizer.json"
    orig_tok = tok_path.read_text(encoding="utf-8")
    bad_tok = json.loads(orig_tok)
    bad_tok["added_tokens"][0]["lstrip"] = True
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="added_token flag"):
        validate_tokenizer_and_specials(tok_path, Inkling2LoopConfig.from_dir(ckpt))
    tok_path.write_text(orig_tok, encoding="utf-8")


def test_checkpoint_shard_index_validation_and_symlinks(tmp_path: Path) -> None:
    from families.inkling2_loop.checkpoint import SafetensorsCheckpoint

    # Escaping shard symlink outside checkpoint and outside HF cache is rejected.
    esc_ckpt = write_synthetic_checkpoint(tmp_path / "esc_ckpt")
    esc_blob = tmp_path / "outside_blob.bin"
    (esc_ckpt / "model.safetensors").rename(esc_blob)
    (esc_ckpt / "model.safetensors").symlink_to(esc_blob)
    with pytest.raises(ValueError, match="outside checkpoint"):
        SafetensorsCheckpoint(esc_ckpt)

    # Canonical HF hub cache snapshot symlink to ../../blobs/<hex-digest> succeeds.
    hf_hub = tmp_path / "hf_hub"
    repo_dir = hf_hub / "models--thinkingmachines--Inkling-2-Mini"
    blobs_dir = repo_dir / "blobs"
    blobs_dir.mkdir(parents=True)
    ckpt = write_synthetic_checkpoint(
        repo_dir / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    )
    shard_file = ckpt / "model.safetensors"
    blob_digest = "a" * 64
    real_blob = blobs_dir / blob_digest
    shard_file.rename(real_blob)
    shard_file.symlink_to(Path("../../blobs") / blob_digest)

    # Valid index pointing to symlinked safetensors shard inside canonical HF snapshot dir succeeds.
    with SafetensorsCheckpoint(ckpt) as reader:
        keys = sorted(reader.unused())
    index_path = ckpt / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in keys}}),
        encoding="utf-8",
    )
    with SafetensorsCheckpoint(ckpt) as reader:
        assert sorted(reader.unused()) == keys

    # Reject non-string, traversal, absolute, and non-safetensors shard names.
    for bad_name in (123, "../escape.safetensors", "/etc/passwd.safetensors", "model.bin"):
        index_path.write_text(
            json.dumps({"weight_map": {keys[0]: bad_name}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="shard"):
            SafetensorsCheckpoint(ckpt)

    # Reject unlisted tensor present inside an indexed shard.
    partial_map = {k: "model.safetensors" for k in keys[1:]}
    index_path.write_text(json.dumps({"weight_map": partial_map}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing from model.safetensors.index.json"):
        SafetensorsCheckpoint(ckpt)

    # Reject tensor mapped to a shard that does not contain it.
    other = ckpt / "other.safetensors"
    other.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    wmap = {k: "model.safetensors" for k in keys}
    wmap[keys[0]] = "other.safetensors"
    index_path.write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    with pytest.raises(ValueError, match="shard"):
        SafetensorsCheckpoint(ckpt)


def test_build_guardrails_reject_fp16_tp2_and_bad_limits(tmp_path: Path) -> None:
    ckpt = write_synthetic_checkpoint(tmp_path / "ckpt")
    with pytest.raises(ValueError, match="precision='bf16'"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=ckpt,
                output_path=tmp_path / "out.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="fp16",
                max_sequence_length=64,
            ),
            writer=None,
        )
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=ckpt,
                output_path=tmp_path / "out.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="bf16",
                tensor_parallel_size=2,
                max_sequence_length=64,
            ),
            writer=None,
        )
    with pytest.raises(ValueError, match="max_sequence_length"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=ckpt,
                output_path=tmp_path / "out.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="bf16",
                max_sequence_length=8,
            ),
            writer=None,
        )


def test_manifest_schema_and_pinned_revision() -> None:
    manifest_path = Path(__file__).resolve().parent / "manifests" / "inkling-2-mini-bf16.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["family"] == "inkling2_loop"
    assert manifest["hf_id"] == "thinkingmachines/Inkling-2-Mini"
    assert len(manifest["hf_revision"]) == 40
    assert manifest["task"] == "images_text_to_text"
    assert manifest["precision"] == "bf16"
    assert manifest["tensor_parallel_size"] == 1
    assert any(tc.get("premerge") for tc in manifest["testcases"])


def test_pass3_hardening_config_tokenizer_mxfp8_visual_and_notices(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace
    import io

    from safetensors.torch import load_file, save_file
    import torch

    from families.inkling2_loop.checkpoint import SafetensorsCheckpoint
    from families.inkling2_loop.model import (
        _read_checkpoint_notice_bytes,
        compute_max_visual_tokens,
    )
    from families.inkling2_loop.moe import write_layer_experts

    ckpt = write_synthetic_checkpoint(tmp_path / "ckpt")
    cfg_path = ckpt / "config.json"
    orig_raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    # 1. Explicit vision intermediate_size=null and out-of-range mlp_ratio must be rejected.
    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"]["intermediate_size"] = None
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="intermediate_size"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"].pop("intermediate_size", None)
    raw["vision_config"]["mlp_ratio"] = 0.01
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="intermediate_size"):
        Inkling2LoopConfig.from_dir(ckpt)

    raw = json.loads(json.dumps(orig_raw))
    raw["vision_config"].pop("intermediate_size", None)
    raw["vision_config"]["mlp_ratio"] = 10000.0
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="intermediate_size"):
        Inkling2LoopConfig.from_dir(ckpt)

    # 2. Strict boolean parsing for tie_word_embeddings, q_bias, o_bias.
    for key, bad_val in (("tie_word_embeddings", 1), ("q_bias", None), ("o_bias", "false")):
        raw = json.loads(json.dumps(orig_raw))
        raw["text_config"][key] = bad_val
        cfg_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            Inkling2LoopConfig.from_dir(ckpt)
    cfg_path.write_text(json.dumps(orig_raw), encoding="utf-8")

    # 3. Visual token cap shrinks for high heads * merge_unit so attention scores stay bounded.
    cfg = Inkling2LoopConfig.from_dir(ckpt)

    heavy_vis = replace(cfg.vision, num_attention_heads=16, spatial_merge_size=4)
    cap = compute_max_visual_tokens(heavy_vis, input_limit=4096)
    assert 1 <= cap < 1024
    assert (
        heavy_vis.num_attention_heads * ((cap * heavy_vis.merge_unit + 1) ** 2) <= 512 * 1024 * 1024
    )

    # 4. Duplicate and conflicting added_tokens rejected; base-vocab annotation accepted.
    tok_path = ckpt / "tokenizer.json"
    orig_tok = tok_path.read_text(encoding="utf-8")
    bad_tok = json.loads(orig_tok)
    bad_tok["added_tokens"].append(
        {
            "id": bad_tok["added_tokens"][0]["id"],
            "content": "<|dup|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_tokenizer_and_specials(tok_path, cfg)

    bad_tok = json.loads(orig_tok)
    base_tok = next(iter(bad_tok["model"]["vocab"]))
    # Mutate an existing added_tokens entry with a distinct ID (!= base vocab ID) so the
    # base-vocab conflict check fires rather than the duplicate-ID check.
    target_id = cfg.text.unpadded_vocab_size - 1
    replaced = False
    for entry in bad_tok["added_tokens"]:
        if entry["id"] == target_id:
            entry["content"] = base_tok
            entry["special"] = False
            replaced = True
            break
    if not replaced:
        bad_tok["added_tokens"].append(
            {
                "id": target_id,
                "content": base_tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # Swapped fresh added_tokens entries must be rejected (HF assigns IDs sequentially by order).
    bad_tok = json.loads(orig_tok)
    bad_tok["added_tokens"][0], bad_tok["added_tokens"][1] = (
        bad_tok["added_tokens"][1],
        bad_tok["added_tokens"][0],
    )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Out-of-order"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # Missing mandatory ByteLevel and AddedToken fields required by HF Tokenizer.from_str.
    bad_tok = json.loads(orig_tok)
    bad_tok["pre_tokenizer"]["pretokenizers"][1].pop("trim_offsets")
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="ByteLevel pre_tokenizer"):
        validate_tokenizer_and_specials(tok_path, cfg)

    bad_tok = json.loads(orig_tok)
    bad_tok["decoder"].pop("trim_offsets")
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="ByteLevel decoder"):
        validate_tokenizer_and_specials(tok_path, cfg)

    bad_tok = json.loads(orig_tok)
    bad_tok["post_processor"] = {"type": "ByteLevel", "add_prefix_space": True}
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer_and_specials(tok_path, cfg)

    for req_flag in ("single_word", "lstrip", "rstrip", "normalized"):
        bad_tok = json.loads(orig_tok)
        bad_tok["added_tokens"][0].pop(req_flag)
        tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
        with pytest.raises(ValueError, match=req_flag):
            validate_tokenizer_and_specials(tok_path, cfg)

    # Legacy string BPE merge table with #version header is accepted, applies the rule in the
    # builder (reducing built-in effort prompt token count by 1), and matches HF tokenizers;
    # mixing #version string header with pair arrays is rejected.
    ver_tok = json.loads(orig_tok)
    t0, t1 = "T", "h"
    assert t0 in ver_tok["model"]["vocab"] and t1 in ver_tok["model"]["vocab"]
    assert (t0 + t1) not in ver_tok["model"]["vocab"]
    ver_tok["model"]["vocab"][t0 + t1] = len(ver_tok["model"]["vocab"])
    for a in ver_tok["added_tokens"]:
        a["id"] += 1
    ver_tok["model"]["ignore_merges"] = False
    ver_tok["model"]["merges"] = ["#version: 0.2", f"{t0} {t1}"]
    ver_cfg = replace(
        cfg,
        text=replace(
            cfg.text,
            unpadded_vocab_size=cfg.text.unpadded_vocab_size + 1,
            eos_token_ids=tuple(e + 1 for e in cfg.text.eos_token_ids),
            pad_token_id=cfg.text.pad_token_id + 1,
        ),
        image_token_id=cfg.image_token_id + 1,
    )
    tok_path.write_text(json.dumps(ver_tok), encoding="utf-8")
    _, min_with_rule = _validate_tokenizer_doc(tok_path, ver_cfg)
    no_rule_tok = json.loads(json.dumps(ver_tok))
    no_rule_tok["model"]["merges"] = ["#version: 0.2"]
    tok_path.write_text(json.dumps(no_rule_tok), encoding="utf-8")
    _, min_without_rule = _validate_tokenizer_doc(tok_path, ver_cfg)
    assert min_with_rule == min_without_rule - 1
    tok_path.write_text(json.dumps(ver_tok), encoding="utf-8")
    from tokenizers import Tokenizer as HFTokenizer

    hf_ver_tok = HFTokenizer.from_str(json.dumps(ver_tok))
    assert hf_ver_tok.encode(t0 + t1).ids == [ver_tok["model"]["vocab"][t0 + t1]]
    assert HFTokenizer.from_str(json.dumps(no_rule_tok)).encode(t0 + t1).ids == [
        ver_tok["model"]["vocab"][t0],
        ver_tok["model"]["vocab"][t1],
    ]
    # Marking a base token used by built-in effort strings ('T') as special must be rejected.
    bad_eff_tok = json.loads(orig_tok)
    bad_eff_tok["added_tokens"].append(
        {
            "id": bad_eff_tok["model"]["vocab"]["T"],
            "content": "T",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    )
    tok_path.write_text(json.dumps(bad_eff_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="built-in effort text.*reserved special token"):
        validate_tokenizer_and_specials(tok_path, cfg)
    # Verify complete retained-special-token fixture with ByteLevel-mapped 'ĠA' matches HF decode.
    sp_entry = next(a for a in ver_tok["added_tokens"] if a["content"].startswith("<|unused_"))
    sp_entry["content"] = "\u0120A"
    sp_entry["special"] = True
    tok_path.write_text(json.dumps(ver_tok), encoding="utf-8")
    validate_tokenizer_and_specials(tok_path, ver_cfg)
    hf_sp_tok = HFTokenizer.from_str(json.dumps(ver_tok))
    assert hf_sp_tok.decode([sp_entry["id"]], skip_special_tokens=False) == " A"
    assert hf_sp_tok.decode([sp_entry["id"]], skip_special_tokens=True) == ""

    ver_tok["model"]["merges"] = ["#version: 0.2", [t0, t1]]
    tok_path.write_text(json.dumps(ver_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="mix string and pair"):
        validate_tokenizer_and_specials(tok_path, ver_cfg)

    # Duplicate BPE merge pair separated by a competing rule must be rejected.
    bad_tok = json.loads(orig_tok)
    tok_items = sorted(bad_tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    t0, t1, t2 = tok_items[33][0], tok_items[34][0], tok_items[35][0]
    next_base_id = len(bad_tok["model"]["vocab"])
    bad_tok["model"]["vocab"][t0 + t1] = next_base_id
    bad_tok["model"]["vocab"][t1 + t2] = next_base_id + 1
    bad_tok["model"]["merges"] = [f"{t0} {t1}", f"{t1} {t2}", f"{t0} {t1}"]
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate.*BPE merge"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # Chat control literal must be a special added token, not non-special or base vocab.
    bad_tok = json.loads(orig_tok)
    for entry in bad_tok["added_tokens"]:
        if entry["content"] == "<|message_user|>":
            entry["special"] = False
            break
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="special added token"):
        validate_tokenizer_and_specials(tok_path, cfg)
    tok_path.write_text(orig_tok, encoding="utf-8")

    # Explicit non-object image_processor.size (null, false, 0, []) must be rejected.
    proc_path = ckpt / "processor_config.json"
    orig_proc = proc_path.read_text(encoding="utf-8") if proc_path.exists() else None
    try:
        for bad_size in (None, False, 0, []):
            proc_path.write_text(
                json.dumps({"image_processor": {"size": bad_size}}), encoding="utf-8"
            )
            with pytest.raises(ValueError, match="image_processor.size must be a JSON object"):
                Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)
    finally:
        if orig_proc is None:
            proc_path.unlink(missing_ok=True)
        else:
            proc_path.write_text(orig_proc, encoding="utf-8")

    # 5. Checkpoint symlink containment: reject escaping links, symlink-chained blobs,
    #    non-hex blobs, and non-canonical layouts; accept canonical HF hub cache blobs only.
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-leak", encoding="utf-8")
    esc_dir = tmp_path / "esc_ckpt"
    esc_dir.mkdir()
    (esc_dir / "LICENSE").symlink_to(outside)
    with pytest.raises(ValueError, match="outside checkpoint"):
        _read_checkpoint_notice_bytes(esc_dir, "LICENSE")

    # Non-hex blob filename or symlink-chained blob inside snapshots/../blobs must be rejected.
    spoof_repo = tmp_path / "untrusted" / "models--fake--repo"
    spoof_blobs = spoof_repo / "blobs"
    spoof_snap = spoof_repo / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    spoof_blobs.mkdir(parents=True)
    spoof_snap.mkdir(parents=True)
    (spoof_blobs / "not_a_digest").write_bytes(b"untrusted")
    (spoof_snap / "LICENSE").symlink_to(Path("../../blobs/not_a_digest"))
    with pytest.raises(ValueError, match="outside checkpoint"):
        _read_checkpoint_notice_bytes(spoof_snap, "LICENSE")

    chained_digest = "b" * 40
    (spoof_blobs / chained_digest).symlink_to(outside)
    (spoof_snap / "NOTICE").symlink_to(Path("../../blobs") / chained_digest)
    with pytest.raises(ValueError, match="outside checkpoint"):
        _read_checkpoint_notice_bytes(spoof_snap, "NOTICE")

    # Canonical HF cache models--<org>--<repo>/snapshots/<40-hex> -> ../../blobs/<40..64-hex>
    # (both 1-hop repo blob and 2-hop hub/blobs/<2-hex>/<64-hex> dedup blob) is accepted.
    hf_hub = tmp_path / "hf_hub"
    hf_repo = hf_hub / "models--thinkingmachines--Inkling-2-Mini"
    blobs = hf_repo / "blobs"
    snap = hf_repo / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    lic_digest = "c" * 40
    blob_lic = blobs / lic_digest
    blob_lic.write_bytes(b"Apache-2.0")
    (snap / "LICENSE").symlink_to(Path("../../blobs") / lic_digest)
    assert _read_checkpoint_notice_bytes(snap, "LICENSE") == b"Apache-2.0"

    dedup_digest = "d" * 64
    hub_blob_dir = hf_hub / "blobs" / dedup_digest[:2]
    hub_blob_dir.mkdir(parents=True)
    (hub_blob_dir / dedup_digest).write_bytes(b"Dedup-Notice")
    repo_digest = "e" * 64
    (blobs / repo_digest).symlink_to(Path("../../blobs") / dedup_digest[:2] / dedup_digest)
    (snap / "NOTICE").symlink_to(Path("../../blobs") / repo_digest)
    assert _read_checkpoint_notice_bytes(snap, "NOTICE") == b"Dedup-Notice"

    # Escaping tokenizer.json symlink must be rejected by build() before bundling.
    esc_tok_dir = tmp_path / "esc_tok_ckpt"
    esc_tok_dir.mkdir()
    (esc_tok_dir / "config.json").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (esc_tok_dir / "tokenizer.json").symlink_to(outside)
    with pytest.raises(ValueError, match="outside checkpoint"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=esc_tok_dir,
                output_path=tmp_path / "esc.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="bf16",
            ),
            object(),
        )

    # 6. E2E subprocess env sanitization, bundle filename guard, and unmatched selector failure.
    import os
    import subprocess
    import sys

    from families.inkling2_loop.tests.test_e2e import (
        _build_native_subprocess_env,
        _validate_bundle_filename,
    )

    monkeypatch.setenv("HF_TOKEN", "secret-should-not-leak")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{os.pathsep}relative/dir{os.pathsep}/usr/lib")
    sanitized = _build_native_subprocess_env(tmp_path)
    assert "HF_TOKEN" not in sanitized
    ld_entries = sanitized["LD_LIBRARY_PATH"].split(os.pathsep)
    assert ld_entries[0] == str(tmp_path.resolve(strict=True))
    assert all(e and os.path.isabs(e) for e in ld_entries)
    assert "relative/dir" not in ld_entries

    assert _validate_bundle_filename("inkling-2-mini-bf16.bundle") == "inkling-2-mini-bf16.bundle"
    for bad_bundle in ("../escape.bundle", "/tmp/escape.bundle", "sub/a.bundle", "..", ""):
        with pytest.raises(ValueError, match="plain filename"):
            _validate_bundle_filename(bad_bundle)

    child_env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "PYTHONPATH",
            "HOME",
            "TMPDIR",
            "TMP",
            "TEMP",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "SYSTEMROOT",
            "VIRTUAL_ENV",
        )
        if k in os.environ
    }
    for selector_args, expected_msg in (
        (
            ("--e2e-model", "other_family", "--e2e-testcase", "nonexistent-case"),
            "No collected E2E testcase matched",
        ),
        (
            ("--e2e-model", "inkling-2-mini-bf16-image", "--e2e-testcase", "nonexistent-case"),
            "Inkling2-Loop was explicitly selected, but no Inkling2-Loop testcase matched",
        ),
    ):
        unmatched_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(Path(__file__).with_name("test_e2e.py")),
                *selector_args,
                "-q",
            ],
            capture_output=True,
            text=True,
            env=child_env,
            check=False,
        )
        assert unmatched_proc.returncode != 0, unmatched_proc.stdout + unmatched_proc.stderr
        assert expected_msg in unmatched_proc.stdout + unmatched_proc.stderr

    # 7. MXFP8 E4M3 NaN weight bytes (0x7F and 0xFF) rejected during packing.
    class _SinkWriter:
        def open_section(self, _name: str):
            return io.BytesIO()

    shard = ckpt / "model.safetensors"
    tensors = load_file(str(shard))
    for bad_byte in (0x7F, 0xFF):
        mut = dict(tensors)
        w = mut["model.llm.layers.1.mlp.experts.w13_weight"].view(torch.uint8).clone()
        w.reshape(-1)[0] = bad_byte
        mut["model.llm.layers.1.mlp.experts.w13_weight"] = w.view(torch.float8_e4m3fn)
        bad_dir = tmp_path / f"bad_mxfp8_{bad_byte}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
        save_file(mut, str(bad_dir / "model.safetensors"))
        with SafetensorsCheckpoint(bad_dir) as reader:
            with pytest.raises(ValueError, match="NaN FP8 weight"):
                write_layer_experts(reader, _SinkWriter(), cfg.text, 1)


def test_review_round1_validation_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover config, tokenizer, visual BF16, capacity, and quantized expert overflow checks."""
    import io
    import shutil
    import sys

    import torch
    from safetensors.torch import load_file, save_file

    from families.inkling2_loop.checkpoint import SafetensorsCheckpoint
    from families.inkling2_loop.model import _bpe_token_count, _validate_tokenizer_doc
    from families.inkling2_loop.moe import write_layer_experts

    ckpt = write_synthetic_checkpoint(tmp_path / "ckpt")
    cfg_path = ckpt / "config.json"
    orig_cfg = cfg_path.read_text(encoding="utf-8")
    cfg = Inkling2LoopConfig.from_dir(ckpt)

    # 1. Discovery requires exact top-level model_type == "inkling2_loop", matching build().
    other_cfg = json.loads(orig_cfg)
    other_cfg["model_type"] = "other"
    assert describe(ModelMetadata(config=other_cfg, model_index=None)) is None

    # 1b. Broken fallback preprocessor_config.json symlink is ignored when processor_config.json
    #     supplies image_processor.
    outside_proc = tmp_path / "outside_proc.json"
    outside_proc.write_text("{}", encoding="utf-8")
    proc_path = ckpt / "processor_config.json"
    preproc_path = ckpt / "preprocessor_config.json"
    orig_preproc = preproc_path.read_text(encoding="utf-8") if preproc_path.exists() else None
    proc_path.write_text(
        json.dumps({"image_processor": {"rescale_factor": 1.0 / 255.0}}), encoding="utf-8"
    )
    preproc_path.unlink(missing_ok=True)
    preproc_path.symlink_to(outside_proc)
    try:
        ip_cfg = Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)
        assert ip_cfg.rescale_factor == pytest.approx(1.0 / 255.0)
        # Explicit image_processor: null must fail rather than falling back.
        proc_path.write_text(json.dumps({"image_processor": None}), encoding="utf-8")
        with pytest.raises(ValueError, match="image_processor must be a JSON object"):
            Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)
    finally:
        preproc_path.unlink(missing_ok=True)
        if orig_preproc is not None:
            preproc_path.write_text(orig_preproc, encoding="utf-8")
        proc_path.unlink(missing_ok=True)

    # 2. Visual normalization rejects >FLT_MAX constants, BF16 overflow, and BF16 range collapse.
    proc_path = ckpt / "processor_config.json"
    proc_path.write_text(
        json.dumps(
            {
                "image_processor": {
                    "rescale_factor": 1.0 / 255.0,
                    "image_mean": [0.0, 0.0, 0.0],
                    "image_std": [3.4028235e38, 1.0, 1.0],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overflows FP32"):
        Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)
    proc_path.write_text(
        json.dumps(
            {
                "image_processor": {
                    "rescale_factor": float.fromhex("0x1.01p120"),
                    "image_mean": [0.0, 0.0, 0.0],
                    "image_std": [1.0, 1.0, 1.0],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overflows BF16"):
        Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)

    proc_path.write_text(
        json.dumps(
            {
                "image_processor": {
                    "rescale_factor": 1.0 / 255.0,
                    "image_mean": [1024.0, 1024.0, 1024.0],
                    "image_std": [1.0, 1.0, 1.0],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="BF16 image normalization collapses"):
        Inkling2ImageProcessorConfig.from_dir(ckpt, cfg.vision)
    proc_path.unlink()

    # 3. Lone UTF-16 surrogates in tokenizer.json must be rejected.
    tok_path = ckpt / "tokenizer.json"
    orig_tok = tok_path.read_text(encoding="utf-8")
    bad_tok = json.loads(orig_tok)
    bad_tok["added_tokens"].append(
        {
            "id": 999,
            "content": "\ud800",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        }
    )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="lone UTF-16 surrogate"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # Non-finite JSON numbers (e.g. 1e999 -> inf) and out-of-range integers must be rejected.
    tok_path.write_text(orig_tok[:-1] + ',"extra_overflow":1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite number"):
        validate_tokenizer_and_specials(tok_path, cfg)
    tok_path.write_text(orig_tok[:-1] + ',"extra_bigint":18446744073709551616}', encoding="utf-8")
    with pytest.raises(ValueError, match="out-of-range integer"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # ByteLevel post_processor is accepted (offset-only); TemplateProcessing is rejected.
    ok_post = json.loads(orig_tok)
    ok_post["post_processor"] = {
        "type": "ByteLevel",
        "add_prefix_space": True,
        "trim_offsets": False,
        "use_regex": True,
    }
    tok_path.write_text(json.dumps(ok_post), encoding="utf-8")
    validate_tokenizer_and_specials(tok_path, cfg)

    bad_post = json.loads(orig_tok)
    bad_post["post_processor"] = {"type": "TemplateProcessing", "single": []}
    tok_path.write_text(json.dumps(bad_post), encoding="utf-8")
    with pytest.raises(ValueError, match="post_processor"):
        validate_tokenizer_and_specials(tok_path, cfg)

    # Malformed ByteLevel decoder flag rejected (matches reference Hugging Face tokenizers).
    bad_dec = json.loads(orig_tok)
    bad_dec["decoder"] = {
        "type": "ByteLevel",
        "add_prefix_space": True,
        "trim_offsets": True,
        "use_regex": "false",
    }
    tok_path.write_text(json.dumps(bad_dec), encoding="utf-8")
    with pytest.raises(ValueError, match="ByteLevel decoder"):
        validate_tokenizer_and_specials(tok_path, cfg)
    tok_path.write_text(orig_tok, encoding="utf-8")

    # Malformed generation_config.pad_token_id is rejected even when config.json has a valid one.
    (ckpt / "generation_config.json").write_text(json.dumps({"pad_token_id": None}))
    with pytest.raises(ValueError, match="generation_config.pad_token_id"):
        Inkling2LoopConfig.from_dir(ckpt)
    (ckpt / "generation_config.json").unlink()

    # num_experts_per_tok > 3840 (TensorRT TopK K cap) is rejected even when n_routed_experts == 4096.
    hi_k = json.loads(orig_cfg)
    hi_k["text_config"]["n_routed_experts"] = 4096
    hi_k["text_config"]["num_experts_per_tok"] = 3841
    cfg_path.write_text(json.dumps(hi_k), encoding="utf-8")
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        Inkling2LoopConfig.from_dir(ckpt)
    cfg_path.write_text(orig_cfg, encoding="utf-8")

    # text_continuation also enforces the tokenizer-derived minimum chat prompt budget.
    with pytest.raises(ValueError, match="max_sequence_length for task 'text_continuation'"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=ckpt,
                output_path=tmp_path / "tiny_text_cap.bundle",
                family="inkling2_loop",
                task="text_continuation",
                backend="trt",
                precision="bf16",
                max_sequence_length=16,
            ),
            object(),
        )

    # generation_config.json eos_token_id takes precedence over distinct config.json eos_token_id.
    (ckpt / "generation_config.json").write_text(json.dumps({"eos_token_id": [268]}))
    cfg_gen_eos = Inkling2LoopConfig.from_dir(ckpt)
    assert cfg.text.eos_token_ids != (268,)
    assert cfg_gen_eos.text.eos_token_ids == (268,)
    (ckpt / "generation_config.json").unlink()

    # Omitting eos_token_id in both files validates default 200006 against unpadded_vocab_size.
    no_eos_raw = json.loads(orig_cfg)
    no_eos_raw["text_config"].pop("eos_token_id", None)
    cfg_path.write_text(json.dumps(no_eos_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="eos_token_id 200006 outside"):
        Inkling2LoopConfig.from_dir(ckpt)
    cfg_path.write_text(orig_cfg, encoding="utf-8")

    # Non-special added tokens in tokenizer.json affect minimum multimodal prompt length identically
    # to native Tokenizer::encode_chat_text.
    ns_tok_doc = json.loads(orig_tok)
    unused_entry = next(
        a for a in ns_tok_doc["added_tokens"] if a["content"].startswith("<|unused_")
    )
    unused_entry["content"] = "Thinking effort level: "
    unused_entry["special"] = False
    ns_dir = tmp_path / "ns_added_min"
    ns_dir.mkdir()
    (ns_dir / "config.json").write_text(orig_cfg, encoding="utf-8")
    (ns_dir / "tokenizer.json").write_text(json.dumps(ns_tok_doc), encoding="utf-8")
    _, ns_min_mm = _validate_tokenizer_doc(ns_dir / "tokenizer.json", cfg)
    # "Thinking effort level: " (1 added token) + "0" "." "9" "9" (4 byte tokens) + 7 control/image = 12.
    assert ns_min_mm == 12
    # A non-special added token that splits a merged BPE word increases the required minimum.
    split_tok_doc = json.loads(orig_tok)
    base_len = len(split_tok_doc["model"]["vocab"])
    for idx, sym in enumerate(("Th", "in", "ink", "Think", "ng", "ing")):
        split_tok_doc["model"]["vocab"][sym] = base_len + idx
    split_tok_doc["model"]["merges"] = ["T h", "i n", "in k", "Th ink", "n g", "i ng"]
    for a in split_tok_doc["added_tokens"]:
        a["id"] += 6
    split_cfg_raw = json.loads(orig_cfg)
    split_cfg_raw["text_config"]["unpadded_vocab_size"] = cfg.text.unpadded_vocab_size + 6
    split_cfg_raw["text_config"]["vocab_size"] = cfg.text.vocab_size + 16
    split_cfg_raw["text_config"]["eos_token_id"] = [e + 6 for e in cfg.text.eos_token_ids]
    split_cfg_raw["text_config"]["pad_token_id"] = cfg.text.pad_token_id + 6
    split_cfg_raw["image_token_id"] = cfg.image_token_id + 6
    split_dir = tmp_path / "ns_split_min"
    split_dir.mkdir()
    (split_dir / "config.json").write_text(json.dumps(split_cfg_raw), encoding="utf-8")
    split_cfg = Inkling2LoopConfig.from_dir(split_dir)
    (split_dir / "tokenizer.json").write_text(json.dumps(split_tok_doc), encoding="utf-8")
    _, base_split_min = _validate_tokenizer_doc(split_dir / "tokenizer.json", split_cfg)
    # Replacing an unused token with non-special "hi" splits "Thinking" into T + "hi" + n + k + "ing"
    # (5 tokens) vs merged "Think" + "ing" (2 tokens) -> +3 tokens on the effort string.
    split_unused = next(
        a for a in split_tok_doc["added_tokens"] if a["content"].startswith("<|unused_")
    )
    split_unused["content"] = "hi"
    split_unused["special"] = False
    (split_dir / "tokenizer.json").write_text(json.dumps(split_tok_doc), encoding="utf-8")
    _, added_split_min = _validate_tokenizer_doc(split_dir / "tokenizer.json", split_cfg)
    assert added_split_min == base_split_min + 3
    with pytest.raises(ValueError, match="max_sequence_length for task 'images_text_to_text'"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=split_dir,
                output_path=tmp_path / "split_cap.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="bf16",
                max_sequence_length=added_split_min,
            ),
            object(),
        )

    # Non-finite FP32 and BF16 checkpoint tensors (e.g. router weights) must fail fast on load.
    all_t = load_file(str(ckpt / "model.safetensors"))
    for tag, tensor_name, bad_val in (
        ("fp32_nan", "model.llm.layers.0.mlp.gate.weight", float("nan")),
        ("bf16_inf", "model.llm.embed.weight", float("inf")),
    ):
        bad_t = dict(all_t)
        mut = bad_t[tensor_name].clone()
        mut.reshape(-1)[0] = bad_val
        bad_t[tensor_name] = mut
        bad_dir = tmp_path / f"nonfinite_{tag}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(orig_cfg, encoding="utf-8")
        save_file(bad_t, str(bad_dir / "model.safetensors"))
        with SafetensorsCheckpoint(bad_dir) as reader:
            with pytest.raises(ValueError, match="Non-finite"):
                if tag.startswith("fp32"):
                    reader.fp32(tensor_name, tuple(mut.shape))
                else:
                    reader.bf16(tensor_name, tuple(mut.shape))

    # 3b. BPE counter applies leftmost highest-priority merge one at a time, matching native runtime.
    competing_vocab = {
        tok: i for i, tok in enumerate(("T", "h", "i", "n", "k", "g", "in", "ink", "inki", "inkin"))
    }
    competing_ranks = {("in", "k"): 0, ("ink", "i"): 1, ("ink", "in"): 2, ("i", "n"): 3}
    assert _bpe_token_count(("Thinking",), competing_vocab, competing_ranks, False) == 5

    # 4. Multimodal build rejects max_sequence_length too small for a 1-tile formatted prompt
    #    across all supported reasoning efforts (including default 0.9 / 0.99);
    #    default max_sequence_length clamps to max_position_embeddings when < 4096.
    _, min_mm_input = _validate_tokenizer_doc(tok_path, cfg)
    # Byte-only synthetic tokenizer: "Thinking effort level: 0.99" (27 bytes) + 7 control/image = 34.
    assert min_mm_input == 34
    with pytest.raises(ValueError, match="max_sequence_length for task 'images_text_to_text'"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=ckpt,
                output_path=tmp_path / "tiny_cap.bundle",
                family="inkling2_loop",
                task="images_text_to_text",
                backend="trt",
                precision="bf16",
                max_sequence_length=min_mm_input,
            ),
            object(),
        )

    small_pos_dir = tmp_path / "small_pos_ckpt"
    small_pos_dir.mkdir()
    small_cfg = json.loads(orig_cfg)
    small_cfg["text_config"]["max_position_embeddings"] = 64
    (small_pos_dir / "config.json").write_text(json.dumps(small_cfg), encoding="utf-8")
    (small_pos_dir / "tokenizer.json").write_text(orig_tok, encoding="utf-8")
    shutil.copy2(ckpt / "model.safetensors", small_pos_dir / "model.safetensors")

    # Default max_sequence_length=None clamps to 64 and passes capacity=64 to write_language_decoder.
    class _CaptureHeaderWriter:
        def set_header(self, **_kwargs):
            pass

        def add_bytes(self, _name: str, _data: bytes):
            pass

    import types

    import families.inkling2_loop as inkling_pkg

    captured_decoder_args: dict[str, int] = {}

    def _fake_write_language_decoder(
        _ckpt, _writer, _cfg, *, chunk: int, capacity: int, verbose: bool
    ):
        captured_decoder_args["chunk"] = chunk
        captured_decoder_args["capacity"] = capacity
        raise RuntimeError("capacity_captured")

    fake_decoder = types.ModuleType("families.inkling2_loop.decoder")
    fake_decoder.write_language_decoder = _fake_write_language_decoder  # type: ignore[attr-defined]
    fake_vision = types.ModuleType("families.inkling2_loop.vision")
    fake_vision.build_vision_engine = lambda *a, **k: b""  # type: ignore[attr-defined]
    fake_vision.load_vision_weights = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "families.inkling2_loop.decoder", fake_decoder)
    monkeypatch.setitem(sys.modules, "families.inkling2_loop.vision", fake_vision)
    if hasattr(inkling_pkg, "decoder"):
        monkeypatch.setattr(inkling_pkg, "decoder", fake_decoder)
    if hasattr(inkling_pkg, "vision"):
        monkeypatch.setattr(inkling_pkg, "vision", fake_vision)

    with pytest.raises(RuntimeError, match="capacity_captured"):
        build_inkling2_loop(
            BuildRequest(
                model_dir=small_pos_dir,
                output_path=tmp_path / "small_pos.bundle",
                family="inkling2_loop",
                task="text_continuation",
                backend="trt",
                precision="bf16",
            ),
            _CaptureHeaderWriter(),
        )
    assert captured_decoder_args["capacity"] == 64
    assert captured_decoder_args["chunk"] == 32

    # 5. Combined decoded weight overflow rejected for both MXFP8 (layer 1) and NVFP4 (layer 0).
    class _SinkWriter:
        def open_section(self, _name: str):
            return io.BytesIO()

    all_tensors = load_file(str(ckpt / "model.safetensors"))
    ovf_mx = dict(all_tensors)
    w = ovf_mx["model.llm.layers.1.mlp.experts.w13_weight"].view(torch.uint8).clone()
    w.reshape(-1)[0] = 0x48  # FP8 E4M3 4.0
    ovf_mx["model.llm.layers.1.mlp.experts.w13_weight"] = w.view(torch.float8_e4m3fn)
    s = ovf_mx["model.llm.layers.1.mlp.experts.w13_weight_scale"].clone()
    s.reshape(-1)[0] = 254  # E8M0 2^127 -> 4.0 * 2^127 = 2^129 overflows FP32/BF16
    ovf_mx["model.llm.layers.1.mlp.experts.w13_weight_scale"] = s
    ovf_mx_dir = tmp_path / "ovf_mxfp8"
    ovf_mx_dir.mkdir()
    (ovf_mx_dir / "config.json").write_text(orig_cfg, encoding="utf-8")
    save_file(ovf_mx, str(ovf_mx_dir / "model.safetensors"))
    with SafetensorsCheckpoint(ovf_mx_dir) as reader:
        with pytest.raises(ValueError, match="Decoded MXFP8 w13 weights overflow"):
            write_layer_experts(reader, _SinkWriter(), cfg.text, 1)

    ovf_nv4 = dict(all_tensors)
    q = ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight"].clone()
    q.reshape(-1)[0] = 0x07  # E2M1 +6.0
    ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight"] = q
    sc = ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight_scale"].view(torch.uint8).clone()
    sc.reshape(-1)[0] = 0x38  # FP8 E4M3 1.0
    ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight_scale"] = sc.view(torch.float8_e4m3fn)
    ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight_amax"] = torch.full(
        (cfg.text.n_routed_experts,), 1.0e38, dtype=torch.float32
    )
    ovf_nv4["model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"] = torch.tensor(
        [1.0], dtype=torch.float32
    )
    ovf_nv4_dir = tmp_path / "ovf_nvfp4"
    ovf_nv4_dir.mkdir()
    (ovf_nv4_dir / "config.json").write_text(orig_cfg, encoding="utf-8")
    save_file(ovf_nv4, str(ovf_nv4_dir / "model.safetensors"))
    with SafetensorsCheckpoint(ovf_nv4_dir) as reader:
        with pytest.raises(ValueError, match="Decoded NVFP4 w2 weights overflow"):
            write_layer_experts(reader, _SinkWriter(), cfg.text, 0)

    # Boundary case: exact FP64 3.0 * 1.0 * 0x1.54aaaap126 == 0x1.feffffp127 < 0x1.ffp127,
    # while RN-FP32 (3.0f * 1.0f) * 0x1.54aaaap126f rounds up to 0x1.ffp127 (BF16 inf).
    # Zero all packed nibbles and scales first so only this single magnitude-3 nibble can trigger.
    bnd_nv4 = dict(all_tensors)
    q_bnd = torch.zeros_like(bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight"])
    q_bnd.reshape(-1)[0] = 0x05  # E2M1 +3.0
    bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight"] = q_bnd
    sc_bnd = torch.zeros_like(
        bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight_scale"].view(torch.uint8)
    )
    sc_bnd.reshape(-1)[0] = 0x38  # FP8 E4M3 1.0
    bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight_scale"] = sc_bnd.view(torch.float8_e4m3fn)
    bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight_amax"] = torch.full(
        (cfg.text.n_routed_experts,), float.fromhex("0x1.54aaaap126"), dtype=torch.float32
    )
    bnd_nv4["model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"] = torch.tensor(
        [1.0], dtype=torch.float32
    )
    bnd_nv4_dir = tmp_path / "bnd_nvfp4"
    bnd_nv4_dir.mkdir()
    (bnd_nv4_dir / "config.json").write_text(orig_cfg, encoding="utf-8")
    save_file(bnd_nv4, str(bnd_nv4_dir / "model.safetensors"))
    with SafetensorsCheckpoint(bnd_nv4_dir) as reader:
        with pytest.raises(ValueError, match="Decoded NVFP4 w2 weights overflow"):
            write_layer_experts(reader, _SinkWriter(), cfg.text, 0)
