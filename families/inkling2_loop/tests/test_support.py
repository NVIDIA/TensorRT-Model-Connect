# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Inkling2-Loop discovery, config validation, and manifest integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.inkling2_loop.config import Inkling2ImageProcessorConfig, Inkling2LoopConfig
from families.inkling2_loop.model import build as build_inkling2_loop
from families.inkling2_loop.model import validate_tokenizer_and_specials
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
        {"id": bad_tok["added_tokens"][0]["id"], "content": "<|dup|>", "special": True}
    )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_tokenizer_and_specials(tok_path, cfg)

    bad_tok = json.loads(orig_tok)
    base_tok = next(iter(bad_tok["model"]["vocab"]))
    bad_tok["added_tokens"].append(
        {"id": cfg.text.unpadded_vocab_size - 1, "content": base_tok, "special": False}
    )
    tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate|Conflicting"):
        validate_tokenizer_and_specials(tok_path, cfg)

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

    unmatched_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).with_name("test_e2e.py")),
            "--e2e-model",
            "other_family",
            "--e2e-testcase",
            "nonexistent-case",
            "-q",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unmatched_proc.returncode != 0, unmatched_proc.stdout + unmatched_proc.stderr
    assert "No collected E2E testcase matched" in unmatched_proc.stdout + unmatched_proc.stderr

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
