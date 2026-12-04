# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Qwen4-MoE configuration, checkpoint validation, table serialization, and reference."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from families.qwen4_moe.checkpoint import SafetensorsCheckpoint
from families.qwen4_moe.config import load_config
from families.qwen4_moe.model import _validate_tokenizer_and_specials, build
from families.qwen4_moe.moe import EXPERT_MAGIC, write_layer_experts
from families.qwen4_moe.ple import write_ngram_table
from families.qwen4_moe.tests.synthetic_checkpoint import create_tiny_qwen4_moe_checkpoint


class _MemoryWriter:
    def __init__(self) -> None:
        self.sections: dict[str, bytes] = {}
        self.jsons: dict[str, dict] = {}

    def open_section(self, name: str):
        buf = io.BytesIO()
        sections = self.sections

        class _Ctx:
            def __enter__(self):
                return buf

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None:
                    sections[name] = buf.getvalue()

        return _Ctx()

    def add_json(self, name: str, payload: dict) -> None:
        self.jsons[name] = payload


def test_config_loads_synthetic_and_rejects_bad_types(tmp_path):
    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "tiny")
    cfg = load_config(ckpt)
    assert cfg.text.hidden_size == 32
    assert cfg.text.num_hidden_layers == 4
    assert cfg.text.ple_layer_ids == (2,)
    assert cfg.vision.depth == 2

    # Bool coerced as int must be rejected.
    raw = json.loads((ckpt / "config.json").read_text())
    raw["text_config"]["hidden_size"] = True
    (ckpt / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="integer"):
        load_config(ckpt)

    # Duplicate JSON key must be rejected.
    (ckpt / "config.json").write_text('{"model_type": "qwen4_moe", "model_type": "qwen4_moe"}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(ckpt)


def test_config_rejects_unsupported_options_and_nulls(tmp_path):
    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "tiny")
    orig = json.loads((ckpt / "config.json").read_text())

    # Quantized checkpoint rejected.
    bad = json.loads(json.dumps(orig))
    bad["quantization_config"] = {"quant_method": "modelopt"}
    (ckpt / "config.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="unquantized"):
        load_config(ckpt)

    # Explicit null on required generation_config eos_token_id rejected.
    (ckpt / "config.json").write_text(json.dumps(orig))
    (ckpt / "generation_config.json").write_text(json.dumps({"eos_token_id": None}))
    with pytest.raises(ValueError, match="eos_token_id"):
        load_config(ckpt)

    # Omitted text_config fields fall back to Qwen4MoeTextConfig defaults and remain validated.
    (ckpt / "generation_config.json").write_text(json.dumps({"eos_token_id": [262, 260]}))
    minimal = json.loads(json.dumps(orig))
    del minimal["text_config"]["norm_topk_prob"]
    del minimal["text_config"]["attention_bias"]
    (ckpt / "config.json").write_text(json.dumps(minimal))
    cfg = load_config(ckpt)
    assert cfg.text.norm_topk_prob is True
    assert cfg.text.attention_bias is False


def test_request_and_tokenizer_validation(tmp_path):
    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "tiny")
    cfg = load_config(ckpt)
    ids = _validate_tokenizer_and_specials(ckpt / "tokenizer-compat" / "tokenizer.json", cfg)
    assert ids["image_pad"] == cfg.image_token_id
    assert ids["think_start"] == 267

    # Build-time tokenizer validator must reject duplicate keys, mixed merges, and non-contiguous added IDs.
    tok_path = ckpt / "tokenizer-compat" / "tokenizer.json"
    orig_tok = json.loads(tok_path.read_text())
    bad_dup = tmp_path / "dup_tok.json"
    bad_dup.write_text('{"version": "1.0", "version": "1.0"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_tokenizer_and_specials(bad_dup, cfg)

    bad_mix = json.loads(json.dumps(orig_tok))
    bad_mix["model"]["merges"] = ["h e", ["l", "l"]]
    bad_mix_path = tmp_path / "mix_tok.json"
    bad_mix_path.write_text(json.dumps(bad_mix), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed"):
        _validate_tokenizer_and_specials(bad_mix_path, cfg)

    bad_gap = json.loads(json.dumps(orig_tok))
    bad_gap["added_tokens"][0]["id"] = 265
    bad_gap_path = tmp_path / "gap_tok.json"
    bad_gap_path.write_text(json.dumps(bad_gap), encoding="utf-8")
    with pytest.raises(ValueError, match="non-contiguous"):
        _validate_tokenizer_and_specials(bad_gap_path, cfg)

    req = SimpleNamespace(
        model_dir=ckpt,
        family="qwen4_moe",
        task="images_text_to_text",
        backend="trt",
        precision="bf16",
        quantization=None,
        max_sequence_length=64,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        verbose=False,
    )

    for field, bad_val, exc_type in (
        ("precision", "fp16", ValueError),
        ("quantization", "fp8", ValueError),
        ("tensor_parallel_size", 2, ValueError),
        ("dynamic_kv_cache", True, NotImplementedError),
        ("task", "vision_language_generation", ValueError),
        ("image_height", 224, ValueError),
        ("mtp_seq_len", 2, ValueError),
    ):
        mutated = SimpleNamespace(**vars(req))
        setattr(mutated, field, bad_val)
        with pytest.raises(exc_type):
            build(mutated, _MemoryWriter())


def test_ple_and_expert_serialization(tmp_path):
    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "tiny")
    cfg = load_config(ckpt)
    writer = _MemoryWriter()
    with SafetensorsCheckpoint(ckpt) as reader:
        meta = write_ngram_table(reader, cfg.text, writer)
        write_layer_experts(reader, writer, 0, cfg.text)

    assert meta["table_rows"] == 160
    assert meta["head_dim"] == cfg.text.ple_head_dim
    assert len(writer.sections["ngram_bf16.bin"]) == 160 * cfg.text.ple_head_dim * 2
    expected_expert_bytes = 4 + (2 * cfg.text.moe_intermediate_size * cfg.text.hidden_size + cfg.text.hidden_size * cfg.text.moe_intermediate_size) * 2
    for eid in range(cfg.text.num_experts):
        blob = writer.sections[f"expert.0.{eid}.bin"]
        assert blob[:4] == EXPERT_MAGIC
        assert len(blob) == expected_expert_bytes


def test_pytorch_reference_cpu_forward(tmp_path):
    torch = pytest.importorskip("torch")
    from families.qwen4_moe.tests.pytorch_reference import (
        Qwen4MoeReference,
        preprocess_frames_reference,
    )

    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "tiny")
    with Qwen4MoeReference(ckpt, device="cpu") as ref:
        img = np.full((32, 32, 3), 120, dtype=np.uint8)
        patches, grid = preprocess_frames_reference([img], ref.cfg, video=False)
        vis_feats = ref.encode_visual(patches, grid)
        assert vis_feats.shape == (4, ref.cfg.text.hidden_size)
        assert torch.isfinite(vis_feats).all()

        ids = [261, 263, 265, 265, 265, 265, 264, 259, 262]
        positions = [(0, 0, 0), (1, 1, 1), (2, 2, 2), (2, 2, 3), (2, 3, 2), (2, 3, 3), (4, 4, 4), (5, 5, 5), (6, 6, 6)]
        mask = [0, 0, 1, 1, 1, 1, 0, 0, 0]
        logits = ref.forward_full(ids, positions, mask, vis_feats)
        assert logits.shape == (len(ids), ref.cfg.text.vocab_size)
        assert torch.isfinite(logits).all()


def test_e2e_selection_checks_both_filters_without_reading_sibling_files():
    """Verify _check_selection validates combined selectors via pytest item metadata only."""
    from pathlib import Path

    from families.qwen4_moe.tests.test_e2e import _check_selection

    class _FakeConfig:
        def __init__(self, models=(), cases=()):
            self._opts = {
                "--e2e-model": list(models),
                "--e2e-testcase": list(cases),
                "--e2e-models-file": None,
            }

        def getoption(self, name, default=None):
            return self._opts.get(name, default)

    def _item(family_dir: str, case_name: str):
        return SimpleNamespace(
            originalname="test_e2e",
            path=Path(f"/nonexistent/families/{family_dir}/tests/test_e2e.py"),
            callspec=SimpleNamespace(params={"case_name": case_name}),
        )

    items = [
        _item("qwen4_moe", "qwen4-35b-a3b-bf16-image"),
        _item("qwen3_5", "qwen35-4b"),
        _item("qwen3_vl_moe", "qwen3-vl-moe-vehicle"),
    ]

    def _req(models=(), cases=()):
        return SimpleNamespace(config=_FakeConfig(models, cases), session=SimpleNamespace(items=items))

    # 1. Exact Qwen4 selections run without skip or fail.
    _check_selection(_req(models=["qwen4_moe"]), "qwen4-35b-a3b-bf16-image")
    _check_selection(_req(models=["qwen4-35b-a3b-bf16"]), "qwen4-35b-a3b-bf16-image")
    _check_selection(_req(cases=["qwen4-35b-a3b-bf16-image"]), "qwen4-35b-a3b-bf16-image")

    # 2. Bogus testcase fails EVEN when --e2e-model selects another family (checked before early skip).
    with pytest.raises(pytest.fail.Exception):
        _check_selection(_req(models=["qwen3_5"], cases=["not-a-case"]), "qwen4-35b-a3b-bf16-image")

    # 3. Mismatched combined --e2e-model and --e2e-testcase fail when no collected item matches both
    #    (including when an unrelated/typo token is combined with qwen4_moe).
    with pytest.raises(pytest.fail.Exception):
        _check_selection(_req(models=["qwen4_moe"], cases=["qwen35-4b"]), "qwen4-35b-a3b-bf16-image")
    with pytest.raises(pytest.fail.Exception):
        _check_selection(
            _req(models=["qwen4_moe,typo"], cases=["qwen35-4b"]), "qwen4-35b-a3b-bf16-image"
        )
    with pytest.raises(pytest.fail.Exception):
        _check_selection(
            _req(models=["qwen4-35b-a3b-bf16"], cases=["qwen35-4b"]), "qwen4-35b-a3b-bf16-image"
        )

    # 4. Valid other-family selections (including combined and manifest selectors) skip cleanly
    #    without touching any sibling-family files (paths are /nonexistent/...).
    for models, cases in (
        (["qwen3_vl_moe"], []),
        (["qwen3-vl-30b-a3b-instruct"], []),
        (["qwen3_vl_moe,qwen4_moe"], ["qwen3-vl-moe-vehicle"]),
        (["qwen3-vl-30b-a3b-instruct"], ["qwen3-vl-moe-vehicle"]),
        ([], ["qwen35-4b"]),
    ):
        with pytest.raises(pytest.skip.Exception):
            _check_selection(_req(models=models, cases=cases), "qwen4-35b-a3b-bf16-image")
