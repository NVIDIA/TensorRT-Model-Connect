# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for RoFormer configuration, tokenizer assets, weights, and graph wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.roformer import checkpoint as ckpt_mod, model as model_mod
from tensorrt_model_connect import BuildRequest


def _write_minimal_checkpoint(
    directory: Path,
    *,
    config_overrides: dict | None = None,
    omit_keys: tuple[str, ...] = (),
    nested_tokenizer: bool = True,
    untied_decoder: bool = False,
) -> dict:
    torch = pytest.importorskip("torch")
    cfg = {
        "architectures": ["RoFormerForMaskedLM"],
        "model_type": "roformer",
        "vocab_size": 8,
        "embedding_size": 8,
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 16,
        "pad_token_id": 0,
        "type_vocab_size": 2,
        "rotary_value": False,
        "tie_word_embeddings": True,
    }
    if config_overrides:
        cfg.update(config_overrides)
    for key in omit_keys:
        cfg.pop(key, None)
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tok_dir = directory / "tokenizer" if nested_tokenizer else directory
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "C", "N", "O"][: cfg["vocab_size"]]
    while len(vocab_tokens) < cfg.get("vocab_size", 8):
        vocab_tokens.append(f"T{len(vocab_tokens)}")
    (tok_dir / "new_vocab.txt").write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
    (tok_dir / "new_splits.txt").write_text("C N\n", encoding="utf-8")

    parsed = ckpt_mod.load_config(directory)
    rng = torch.Generator().manual_seed(7)
    state = {
        name: torch.randn(shape, generator=rng, dtype=torch.float32) * 0.05
        for name, shape in ckpt_mod.expected_weight_shapes(parsed).items()
    }
    state["cls.predictions.bias"] = torch.zeros((parsed.vocab_size,), dtype=torch.float32)
    if untied_decoder:
        state["cls.predictions.decoder.weight"] = (
            torch.randn((parsed.vocab_size, parsed.embedding_size), generator=rng) * 0.05
        )
        state["cls.predictions.decoder.bias"] = torch.full(
            (parsed.vocab_size,), 0.25, dtype=torch.float32
        )
    else:
        state["cls.predictions.decoder.weight"] = state[
            "roformer.embeddings.word_embeddings.weight"
        ].clone()
        state["cls.predictions.decoder.bias"] = state["cls.predictions.bias"].clone()
    torch.save(state, directory / "pytorch_model.bin")
    return cfg


def test_config_omitted_defaults_match_roformer_reference(tmp_path: Path):
    minimal = {
        "architectures": ["RoFormerForMaskedLM"],
        "model_type": "roformer",
    }
    (tmp_path / "config.json").write_text(json.dumps(minimal), encoding="utf-8")
    cfg = ckpt_mod.load_config(tmp_path)
    assert cfg.vocab_size == 50000
    assert cfg.hidden_size == 768
    assert cfg.embedding_size == 768
    assert cfg.num_hidden_layers == 12
    assert cfg.num_attention_heads == 12
    assert cfg.intermediate_size == 3072
    assert cfg.max_position_embeddings == 1536
    assert cfg.type_vocab_size == 2
    assert cfg.pad_token_id == 0
    assert cfg.rotary_value is False
    assert cfg.tie_word_embeddings is True


@pytest.mark.parametrize(
    "override,match",
    [
        ({"vocab_size": 8.0}, "vocab_size"),
        ({"vocab_size": True}, "vocab_size"),
        ({"vocab_size": None}, "vocab_size"),
        ({"hidden_size": 10, "num_attention_heads": 2}, "head width must be even"),
        ({"hidden_size": 12, "num_attention_heads": 5}, "divisible"),
        ({"is_decoder": True}, "is_decoder=False"),
        ({"add_cross_attention": True}, "add_cross_attention=False"),
        ({"hidden_act": "relu"}, "hidden_act"),
        ({"chunk_size_feed_forward": 4}, "chunk_size_feed_forward must be 0"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": 1e-45}, "layer_norm_eps"),
        ({"layer_norm_eps": float("nan")}, "layer_norm_eps"),
        ({"layer_norm_eps": 10**400}, "layer_norm_eps"),
        ({"pad_token_id": 8}, "pad_token_id"),
        ({"rotary_value": 0}, "rotary_value"),
    ],
)
def test_config_rejects_invalid_types_and_unsupported_modes(
    tmp_path: Path, override: dict, match: str
):
    base = {
        "architectures": ["RoFormerForMaskedLM"],
        "model_type": "roformer",
        "vocab_size": 8,
        "hidden_size": 8,
        "num_attention_heads": 2,
    }
    base.update(override)
    (tmp_path / "config.json").write_text(json.dumps(base, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        ckpt_mod.load_config(tmp_path)


def test_config_rejects_duplicate_keys_and_raw_nul(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"roformer","model_type":"roformer","architectures":["RoFormerForMaskedLM"]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        ckpt_mod.load_config(tmp_path)

    (tmp_path / "config.json").write_bytes(
        b'{"model_type":"roformer","architectures":["RoFormerForMaskedLM"]}\x00'
    )
    with pytest.raises(ValueError, match="NUL"):
        ckpt_mod.load_config(tmp_path)


def test_tokenizer_validation_and_layout_rules(tmp_path: Path):
    _write_minimal_checkpoint(tmp_path, nested_tokenizer=False)
    cfg = ckpt_mod.load_config(tmp_path)
    assets = ckpt_mod.load_tokenizer_assets(tmp_path, cfg)
    assert assets.pad_token_id == 0
    assert assets.mask_token_id == 4

    # Partial nested directory must not silently fall back to flat files
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "new_vocab.txt").write_bytes(assets.vocab_bytes)
    with pytest.raises(FileNotFoundError, match="incomplete RoFormer tokenizer directory"):
        ckpt_mod.load_tokenizer_assets(tmp_path, cfg)

    # Invalid merge line (3 tokens) and Unicode separator in vocab rejected
    (tmp_path / "tokenizer" / "new_splits.txt").write_text("C N O\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid RoFormer SPE merge rule"):
        ckpt_mod.load_tokenizer_assets(tmp_path, cfg)

    (tmp_path / "tokenizer" / "new_splits.txt").write_text("C N\n", encoding="utf-8")
    (tmp_path / "tokenizer" / "new_vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\u0085N\nO\nS\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="contains whitespace"):
        ckpt_mod.load_tokenizer_assets(tmp_path, cfg)

    (tmp_path / "tokenizer" / "new_vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\x7fN\nO\nS\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="contains whitespace"):
        ckpt_mod.load_tokenizer_assets(tmp_path, cfg)


def test_weights_validation_and_projection_or_tying(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    # Distinct embedding_size != hidden_size requires embeddings_project
    _write_minimal_checkpoint(
        tmp_path, config_overrides={"embedding_size": 4, "hidden_size": 8}, untied_decoder=True
    )
    cfg = ckpt_mod.load_config(tmp_path)
    weights = ckpt_mod.load_weights(tmp_path, cfg)
    assert weights["roformer.embeddings_project.weight"].shape == (8, 4)
    assert np.allclose(weights["cls.predictions.decoder.bias"], 0.25)

    # Unexpected classifier tensor is rejected from data.pkl BEFORE reading any data/* blob
    import zipfile

    state = ckpt_mod._open_torch_checkpoint(tmp_path, cfg)
    state["classifier.dense.weight"] = torch.zeros((2, 8))
    torch.save(state, tmp_path / "pytorch_model.bin")
    data_reads = 0
    orig_zf_open = zipfile.ZipFile.open

    def spy_zf_open(self, name, *args, **kwargs):
        nonlocal data_reads
        key = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
        if "/data/" in key or key.startswith("data/"):
            data_reads += 1
        return orig_zf_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="unexpected RoFormer checkpoint tensors"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0, "header check must reject unexpected tensors before opening data/*"

    # Shape mismatch is also rejected before opening any data/* storage blob
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)
    del state["classifier.dense.weight"]
    bad_shape = dict(state)
    bad_shape["roformer.encoder.layer.0.intermediate.dense.weight"] = torch.zeros((32, 8))
    torch.save(bad_shape, tmp_path / "pytorch_model.bin")
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="must have shape"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0, "header check must reject wrong shapes before opening data/*"

    # Craft a strided tensor view whose shape matches (16, 8) but stride (16, 1) needs 248 > 128 floats
    strided_buf = torch.zeros(128, dtype=torch.float32)
    strided_view = torch.as_strided(strided_buf[:8], size=(16, 8), stride=(0, 1))
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)
    torch.save({**state, "roformer.encoder.layer.0.intermediate.dense.weight": strided_view}, tmp_path / "pytorch_model.bin")

    src_zip = tmp_path / "pytorch_model.bin"
    patched_zip = tmp_path / "pytorch_model.patched.bin"
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(patched_zip, "w") as zout:
        for info in zin.infolist():
            raw_bytes = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                raw_bytes = raw_bytes.replace(b"K\x00K\x01\x86", b"K\x10K\x01\x86", 1)
            zout.writestr(info, raw_bytes)
    patched_zip.replace(src_zip)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="exceeds declared storage extent"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0, "header check must reject out-of-bounds stride before opening data/*"
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    # Biases, LayerNorm weights, and token_type_embeddings row 0 stay in FP32 and may exceed 65,504
    fp32_kept = dict(state)
    fp32_kept["roformer.embeddings.LayerNorm.weight"] = torch.full((4,), 70000.0)
    fp32_kept["roformer.embeddings.token_type_embeddings.weight"] = torch.full((2, 4), 70000.0)
    fp32_kept["roformer.encoder.layer.0.intermediate.dense.bias"] = torch.full((16,), 70000.0)
    torch.save(fp32_kept, tmp_path / "pytorch_model.bin")
    model_mod._check_storage_finiteness(ckpt_mod.load_weights(tmp_path, cfg), "fp16")

    # Untied checkpoint missing cls.predictions.decoder.bias must fail even if cls.predictions.bias exists
    untied_cfg = ckpt_mod.RoFormerConfigSpec(
        **{**cfg.__dict__, "tie_word_embeddings": False}
    )
    missing_dec_bias = dict(state)
    del missing_dec_bias["cls.predictions.decoder.bias"]
    torch.save(missing_dec_bias, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="missing cls.predictions.decoder.bias"):
        ckpt_mod.load_weights(tmp_path, untied_cfg)

    # Oversized backing storage relative to tensor shape is rejected before opening data/*
    huge_storage = torch.zeros(1024, dtype=torch.float32)
    oversized_slice = dict(state)
    oversized_slice["roformer.embeddings.LayerNorm.bias"] = huge_storage[:4]
    torch.save(oversized_slice, tmp_path / "pytorch_model.bin")
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="exceeds expected tensor capacity"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0, "header check must reject oversized backing storage before opening data/*"
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    # Duplicate ZIP member names are rejected from header before opening data/*
    dup_zip = tmp_path / "pytorch_model.dup.bin"
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dup_zip, "w") as zout:
        first_info = zin.infolist()[0]
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr(first_info.filename, zin.read(first_info.filename))
    dup_zip.replace(src_zip)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="duplicate archive entry"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0, "duplicate ZIP entry must be rejected before opening data/*"
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    # Oversized metadata entry (/version) inside ZIP is rejected before opening data/*
    torch.save(state, src_zip)
    meta_zip = tmp_path / "pytorch_model.meta.bin"
    max_orig_meta = 0
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(meta_zip, "w") as zout:
        for info in zin.infolist():
            if "/data/" not in info.filename and not info.filename.endswith("/version"):
                max_orig_meta = max(max_orig_meta, info.file_size)
            if info.filename.endswith("/version"):
                zout.writestr(info.filename, b"3" * (max_orig_meta + 4096))
            else:
                zout.writestr(info, zin.read(info.filename))
    meta_zip.replace(src_zip)
    monkeypatch.setattr(ckpt_mod, "_MAX_META_ENTRY_BYTES", max_orig_meta + 512)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="metadata entry .*version exceeds size bounds"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0
    monkeypatch.setattr(ckpt_mod, "_MAX_META_ENTRY_BYTES", 4 * 1024 * 1024)
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    # Leading junk bytes before ZIP local file header are rejected (no legacy format disagreement)
    torch.save(state, src_zip)
    prefixed_bytes = b"JUNK" + src_zip.read_bytes()
    src_zip.write_bytes(prefixed_bytes)
    with pytest.raises(ValueError, match="byte 0|central directory"):
        ckpt_mod.load_weights(tmp_path, cfg)

    # OrderedDict with PyTorch _metadata attribute (emits BUILD opcode) loads cleanly,
    # while compressed (ZIP_DEFLATED) archive entries are rejected before decompression.
    from collections import OrderedDict

    od_meta = OrderedDict(state)
    od_meta._metadata = {"": {"version": 1}}
    torch.save(od_meta, src_zip)
    assert "roformer.embeddings.word_embeddings.weight" in ckpt_mod.load_weights(tmp_path, cfg)

    deflated_zip = tmp_path / "pytorch_model.deflated.bin"
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        deflated_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
    deflated_zip.replace(src_zip)
    with pytest.raises(ValueError, match="ZIP_STORED"):
        ckpt_mod.load_weights(tmp_path, cfg)

    # Value-changing _rebuild_tensor_v2 metadata (e.g. negative-view bit on FP16) is rejected,
    # while valid shared-storage views with nonzero storage_offset plus FP16 and BF16 storages
    # decode identically to the original fixture tensors (without calling _read_validated_archive_numpy
    # for expected values).
    neg_view = torch._neg_view(torch.ones((16, 8), dtype=torch.float16))
    neg_state = dict(state)
    neg_state["roformer.encoder.layer.0.intermediate.dense.weight"] = neg_view
    torch.save(neg_state, src_zip)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="invalid tensor"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    shared_backing = torch.linspace(-1.75, 2.25, steps=8, dtype=torch.float32)
    orig_ln_w = shared_backing[:4].clone().numpy()
    orig_ln_b = shared_backing[4:].clone().numpy()
    assert shared_backing[4:].storage_offset() == 4
    orig_fp16 = torch.linspace(-3.5, 4.5, steps=16 * 8, dtype=torch.float16).reshape(16, 8)
    orig_bf16 = torch.linspace(-6.0, 6.0, steps=8 * 16, dtype=torch.bfloat16).reshape(8, 16)
    mixed_state = dict(state)
    mixed_state["roformer.embeddings.LayerNorm.weight"] = shared_backing[:4]
    mixed_state["roformer.embeddings.LayerNorm.bias"] = shared_backing[4:]
    mixed_state["roformer.encoder.layer.0.intermediate.dense.weight"] = orig_fp16
    mixed_state["roformer.encoder.layer.0.output.dense.weight"] = orig_bf16
    torch.save(mixed_state, src_zip)
    decoded_mixed = ckpt_mod.load_weights(tmp_path, cfg)
    np.testing.assert_array_equal(decoded_mixed["roformer.embeddings.LayerNorm.weight"], orig_ln_w)
    np.testing.assert_array_equal(decoded_mixed["roformer.embeddings.LayerNorm.bias"], orig_ln_b)
    np.testing.assert_array_equal(
        decoded_mixed["roformer.encoder.layer.0.intermediate.dense.weight"],
        orig_fp16.float().numpy(),
    )
    np.testing.assert_array_equal(
        decoded_mixed["roformer.encoder.layer.0.output.dense.weight"],
        orig_bf16.float().numpy(),
    )

    # Extra unreferenced data/* storage entry inside ZIP is rejected before opening data/*
    unref_zip = tmp_path / "pytorch_model.unref.bin"
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(unref_zip, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("pytorch_model/data/999", b"\x00\x00\x00\x00")
    unref_zip.replace(src_zip)
    monkeypatch.setattr(zipfile.ZipFile, "open", spy_zf_open)
    with pytest.raises(ValueError, match="unreferenced storage entries"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert data_reads == 0
    monkeypatch.setattr(zipfile.ZipFile, "open", orig_zf_open)

    # FP16 (> 65504) and BF16 (> 3.3895314e38) constant overflows rejected before compilation
    state["roformer.encoder.layer.0.intermediate.dense.weight"][0, 0] = 70000.0
    torch.save(state, tmp_path / "pytorch_model.bin")
    loaded = ckpt_mod.load_weights(tmp_path, cfg)
    with pytest.raises(ValueError, match="overflows FP16"):
        model_mod._check_storage_finiteness(loaded, "fp16")

    loaded_bf16 = {k: v.copy() for k, v in loaded.items()}
    loaded_bf16["roformer.encoder.layer.0.intermediate.dense.weight"][0, 0] = np.float32(3.40e38)
    assert np.isfinite(loaded_bf16["roformer.encoder.layer.0.intermediate.dense.weight"]).all()
    with pytest.raises(ValueError, match="overflows BF16"):
        model_mod._check_storage_finiteness(loaded_bf16, "bf16")


def test_pairwise_rotary_tables_interleave_sin_and_cos(tmp_path: Path):
    # Position 1, head_dim=4: sin=[0.1, 0.2], cos=[0.9, 0.8]
    embed_positions = np.array(
        [[0.0, 0.0, 1.0, 1.0], [0.1, 0.2, 0.9, 0.8]], dtype=np.float32
    )
    cos_arr, sin_arr = model_mod._rotary_tables(embed_positions, length=2, head_dim=4)
    assert cos_arr.shape == (1, 2, 4)
    assert sin_arr.shape == (1, 2, 4)
    np.testing.assert_allclose(sin_arr[0, 1], [0.1, 0.1, 0.2, 0.2])
    np.testing.assert_allclose(cos_arr[0, 1], [0.9, 0.9, 0.8, 0.8])

    # Canonical ordered vocabulary ID changes on token swap and stays stable for identical order
    id_a = model_mod.vocabulary_id_for_bytes(b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\nN\n")
    id_a_dup = model_mod.vocabulary_id_for_bytes(b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nC\nN\n")
    id_swapped = model_mod.vocabulary_id_for_bytes(b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nN\nC\n")
    assert id_a == id_a_dup
    assert id_a != id_swapped

    # Non-contiguous gap between central directory and EOCD is rejected before ZipFile parses
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", b"stub")
    raw_zip = buf.getvalue()
    ckpt_mod._check_zip_eocd_bounds(io.BytesIO(raw_zip))
    eocd_idx = raw_zip.rfind(b"PK\x05\x06")
    gap_zip = raw_zip[:eocd_idx] + (b"\x00" * 16) + raw_zip[eocd_idx:]
    with pytest.raises(ValueError, match="central directory exceeds bounds"):
        ckpt_mod._check_zip_eocd_bounds(io.BytesIO(gap_zip))

    # Valid ZIP64 passes, while ZIP64 with non-contiguous EOCD or gap before locator is rejected
    import struct

    buf64 = io.BytesIO()
    with zipfile.ZipFile(buf64, "w") as zf64:
        zf64._allowZip64 = True
        zi = zipfile.ZipInfo("archive/data.pkl")
        with zf64.open(zi, "w", force_zip64=True) as member:
            member.write(b"stub64")
        # Synthesize explicit ZIP64 EOCD + locator when archive is small:
    raw_std = buf64.getvalue()
    std_eocd_pos = raw_std.rfind(b"PK\x05\x06")
    _, _, _, _, n_ent, cd_sz, cd_off, _ = struct.unpack(
        "<4sHHHHIIH", raw_std[std_eocd_pos : std_eocd_pos + 22]
    )
    z64_off = std_eocd_pos
    z64_eocd = struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, n_ent, n_ent, cd_sz, cd_off)
    z64_loc = struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_off, 1)
    eocd64 = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    valid_z64 = raw_std[:std_eocd_pos] + z64_eocd + z64_loc + eocd64
    ckpt_mod._check_zip_eocd_bounds(io.BytesIO(valid_z64))
    gap_cd_z64 = raw_std[:std_eocd_pos] + (b"\x00" * 8) + z64_eocd + struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_off + 8, 1) + eocd64
    with pytest.raises(ValueError, match="central directory exceeds bounds"):
        ckpt_mod._check_zip_eocd_bounds(io.BytesIO(gap_cd_z64))
    gap_loc_z64 = raw_std[:std_eocd_pos] + z64_eocd + (b"\x00" * 8) + z64_loc + eocd64
    with pytest.raises(ValueError, match="ZIP64 EOCD layout is non-contiguous"):
        ckpt_mod._check_zip_eocd_bounds(io.BytesIO(gap_loc_z64))


def test_combined_tensor_and_dense_storage_budgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    big_logits_cfg = ckpt_mod.RoFormerConfigSpec(
        vocab_size=262144,
        embedding_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=16384,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        rotary_value=False,
        tie_word_embeddings=True,
    )
    with pytest.raises(ValueError, match="logits tensor"):
        model_mod._validate_tensor_budgets(big_logits_cfg, length=1024)

    big_attn_cfg = ckpt_mod.RoFormerConfigSpec(
        **{**big_logits_cfg.__dict__, "vocab_size": 16, "num_attention_heads": 32}
    )
    with pytest.raises(ValueError, match="attention matrix"):
        model_mod._validate_tensor_budgets(big_attn_cfg, length=4096)

    big_ffn_cfg = ckpt_mod.RoFormerConfigSpec(
        **{
            **big_logits_cfg.__dict__,
            "vocab_size": 16,
            "num_attention_heads": 1,
            "intermediate_size": 65536,
        }
    )
    with pytest.raises(ValueError, match="activation tensor"):
        model_mod._validate_tensor_budgets(big_ffn_cfg, length=2048)

    # Dense FP32 expansion budget rejects broadcast stride-0 tensors exceeding budget
    _write_minimal_checkpoint(tmp_path, config_overrides={"intermediate_size": 1024})
    cfg = ckpt_mod.load_config(tmp_path)
    state = torch.load(tmp_path / "pytorch_model.bin", weights_only=True)
    tiny_elem = torch.zeros(1, dtype=torch.float32)
    # (1024, 8) dense = 32,768 B, while stride-(0,0) storage is 4 B; output.dense also (8, 1024)
    state["roformer.encoder.layer.0.intermediate.dense.weight"] = torch.as_strided(
        tiny_elem, size=(1024, 8), stride=(0, 0)
    )
    state["roformer.encoder.layer.0.output.dense.weight"] = torch.as_strided(
        tiny_elem, size=(8, 1024), stride=(0, 0)
    )
    bin_path = tmp_path / "pytorch_model.bin"
    torch.save(state, bin_path)
    import zipfile

    with zipfile.ZipFile(bin_path, "r") as zf:
        serialized_data_bytes = sum(
            info.file_size for info in zf.infolist() if "/data/" in info.filename
        )
    dense_total_bytes = sum(
        int(np.prod(shape)) * 4 for shape in ckpt_mod.expected_weight_shapes(cfg).values()
    )
    cap = serialized_data_bytes + 1024
    assert serialized_data_bytes < cap < dense_total_bytes
    monkeypatch.setattr(ckpt_mod, "_MAX_TOTAL_STORAGE_BYTES", cap)
    with pytest.raises(ValueError, match="exceeds total byte budget"):
        ckpt_mod.load_weights(tmp_path, cfg)

    # ZIP EOCD central directory entry count bound is enforced before zipfile.ZipFile opens archive
    monkeypatch.setattr(ckpt_mod, "_MAX_TOTAL_STORAGE_BYTES", 2 * 1024 * 1024 * 1024)
    monkeypatch.setattr(ckpt_mod, "_MAX_ZIP_ENTRIES", 4)
    zip_opened = False
    orig_zipfile = zipfile.ZipFile

    def spy_zipfile(*args, **kwargs):
        nonlocal zip_opened
        zip_opened = True
        return orig_zipfile(*args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zipfile)
    with pytest.raises(ValueError, match="ZIP central directory exceeds bounds"):
        ckpt_mod.load_weights(tmp_path, cfg)
    assert not zip_opened


@pytest.mark.parametrize(
    "kwargs,exc_type,match",
    [
        ({"family": "esm"}, ValueError, "family='roformer'"),
        ({"task": "text_continuation"}, ValueError, "supports only task"),
        ({"backend": "trt_rtx"}, ValueError, "supports only the 'trt' backend"),
        ({"precision": "int8"}, ValueError, "precision"),
        ({"quantization": "nvfp4"}, NotImplementedError, "quantization"),
        ({"quantization": "fp8", "precision": "fp16"}, ValueError, "precision fp32"),
        ({"fp32_layers": (0,)}, ValueError, "fp32_layers"),
        ({"max_batch_size": 2}, ValueError, "max_batch_size=1"),
        ({"tensor_parallel_size": 2}, ValueError, "tensor_parallel_size=1"),
        ({"context_parallel_size": 2}, ValueError, "context_parallel_size=1"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"mtp_seq_len": 2}, NotImplementedError, "MTP"),
        ({"image_height": 224}, ValueError, "image or video"),
        ({"max_sequence_length": 1}, ValueError, "max_sequence_length"),
        ({"max_sequence_length": 17}, ValueError, "max_sequence_length"),
        ({"max_sequence_length": True}, ValueError, "max_sequence_length"),
    ],
)
def test_build_rejects_unsupported_request_options(
    tmp_path: Path, kwargs: dict, exc_type: type[Exception], match: str
):
    _write_minimal_checkpoint(tmp_path)
    base = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "out.bundle",
        "family": "roformer",
        "task": "masked_text_to_token_scores",
        "precision": "fp32",
        "max_sequence_length": 8,
    }
    base.update(kwargs)
    request = BuildRequest(**base)
    writer = SimpleNamespace(
        set_header=lambda **_k: None, add_bytes=lambda *_a: None, add_json=lambda *_a: None
    )
    with pytest.raises(exc_type, match=match):
        model_mod.build(request, writer)
