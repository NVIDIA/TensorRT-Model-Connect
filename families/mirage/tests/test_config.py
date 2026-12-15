# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Mirage support metadata, config, CACT reader, and builder guards."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata

from .. import cact, config, graph, model, support
from . import common, reference


def _valid_config_dict() -> dict:
    return {
        "model_type": "mirage",
        "architecture": {
            "dim": 512,
            "dec_layers": 8,
            "v_dim": 64,
            "qk_dim": 48,
            "kv_heads": 2,
            "taps": 3,
            "lanes": 4,
            "sites": [3, 7],
            "orders": [2, 3],
            "slots": 18432,
            "hashes": 2,
            "rope": 100000.0,
            "canvas": 512,
            "stem": [32, 64, 128, 256, 512],
            "body_layers": 16,
            "hconv_kernel": 65,
            "mix_kernel": 3,
            "attn_layers": 12,
            "attn_heads": 4,
            "attn_kv_heads": 1,
            "attn_qk_dim": 32,
            "attn_v_dim": 64,
            "enc_rope": 10000.0,
            "registers": 4,
            "max_tokens": 1024,
            "detections": 64,
            "regions": 32,
            "dense_dim": 128,
            "reader_blocks": 4,
            "pad": 0,
            "eos": 1,
            "bos": 2,
        },
    }


def _write_config(directory: Path, payload: dict) -> Path:
    (directory / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_support_metadata() -> None:
    matched = support.describe(ModelMetadata({"model_type": "mirage"}, {}, ("mirage.cact",)))
    assert matched is not None
    assert matched.tasks == ("images_text_to_text",)
    assert matched.default_task == "images_text_to_text"
    assert matched.default_precision == "fp32"
    assert support.describe(ModelMetadata({"model_type": "other"}, {})) is None


def test_config_resolve_valid_and_derived(tmp_path: Path) -> None:
    cfg = config.resolve(_write_config(tmp_path, _valid_config_dict()))
    assert cfg.dec_q_heads == 8
    assert cfg.max_slots == 96
    assert cfg.coarse_grid == 16
    assert cfg.coarse_cells == 256
    assert cfg.max_memory_length == 352
    assert len(cact.expected_record_layout(cfg)) == 806


def test_config_rejects_bad_model_type_or_dims(tmp_path: Path) -> None:
    bad = _valid_config_dict()
    bad["model_type"] = "other"
    with pytest.raises(ValueError, match="model_type"):
        config.resolve(_write_config(tmp_path, bad))

    bad_dim = _valid_config_dict()
    bad_dim["architecture"]["dim"] = 256
    with pytest.raises(ValueError, match="dim=512"):
        config.resolve(_write_config(tmp_path, bad_dim))


def test_fwht_and_walsh_folding_equivalence() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((5, 512)).astype(np.float32)
    rt = cact.fwht_last_axis(cact.fwht_last_axis(x)) / 512.0
    np.testing.assert_allclose(rt, x, atol=1e-5)

    walsh = graph.make_walsh_matrix(512)
    np.testing.assert_allclose(walsh @ walsh.T, np.eye(512), atol=1e-12)

    g_w = rng.standard_normal((512, 65)).astype(np.float32) * 0.05
    v_w = rng.standard_normal((512, 65)).astype(np.float32) * 0.05
    o_w = rng.standard_normal((512, 65)).astype(np.float32) * 0.05
    g_b = rng.standard_normal((512,)).astype(np.float32) * 0.1

    # Unfolded vs folded HConvGLU
    hw = x @ walsh.astype(np.float32).T
    padded = np.pad(hw, ((0, 0), (32, 32)))
    win = np.lib.stride_tricks.sliding_window_view(padded, 65, axis=1)
    a_ref = np.einsum("tdk,dk->td", win, g_w) + g_b
    v_ref = np.einsum("tdk,dk->td", win, v_w)
    h_ref = a_ref * v_ref
    win_h = np.lib.stride_tricks.sliding_window_view(np.pad(h_ref, ((0, 0), (32, 32))), 65, axis=1)
    out_ref = np.einsum("tdk,dk->td", win_h, o_w) @ walsh.astype(np.float32).T

    mg, mv, mo = graph.fold_hconv_glu_weights(g_w, v_w, o_w, walsh)
    out_folded = ((x @ mg.T + g_b) * (x @ mv.T)) @ mo.T
    np.testing.assert_allclose(out_folded, out_ref, atol=2e-5)


def test_tokenizer_blob_round_trip() -> None:
    pieces = [
        ("<pad>", 0.0, 1),
        ("</s>", 0.0, 1),
        ("<s>", 0.0, 1),
        ("<unk>", 0.0, 2),
        ("<think>", 0.0, 3),
        ("l", -5.0, 0),
        ("a", -5.0, 0),
        ("n", -5.0, 0),
        ("g", -5.0, 0),
        ("la", -3.0, 0),
        ("ng", -3.0, 0),
        ("lang", -1.0, 0),
        (":", -2.0, 0),
        ("\u2581", -5.0, 0),
        ("e", -5.0, 0),
        ("\u2581e", -3.0, 0),
        ("\u2581en", -1.0, 0),
    ] + [(f"<0x{b:02X}>", 0.0, 4) for b in range(256)]
    blob = bytearray(struct.pack("<5IBBH", len(pieces), 0, 1, 2, 3, 0, 1, 0))
    for text, score, kind in pieces:
        raw = text.encode("utf-8")
        blob += struct.pack("<fBH", score, kind, len(raw)) + raw

    tok = cact.parse_tokenizer_blob(bytes(blob))
    ids = tok.encode("<think>lang: enA")
    assert ids == [4, 11, 12, 16, 17 + 0x41]
    assert tok.decode(ids) == "<think>lang: enA"


def test_build_rejects_unsupported_request_options(tmp_path: Path) -> None:
    _write_config(tmp_path, _valid_config_dict())

    def req(**overrides) -> BuildRequest:
        base = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "out.bundle",
            family="mirage",
            task="images_text_to_text",
            backend="trt",
            precision="fp32",
        )
        base.update(overrides)
        return BuildRequest(**base)

    with pytest.raises(ValueError, match="task"):
        model.build(req(task="text_generation"), None)
    with pytest.raises(ValueError, match="precision"):
        model.build(req(precision="fp16"), None)
    with pytest.raises(NotImplementedError, match="max_batch_size"):
        model.build(req(max_batch_size=2), None)
    with pytest.raises(NotImplementedError, match="tensor parallelism"):
        model.build(req(tensor_parallel_size=2), None)
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        model.build(req(dynamic_kv_cache=True), None)
    with pytest.raises(NotImplementedError, match="canvas"):
        model.build(req(image_height=256), None)
    with pytest.raises(ValueError, match="image_width must be an integer"):
        model.build(req(image_width=512.9), None)
    with pytest.raises(ValueError, match="max_sequence_length must be an integer"):
        model.build(req(max_sequence_length=64.5), None)
    with pytest.raises(NotImplementedError, match="graph_transform"):
        model.build(req(graph_transform=lambda x: x), None)
    with pytest.raises(ValueError, match="max_sequence_length"):
        model.build(req(max_sequence_length=16), None)
    with pytest.raises(FileNotFoundError, match="mirage.cact"):
        model.build(req(), None)


def test_runtime_config_matches_native_buffer_limit(tmp_path: Path) -> None:
    _write_config(tmp_path, _valid_config_dict())
    cfg = config.resolve(tmp_path)
    tok = cact.MirageTokenizer(
        pieces=(
            "<pad>",
            "</s>",
            "<s>",
            "<unk>",
            "<|en|>",
            "<|de|>",
            "<|fr|>",
            "<|es|>",
            "<|it|>",
            "<|nl|>",
            "<|pl|>",
            "<think>",
            "lang",
            ":",
            "\u2581",
            "en",
            "de",
            "fr",
            "es",
            "it",
            "nl",
            "pl",
            "\u2581en",
            "\u2581de",
            "\u2581fr",
            "\u2581es",
            "\u2581it",
            "\u2581nl",
            "\u2581pl",
            "l",
            "a",
            "n",
            "g",
        ),
        scores=(0.0,) * 33,
        types=(1, 1, 1, 2) + (0,) * 7 + (3,) + (0,) * 21,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        add_dummy_prefix=False,
        byte_fallback=False,
    )
    archive = object.__new__(cact.CactArchive)
    archive.tokenizer = tok
    archive._records = {
        ("embedding/embedding", None): (
            cact.CactRecord(cact._DTYPE_FP16, (tok.size + cfg.max_slots, cfg.dim), 0, 0, 0, 0),
            "",
        )
    }

    # Exact native limit (1 << 30 elements) must be accepted; exceeding it must fail.
    at_limit_cfg = config.MirageConfig(**{**cfg.__dict__, "dec_layers": 256, "dec_kv_heads": 2, "dec_v_dim": 64})
    res = model._runtime_config(at_limit_cfg, archive, 32768, "fp32")
    assert res["max_sequence_length"] == 32768
    assert all(tok.unk_id not in ids for ids in res["language_prefixes"].values())
    with pytest.raises(ValueError, match="exceeds runtime limit"):
        model._runtime_config(at_limit_cfg, archive, 32769, "fp32")

    # Tokenizer missing pieces for "<think>lang: en" emits unk_id and must be rejected.
    broken_tok = cact.MirageTokenizer(
        pieces=("<pad>", "</s>", "<s>", "<unk>", "<|en|>", "<|de|>", "<|fr|>", "<|es|>", "<|it|>", "<|nl|>", "<|pl|>"),
        scores=(0.0,) * 11,
        types=(1, 1, 1, 2) + (0,) * 7,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        add_dummy_prefix=False,
        byte_fallback=False,
    )
    broken_archive = object.__new__(cact.CactArchive)
    broken_archive.tokenizer = broken_tok
    broken_archive._records = {
        ("embedding/embedding", None): (
            cact.CactRecord(
                cact._DTYPE_FP16, (broken_tok.size + cfg.max_slots, cfg.dim), 0, 0, 0, 0
            ),
            "",
        )
    }
    with pytest.raises(ValueError, match="unknown token ID"):
        model._runtime_config(cfg, broken_archive, 512, "fp32")


def test_config_rejects_duplicate_keys_and_large_rope_base_stays_finite(tmp_path: Path) -> None:
    dup_json = '{"model_type":"mirage","architecture":{"dim":512,"dim":256}}'
    (tmp_path / "config.json").write_text(dup_json, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        config.resolve(tmp_path)

    # Large finite theta such as 1e40 must resolve cleanly and stay finite in table generation.
    large_cfg = _valid_config_dict()
    large_cfg["architecture"]["rope"] = 1e40
    resolved = config.resolve(_write_config(tmp_path, large_cfg))
    cos1d, sin1d = model._rope1d_tables(16, 48, resolved.dec_rope_theta)
    assert np.all(np.isfinite(cos1d)) and np.all(np.isfinite(sin1d))
    assert not np.all(sin1d[:, 1:] == 0.0)


def test_stable_sigmoid_handles_extreme_negative_and_positive_gates() -> None:
    assert model._stable_sigmoid(0.0) == 0.5
    assert model._stable_sigmoid(-1000.0) == 0.0
    assert model._stable_sigmoid(1000.0) == 1.0
    assert math.isclose(model._stable_sigmoid(-2.0), 1.0 / (1.0 + math.exp(2.0)), rel_tol=1e-12)


def test_config_rejects_head_register_engram_and_rope_constraints(tmp_path: Path) -> None:
    for key, val, pattern in (
        ("attn_kv_heads", 2, "encoder attention"),
        ("registers", 2, "registers"),
        ("qk_dim", 47, "even decoder qk_dim"),
        ("sites", [7, 3], "strictly increasing"),
        ("sites", [3, 3], "strictly increasing"),
        ("slots", 1024, "slots=18432"),
        ("max_tokens", 100000, "65536"),
        ("dec_layers", 300, "256"),
        ("rope", 1e-40, "overflows FP32"),
        ("enc_rope", 1e-45, "overflows FP32"),
    ):
        bad = _valid_config_dict()
        bad["architecture"][key] = val
        with pytest.raises(ValueError, match=pattern):
            config.resolve(_write_config(tmp_path, bad))

    for bad_theta in (float("nan"), float("inf")):
        bad = _valid_config_dict()
        bad["architecture"]["rope"] = bad_theta
        with pytest.raises(ValueError, match="finite positive"):
            config.resolve(_write_config(tmp_path, bad))


def test_cact_count_and_permutation_and_rounding_contracts() -> None:
    # Half-tie rounding: 62.5 must round away from zero to 63 (matching C std::llround).
    ref = object.__new__(reference.MirageReference)
    det = np.full((64, 64, 10), -10.0, dtype=np.float32)
    det[4, 4, 0] = 2.0
    det[4, 4, 2] = 2.0
    det[4, 4, 3] = 2.0
    det[4, 4, 6] = 1.0  # xc = 4 + 1 = 5 -> bx0 = 4/64 = 0.0625 -> 62.5 -> 63
    det[4, 4, 7] = 1.0  # yc = 4 + 1 = 5 -> by0 = 4/64 = 0.0625 -> 62.5 -> 63
    lb = {"lb_h": 512, "lb_w": 512, "orig_w": 512, "orig_h": 512, "sx": 1.0, "sy": 1.0}
    props = ref._proposals(det, lb, 0, 0.3, 64)
    assert len(props) == 1 and props[0]["bbox"][:2] == [63, 63]

    # Hadamard permutation validator rejects fractional, duplicate, and out-of-range indices.
    good_perm = np.arange(512, dtype=np.float32)[::-1]
    assert np.array_equal(model._validate_permutation(good_perm, 512, "p"), np.arange(511, -1, -1, dtype=np.int32))
    frac = good_perm.copy()
    frac[0] = 0.5
    with pytest.raises(ValueError, match="finite integer"):
        model._validate_permutation(frac, 512, "p")
    dup = good_perm.copy()
    dup[0] = dup[1]
    with pytest.raises(ValueError, match="permutation"):
        model._validate_permutation(dup, 512, "p")
    oob = good_perm.copy()
    oob[0] = 512.0
    with pytest.raises(ValueError, match="permutation"):
        model._validate_permutation(oob, 512, "p")


def test_cact_record_count_matches_schema(tmp_path: Path) -> None:
    cfg = config.resolve(_write_config(tmp_path, _valid_config_dict()))
    assert cact.expected_record_count(cfg) == len(cact.expected_record_schema(cfg)) == 806


def test_runtime_config_checks_special_token_agreement(tmp_path: Path) -> None:
    cfg = config.resolve(_write_config(tmp_path, _valid_config_dict()))
    fake_arc = object.__new__(cact.CactArchive)
    fake_arc.tokenizer = cact.MirageTokenizer(
        pieces=("<pad>", "</s>", "<s>", "<unk>"),
        scores=(0.0, 0.0, 0.0, 0.0),
        types=(1, 1, 1, 2),
        pad_id=0,
        eos_id=2,  # disagrees with cfg.eos_id == 1
        bos_id=1,
        unk_id=3,
        add_dummy_prefix=False,
        byte_fallback=False,
    )
    with pytest.raises(ValueError, match="special token IDs"):
        model._runtime_config(cfg, fake_arc, 1024, "fp32")


def test_cact_rejects_truncated_record_before_reading_next_payload() -> None:
    archive = object.__new__(cact.CactArchive)
    archive._codebooks = {
        2: np.zeros(4, dtype=np.float32),
        3: np.zeros(8, dtype=np.float32),
        4: np.zeros(16, dtype=np.float32),
    }
    # Next tensor's bytes immediately follow a truncated codebook record (expected 4+4=8 bytes, given 4).
    archive._raw = b"\x00" * 64
    truncated_cb = cact.CactRecord(dtype=cact._DTYPE_CODEBOOK, shape=(2, 8), offset=0, nbytes=4, group=8, bits=2)
    with pytest.raises(ValueError, match="expected 8"):
        archive._dequantize(truncated_cb, label="truncated_cb")

    truncated_fp16 = cact.CactRecord(dtype=cact._DTYPE_FP16, shape=(4, 4), offset=0, nbytes=8, group=0, bits=0)
    with pytest.raises(ValueError, match="expected 32"):
        archive._dequantize(truncated_fp16, label="truncated_fp16")

    # Oversized codebook group must be rejected before allocation or decode.
    big_group = cact.CactRecord(dtype=cact._DTYPE_CODEBOOK, shape=(512, 512), offset=0, nbytes=0, group=8192, bits=2)
    with pytest.raises(ValueError, match="unsupported codebook spec"):
        archive._dequantize(big_group, label="big_group")

    # Non-finite FP32 weights must be rejected before graph construction.
    archive._raw = np.array([1.0, np.nan, 2.0, 3.0], dtype="<f4").tobytes()
    nan_fp32 = cact.CactRecord(dtype=cact._DTYPE_FP32, shape=(4,), offset=0, nbytes=16, group=0, bits=0)
    with pytest.raises(ValueError, match="non-finite"):
        archive._dequantize(nan_fp32, label="nan_fp32")


def test_tokenizer_rejects_empty_duplicate_and_invalid_byte_pieces() -> None:
    def make_blob(pieces: list[tuple[str, float, int]], *, byte_fallback: int = 1) -> bytes:
        blob = bytearray(struct.pack("<5IBBH", len(pieces), 0, 1, 2, 3, 0, byte_fallback, 0))
        for text, score, kind in pieces:
            raw = text.encode("utf-8")
            blob += struct.pack("<fBH", score, kind, len(raw)) + raw
        return bytes(blob)

    base = [("<pad>", 0.0, 1), ("</s>", 0.0, 1), ("<s>", 0.0, 1), ("<unk>", 0.0, 2)]
    all_bytes = [(f"<0x{b:02X}>", 0.0, 4) for b in range(256)]
    with pytest.raises(ValueError, match="must not be empty"):
        cact.parse_tokenizer_blob(make_blob(base + [("", 0.0, 3)] + all_bytes))
    with pytest.raises(ValueError, match="duplicate piece"):
        cact.parse_tokenizer_blob(make_blob(base + [("a", -1.0, 0), ("a", -2.0, 0)] + all_bytes))
    with pytest.raises(ValueError, match="invalid or duplicate byte piece"):
        cact.parse_tokenizer_blob(make_blob(base + [("<0xZZ>", 0.0, 4)]))
    with pytest.raises(ValueError, match="invalid or duplicate byte piece"):
        cact.parse_tokenizer_blob(make_blob(base + [("<0x+1>", 0.0, 4)]))
    with pytest.raises(ValueError, match="invalid or duplicate byte piece"):
        cact.parse_tokenizer_blob(make_blob(base + [("<0x4a>", 0.0, 4), ("<0x4A>", -1.0, 4)]))
    with pytest.raises(ValueError, match="expected 256"):
        cact.parse_tokenizer_blob(make_blob(base + [("<0x41>", 0.0, 4)], byte_fallback=1))
    with pytest.raises(ValueError, match="unsupported type=17"):
        cact.parse_tokenizer_blob(make_blob(base + [("x", 0.0, 17)], byte_fallback=0))
    with pytest.raises(ValueError, match="non-finite score"):
        cact.parse_tokenizer_blob(make_blob(base + [("x", float("nan"), 0)], byte_fallback=0))
    with pytest.raises(ValueError, match="non-finite score"):
        cact.parse_tokenizer_blob(make_blob(base + [("x", float("inf"), 0)], byte_fallback=0))


def test_reference_rope_large_theta_and_fp32_norm_box() -> None:
    x2 = np.ones((256, 4, 32), dtype=np.float32)
    r2 = reference._rope2d(x2, 16, 1e40)
    assert np.all(np.isfinite(r2)) and not np.allclose(r2[17], x2[17])

    x1 = np.ones((2, 48), dtype=np.float32)
    r1 = reference._rope1d(x1, 3, 1e40)
    assert np.all(np.isfinite(r1)) and not np.allclose(r1, x1)

    ref = object.__new__(reference.MirageReference)
    det = np.full((64, 64, 10), -10.0, dtype=np.float32)
    det[10, 10, 0] = 5.0
    det[10, 10, 2] = 4.3
    det[10, 10, 3] = 4.3
    det[10, 10, 6] = 0.1
    det[10, 10, 7] = 0.1
    lb = {"lb_h": 512, "lb_w": 512, "orig_w": 512, "orig_h": 512, "sx": 1.0, "sy": 1.0}
    props = ref._proposals(det, lb, 0, 0.3, 64)
    assert len(props) == 1
    assert all(edge == float(np.float32(edge)) for edge in props[0]["norm_box"])

    # Double-precision edge rounding must match C++ proposals.cpp: one ULP below 1.0
    # rounds to 0.0625 in FP32 norm_box, while double precision keeps bbox[0] at 62.
    tie_det = np.full((64, 64, 10), -10.0, dtype=np.float32)
    tie_det[4, 4, 0] = 5.0
    tie_det[4, 4, 2] = 2.0
    tie_det[4, 4, 3] = 2.0
    tie_det[4, 4, 6] = np.nextafter(np.float32(1.0), np.float32(0.0))
    tie_det[4, 4, 7] = 1.0
    tie_props = ref._proposals(tie_det, lb, 0, 0.3, 64)
    assert len(tie_props) == 1
    assert tie_props[0]["norm_box"][0] == float(np.float32(0.0625))
    assert tie_props[0]["bbox"][0] == 62 and tie_props[0]["bbox"][1] == 63


def test_reference_proposals_reject_non_finite_and_skip_extreme_negative() -> None:
    ref = object.__new__(reference.MirageReference)
    lb = {"lb_h": 512, "lb_w": 512, "orig_w": 512, "orig_h": 512, "sx": 1.0, "sy": 1.0}
    det_low = np.full((64, 64, 10), -1000.0, dtype=np.float32)
    assert ref._proposals(det_low, lb, 0, 0.3, 64) == []

    det = np.zeros((64, 64, 10), dtype=np.float32)
    det[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ref._proposals(det, lb, 0, 0.3, 64)
    with pytest.raises(KeyError, match="missing pinned upstream golden"):
        reference.verify_upstream_golden("data/unknown.png", "en", "anything")

    # Swapping two grounded entity boxes must fail the upstream golden check.
    swapped = (
        "white sedan mountain type=sedan\n"
        "E1 cloud @sky *[8,29,994,392]\n"
        "E2 mountain @background *[14,27,909,350]\n"
        "E4 shrub @roadside *[0,419,43,503]\n"
        "E5 car @center *[427,277,930,906]\n"
    )
    with pytest.raises(AssertionError, match="E1 cloud @sky"):
        reference.verify_upstream_golden("data/test_img.jpeg", "en", swapped)

    # Embedded anchor inside a different entity label must be rejected, while
    # a valid entity boundary (start of text or newline) must be accepted.
    embedded = (
        "white sedan mountain type=sedan\n"
        "XE1 cloud @sky *[14,27,909,350]\n"
        "E2 mountain @background *[8,29,994,392]\n"
        "E4 shrub @roadside *[0,419,43,503]\n"
        "E5 car @center *[427,277,930,906]\n"
    )
    with pytest.raises(AssertionError, match="E1 cloud @sky"):
        reference.verify_upstream_golden("data/test_img.jpeg", "en", embedded)

    valid_boundary = (
        "E1 text logo @center *[273,345,745,627]\n"
        "black bold text logo centered on white, bold sans-serif\n"
    )
    reference.verify_upstream_golden("data/park-sign.png", "en", valid_boundary)


def test_e2e_measure_cli_boxes_preserves_metrics_on_threshold_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from families.mirage.tests import test_e2e

    ref_text = "E5 car @center *[427,277,930,906]"
    shifted_text = "E5 car @center *[430,277,930,906]"
    max_diff, min_iou = test_e2e._measure_cli_boxes(shifted_text, ref_text)
    assert max_diff == 3
    assert min_iou is not None and min_iou > 0.99
    with pytest.raises(AssertionError, match="max bbox diff 3 > 2"):
        test_e2e._compare_cli_text(shifted_text, ref_text, Path("test_img.jpeg"))

    recorded: list[tuple[str, dict]] = []
    monkeypatch.setattr(test_e2e, "record_evidence", lambda name, val: recorded.append((name, val)))
    test_e2e._record_comparison(
        tmp_path,
        tag="shifted",
        label="cli:shifted",
        native_ids=[1],
        native_text=shifted_text,
        ref_ids=[1],
        ref_text=ref_text,
        max_diff=max_diff,
        min_iou=min_iou,
        max_allowed=2,
    )
    checks = {c["name"]: c for c in recorded[-1][1]["checks"]}
    assert checks["bbox_max_coord_diff"]["actual"] == 3.0
    assert checks["bbox_max_coord_diff"]["passed"] is False
    assert checks["bbox_min_iou"]["actual"] > 0.99
    assert checks["bbox_min_iou"]["passed"] is True

    # Unpairable text/box counts report unavailable (None) rather than fake metrics.
    unpair_diff, unpair_iou = test_e2e._measure_cli_boxes(
        "E5 car @center *[427,277,930,906] extra", ref_text
    )
    assert (unpair_diff, unpair_iou) == (None, None)
    assert test_e2e._measure_cli_boxes("E5 car @center *", ref_text) == (None, None)
    test_e2e._record_comparison(
        tmp_path,
        tag="unpairable",
        label="cli:unpairable",
        native_ids=[1],
        native_text="E5 car @center *",
        ref_ids=[1],
        ref_text=ref_text,
        max_diff=unpair_diff,
        min_iou=unpair_iou,
        max_allowed=2,
    )
    unpair_checks = {c["name"]: c for c in recorded[-1][1]["checks"]}
    assert unpair_checks["bbox_max_coord_diff"]["actual"] is None
    assert unpair_checks["bbox_max_coord_diff"]["available"] is False
    assert unpair_checks["bbox_max_coord_diff"]["passed"] is False
    assert unpair_checks["bbox_min_iou"]["actual"] is None
    assert unpair_checks["bbox_min_iou"]["available"] is False
    assert unpair_checks["bbox_min_iou"]["passed"] is False


def test_reference_generate_validates_explicit_max_new_tokens(tmp_path: Path) -> None:
    _write_config(tmp_path, _valid_config_dict())
    cfg = config.resolve(tmp_path)
    tok = cact.MirageTokenizer(
        pieces=("<pad>", "</s>", "<s>", "<unk>", "<|en|>", "<think>", "lang", ":", "\u2581", "en", "\u2581en"),
        scores=(0.0,) * 11,
        types=(1, 1, 1, 2, 0, 3, 0, 0, 0, 0, 0),
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        add_dummy_prefix=False,
        byte_fallback=False,
    )
    ref = object.__new__(reference.MirageReference)
    ref.cfg = config.MirageConfig(**{**cfg.__dict__, "max_seq_len": 16})
    ref.tokenizer = tok
    with pytest.raises(ValueError, match="max_new_tokens must be in"):
        ref.generate(tmp_path / "unused.png", language="en", max_new_tokens=16)
    with pytest.raises(ValueError, match="max_new_tokens must be in"):
        ref.generate(tmp_path / "unused.png", language="en", max_new_tokens=0)
    with pytest.raises(ValueError, match="max_new_tokens must be in"):
        ref.generate(tmp_path / "unused.png", language="en", max_new_tokens=True)


def test_e2e_selector_rejects_empty_intersection_and_marks_other_family() -> None:
    class FakeConfig:
        def __init__(self, models=None, testcases=None):
            self._opts = {
                "--e2e-model": models or [],
                "--e2e-models-file": None,
                "--e2e-testcase": testcases or [],
            }

        def getoption(self, key: str):
            return self._opts[key]

    with pytest.raises(pytest.UsageError, match="matched no case"):
        common.selected_cases(FakeConfig(models=["mirage"], testcases=["other-case"]))

    names, enabled = common.selected_cases(FakeConfig(testcases=["unknown-case"]))
    assert enabled is True and names == [common.ELSEWHERE]

    names_mixed, enabled_mixed = common.selected_cases(
        FakeConfig(models=["other-family"], testcases=["mirage-fp23"])
    )
    assert enabled_mixed is True and names_mixed == [common.ELSEWHERE]

    names_other, enabled_other = common.selected_cases(FakeConfig(models=["other-family"]))
    assert enabled_other is True and names_other == []
