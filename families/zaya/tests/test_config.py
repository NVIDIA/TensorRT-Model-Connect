# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Zaya configuration parsing, defaults, and rejection paths."""

import pytest

from ..config import HYBRID, HYBRID_SLIDING, parse_config, read_object


def _base_config():
    return {
        "architectures": ["ZayaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "cca_time0": 2,
        "cca_time1": 2,
        "dtype": "bfloat16",
        "eos_token_id": 106,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "lm_head_bias": False,
        "max_position_embeddings": 131072,
        "model_type": "zaya",
        "moe_intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_experts": 16,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "pad_token_id": 0,
        "partial_rotary_factor": 0.5,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "hybrid": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 5000000,
                "rope_type": "default",
            },
            "hybrid_sliding": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "rope_type": "default",
        },
        "router_hidden_size": 256,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "use_cache": True,
        "vocab_size": 262272,
        "layer_types": ["hybrid"] * 40,
    }


def test_parse_published_zaya1_8b_config():
    cfg = parse_config(_base_config())
    assert cfg.num_hidden_layers == 40
    assert cfg.attention_width == 1024
    assert cfg.kv_width == 256
    assert cfg.conv_channels == 1280
    assert cfg.conv_kernel_size == 2
    assert cfg.num_key_value_groups == 4
    assert cfg.rope_by_layer_type[HYBRID].rope_theta == 5_000_000.0
    assert cfg.rope_by_layer_type[HYBRID].rotary_dim == 64


def test_omitted_optional_fields_match_zaya_reference_defaults():
    minimal = {"model_type": "zaya", "architectures": ["ZayaForCausalLM"]}
    cfg = parse_config(minimal)
    assert cfg.vocab_size == 262272
    assert cfg.hidden_size == 2048
    assert cfg.num_hidden_layers == 40
    assert cfg.num_attention_heads == 8
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.num_experts == 16
    assert cfg.num_experts_per_tok == 1
    assert cfg.router_hidden_size == 256
    assert cfg.cca_time0 == 2
    assert cfg.cca_time1 == 2
    assert cfg.layer_types == (HYBRID,) * 40
    assert cfg.rope_by_layer_type[HYBRID].rotary_dim == 64


def test_hybrid_sliding_requires_valid_sliding_window():
    raw = _base_config()
    raw["num_hidden_layers"] = 2
    raw["layer_types"] = [HYBRID, HYBRID_SLIDING]
    raw["sliding_window"] = None
    with pytest.raises(ValueError, match="sliding_window"):
        parse_config(raw)

    raw["sliding_window"] = 64
    cfg = parse_config(raw)
    assert cfg.sliding_window == 64
    assert cfg.rope_by_layer_type[HYBRID_SLIDING].rope_theta == 10_000.0


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda c: c.update(dtype="float16"), "dtype"),
        (lambda c: c.update(hidden_act="gelu"), "hidden_act"),
        (lambda c: c.update(attention_bias=True), "attention_bias"),
        (lambda c: c.update(lm_head_bias=True), "lm_head_bias"),
        (lambda c: c.update(tie_word_embeddings=False), "tie_word_embeddings"),
        (lambda c: c.update(num_experts_per_tok=2), "num_experts_per_tok"),
        (lambda c: c.update(num_hidden_layers=True), "num_hidden_layers"),
        (lambda c: c.update(rms_norm_eps=float("nan")), "rms_norm_eps"),
        (lambda c: c.update(rms_norm_eps=0.0), "rms_norm_eps"),
        (lambda c: c.update(num_attention_heads=7, num_key_value_heads=2), "divisible"),
        (lambda c: c.update(head_dim=63), "even"),
        (lambda c: c.update(quantization_config={"quant_method": "fp8"}), "quantization_config"),
        (lambda c: c.update(eos_token_id=262272), "eos_token_id"),
        (lambda c: c.update(bos_token_id=-1), "bos_token_id"),
        (
            lambda c: c["rope_parameters"]["hybrid"].update(rope_type="yarn"),
            "rope_type",
        ),
        (
            lambda c: c["rope_parameters"].update(unknown_key=1),
            "unsupported rope_parameters",
        ),
        (
            lambda c: c["rope_parameters"]["hybrid"].update(partial_rotary_factor=0.0),
            "partial_rotary_factor",
        ),
        (lambda c: c.update(layer_types=None), "layer_types"),
        (lambda c: c.update(rope_parameters=None), "rope_parameters"),
        (lambda c: c.update(dtype=None), "dtype"),
        (lambda c: c.update(partial_rotary_factor=None), "partial_rotary_factor"),
        (lambda c: c.update(partial_rotary_factor=1.0), "conflicts"),
        (
            lambda c: c.update(hidden_size=65536, router_hidden_size=65536),
            "tensor volume limit",
        ),
    ],
)
def test_invalid_configs_are_rejected(mutator, pattern):
    raw = _base_config()
    mutator(raw)
    with pytest.raises(ValueError, match=pattern):
        parse_config(raw)


def test_read_object_rejects_duplicate_keys(tmp_path):
    bad = tmp_path / "dup.json"
    bad.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_object(bad)


def test_build_rejects_non_boolean_tokenizer_config_flags(tmp_path):
    import json
    from types import SimpleNamespace

    from ..model import build

    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 2, "eos_token_id": 106}), encoding="utf-8"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": "true", "add_eos_token": False}), encoding="utf-8"
    )
    req = SimpleNamespace(
        family="zaya",
        task="text_continuation",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        quantization=None,
        fp32_layers=(),
        graph_transform=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir=tmp_path,
        max_sequence_length=128,
        verbose=False,
    )
    with pytest.raises(ValueError, match="boolean add_bos_token=True"):
        build(req, None)

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": True, "add_eos_token": False}), encoding="utf-8"
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 2.0, "eos_token_id": 106}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="model BOS token"):
        build(req, None)


def test_e2e_selection_skips_when_sibling_family_is_collected():
    from types import SimpleNamespace

    from .test_e2e import _require_selected

    def _make_request(items, *, models=None, testcases=None):
        opts = {
            "--e2e-model": models or [],
            "--e2e-models-file": None,
            "--e2e-testcase": testcases or [],
        }
        return SimpleNamespace(
            config=SimpleNamespace(getoption=lambda key, default=None: opts.get(key, default)),
            session=SimpleNamespace(items=items),
        )

    sibling_e2e = SimpleNamespace(
        nodeid="families/hstu/tests/test_e2e.py::test_e2e[dlrmv3-bf16-default-b1]",
        originalname="test_e2e",
        callspec=SimpleNamespace(
            id="dlrmv3-bf16-default-b1",
            params={"dlrm_case": "dlrmv3-bf16-default-b1"},
        ),
    )
    sibling_custom_display = SimpleNamespace(
        nodeid="families/other/tests/test_e2e.py::test_e2e[display-only-id]",
        originalname="test_e2e",
        callspec=SimpleNamespace(id="display-only-id", params={"case_name": "real-sibling-case"}),
    )
    unrelated_unit = SimpleNamespace(
        nodeid="families/other/tests/test_support.py::test_other_support",
        originalname="test_other_support",
    )
    zaya_item = SimpleNamespace(
        nodeid="families/zaya/tests/test_e2e.py::test_e2e[zaya1-8b-bf16-capital]",
        originalname="test_e2e",
        callspec=SimpleNamespace(
            id="zaya1-8b-bf16-capital", params={"case_name": "zaya1-8b-bf16-capital"}
        ),
    )
    other_zaya_item = SimpleNamespace(
        nodeid="families/zaya/tests/test_e2e.py::test_e2e[other-zaya-case]",
        originalname="test_e2e",
        callspec=SimpleNamespace(id="other-zaya-case", params={"case_name": "other-zaya-case"}),
    )

    # Sibling E2E owns the requested testcase (even with a different param name) -> skip.
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            _make_request([zaya_item, sibling_e2e], testcases=["dlrmv3-bf16-default-b1"]),
            "zaya1-8b-bf16-capital",
        )

    # Custom pytest display ID alone (not a declared case name) must FAIL instead of skipping.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request([zaya_item, sibling_custom_display], testcases=["display-only-id"]),
            "zaya1-8b-bf16-capital",
        )

    # Unrelated unit test collected alongside Zaya must NOT suppress failure on unknown testcase.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request([zaya_item, unrelated_unit], testcases=["nonexistent-zaya-case"]),
            "zaya1-8b-bf16-capital",
        )

    # Deselected Zaya case (absent from session.items) must fail instead of skipping all items.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request([other_zaya_item], models=["zaya"], testcases=["zaya1-8b-bf16-capital"]),
            "other-zaya-case",
        )

    # Deselected Zaya case named by --e2e-model alone must also fail instead of skipping.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request([other_zaya_item], models=["zaya1-8b-bf16-capital"]),
            "other-zaya-case",
        )

    # Sibling E2E whose case_name differs from custom pytest callspec.id -> skip.
    sibling_custom_id = SimpleNamespace(
        nodeid="families/other/tests/test_e2e.py::test_e2e[custom-id]",
        originalname="test_e2e",
        callspec=SimpleNamespace(id="custom-id", params={"case_name": "sibling-real-case"}),
    )
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            _make_request([zaya_item, sibling_custom_id], testcases=["sibling-real-case"]),
            "zaya1-8b-bf16-capital",
        )

    # Sibling E2E parametrized only by backend must NOT turn unknown testcase into a skip.
    sibling_backend_only = SimpleNamespace(
        nodeid="families/other/tests/test_e2e.py::test_e2e[trt]",
        originalname="test_e2e",
        callspec=SimpleNamespace(id="trt", params={"backend": "trt"}),
    )
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request([zaya_item, sibling_backend_only], testcases=["trt"]),
            "zaya1-8b-bf16-capital",
        )

    # Disjoint --e2e-model zaya --e2e-testcase bogus -> fail.
    with pytest.raises(pytest.fail.Exception):
        _require_selected(
            _make_request(
                [zaya_item, sibling_e2e], models=["zaya"], testcases=["dlrmv3-bf16-default-b1"]
            ),
            "zaya1-8b-bf16-capital",
        )

    # Matching --e2e-model zaya --e2e-testcase zaya1-8b-bf16-capital -> passes for matching case,
    # skips for another collected Zaya case.
    _require_selected(
        _make_request(
            [zaya_item, other_zaya_item], models=["zaya"], testcases=["zaya1-8b-bf16-capital"]
        ),
        "zaya1-8b-bf16-capital",
    )
    with pytest.raises(pytest.skip.Exception):
        _require_selected(
            _make_request(
                [zaya_item, other_zaya_item], models=["zaya"], testcases=["zaya1-8b-bf16-capital"]
            ),
            "other-zaya-case",
        )
