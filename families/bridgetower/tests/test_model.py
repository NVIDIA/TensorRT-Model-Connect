# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and precision-contract tests for BridgeTower."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from families.bridgetower.config import resolve_config
from families.bridgetower.model import _require_task_heads, _validate_request
from families.bridgetower.tokenizer_contract import validate_tokenizer_json
from families.bridgetower.weights import (
    expected_backbone_shapes,
    expected_itc_head_shapes,
    expected_itm_head_shapes,
    load_weights,
)
from tensorrt_model_connect.build import BuildRequest


def _tiny_config_dict() -> dict:
    return {
        "contrastive_hidden_size": 16,
        "share_cross_modal_transformer_layers": True,
        "hidden_act": "gelu",
        "hidden_size": 64,
        "layer_norm_eps": 1e-5,
        "share_link_tower_layers": False,
        "link_tower_type": "add",
        "logit_scale_init_value": 2.6592,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "text_config": {
            "architectures": ["BridgeTowerTextModel"],
            "vocab_size": 300,
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "intermediate_size": 128,
            "hidden_act": "gelu",
            "max_position_embeddings": 32,
            "type_vocab_size": 1,
            "layer_norm_eps": 1e-5,
            "pad_token_id": 1,
            "bos_token_id": 0,
            "eos_token_id": 2,
            "position_embedding_type": "absolute",
        },
        "vision_config": {
            "architectures": ["BridgeTowerVisionModel"],
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "patch_size": 14,
            "image_size": 28,
            "layer_norm_eps": 1e-5,
            "share_layernorm": True,
            "remove_last_layer": False,
        },
    }


def _tiny_preprocessor_dict() -> dict:
    return {
        "size": 28,
        "size_divisor": 14,
        "resample": 3,
    }


def _minimal_tokenizer_dict() -> dict:
    vocab: dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    next_id = 4
    extra = 256
    for byte in range(256):
        literal = (33 <= byte <= 126) or (161 <= byte <= 172) or byte >= 174
        sym = chr(byte if literal else extra)
        if not literal:
            extra += 1
        vocab[sym] = next_id
        next_id += 1
    vocab["ab"] = next_id
    next_id += 1
    mask_id = next_id
    vocab["<mask>"] = mask_id
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        "post_processor": {
            "type": "RobertaProcessing",
            "cls": ["<s>", 0],
            "sep": ["</s>", 2],
            "trim_offsets": True,
            "add_prefix_space": False,
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
        "added_tokens": [
            {"id": 0, "special": True, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 1, "special": True, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 2, "special": True, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": 3, "special": True, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True},
            {"id": mask_id, "special": True, "content": "<mask>", "single_word": False, "lstrip": True, "rstrip": False, "normalized": True},
        ],
        "model": {
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "vocab": vocab,
            "merges": ["a b"],
        },
    }


def _write_tiny_dir(tmp_path: Path, config_override=None, pre_override=None, tok_override=None) -> Path:
    cfg = _tiny_config_dict()
    if config_override:
        config_override(cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    pre = _tiny_preprocessor_dict()
    if pre_override:
        pre_override(pre)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    tok = _minimal_tokenizer_dict()
    if tok_override:
        tok_override(tok)
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    return tmp_path


def test_config_strict_validation_and_duplicate_keys(tmp_path: Path) -> None:
    model_dir = _write_tiny_dir(tmp_path)
    cfg = resolve_config(model_dir)
    assert cfg.split_index == 2
    assert cfg.vision.num_positions == 5
    assert cfg.text.max_model_sequence_length == 30

    # Duplicate key rejected.
    (model_dir / "config.json").write_text('{"hidden_size": 64, "hidden_size": 64}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        resolve_config(model_dir)

    # Float masquerading as integer rejected (no int() coercion).
    _write_tiny_dir(tmp_path, config_override=lambda c: c.__setitem__("hidden_size", 64.0))
    with pytest.raises(ValueError, match="integer"):
        resolve_config(tmp_path)

    # Boolean masquerading as integer rejected.
    _write_tiny_dir(tmp_path, config_override=lambda c: c.__setitem__("num_hidden_layers", True))
    with pytest.raises(ValueError, match="integer"):
        resolve_config(tmp_path)

    # Infinite / zero image_std rejected.
    _write_tiny_dir(tmp_path, pre_override=lambda p: p.__setitem__("image_std", [0.2, 0.0, 0.2]))
    with pytest.raises(ValueError, match="positive"):
        resolve_config(tmp_path)

    # Non-bicubic resample rejected.
    _write_tiny_dir(tmp_path, pre_override=lambda p: p.__setitem__("resample", 2))
    with pytest.raises(NotImplementedError, match="bicubic"):
        resolve_config(tmp_path)

    # Positive epsilon that underflows to 0.0 in float32 rejected.
    _write_tiny_dir(tmp_path, config_override=lambda c: c.__setitem__("layer_norm_eps", 1e-50))
    with pytest.raises(ValueError, match="positive in float32"):
        resolve_config(tmp_path)

    # Missing preprocessor_config.json rejected (must not silently fall back to defaults).
    _write_tiny_dir(tmp_path)
    (tmp_path / "preprocessor_config.json").unlink()
    with pytest.raises(FileNotFoundError):
        resolve_config(tmp_path)


def test_request_and_head_validation(tmp_path: Path) -> None:
    model_dir = _write_tiny_dir(tmp_path)
    cfg = resolve_config(model_dir)

    req = BuildRequest(
        model_dir=model_dir,
        output_path=tmp_path / "out.bundle",
        family="bridgetower",
        task="text_image_to_relevance",
        precision="fp32",
    )
    assert _validate_request(req, cfg) == 30

    bad_backend = BuildRequest(
        model_dir=model_dir,
        output_path=tmp_path / "out.bundle",
        family="bridgetower",
        task="text_image_to_relevance",
        precision="fp32",
        backend="trt_rtx",
    )
    with pytest.raises(NotImplementedError):
        _validate_request(bad_backend, cfg)

    bad_img = BuildRequest(
        model_dir=model_dir,
        output_path=tmp_path / "out.bundle",
        family="bridgetower",
        task="image_text_to_embedding",
        precision="fp32",
        image_height=294,
    )
    with pytest.raises(NotImplementedError, match="image_height"):
        _validate_request(bad_img, cfg)

    bad_prec = BuildRequest(
        model_dir=model_dir,
        output_path=tmp_path / "out.bundle",
        family="bridgetower",
        task="text_image_to_relevance",
        precision="fp16",
    )
    with pytest.raises(NotImplementedError, match="fp32"):
        _validate_request(bad_prec, cfg)

    with pytest.raises(ValueError, match="itm_score"):
        _require_task_heads("text_image_to_relevance", has_itc_heads=True, has_itm_head=False)
    with pytest.raises(ValueError, match="itc_"):
        _require_task_heads("image_text_to_embedding", has_itc_heads=False, has_itm_head=True)


def test_tokenizer_contract_validation(tmp_path: Path) -> None:
    model_dir = _write_tiny_dir(tmp_path)
    cfg = resolve_config(model_dir)
    raw = validate_tokenizer_json(model_dir / "tokenizer.json", cfg)
    assert raw.startswith(b"{")

    # Reject mixed string and pair merges.
    _write_tiny_dir(
        tmp_path, tok_override=lambda t: t["model"]["merges"].append(["a", "b"])
    )
    with pytest.raises(ValueError, match="mixes"):
        validate_tokenizer_json(tmp_path / "tokenizer.json", cfg)

    # Reject explicit null model.type (mirrors C++ runtime refusal).
    _write_tiny_dir(
        tmp_path, tok_override=lambda t: t["model"].__setitem__("type", None)
    )
    with pytest.raises(ValueError, match="BPE model"):
        validate_tokenizer_json(tmp_path / "tokenizer.json", cfg)

    # Reject non-ByteLevel pre_tokenizer.
    _write_tiny_dir(
        tmp_path, tok_override=lambda t: t["pre_tokenizer"].__setitem__("type", "Whitespace")
    )
    with pytest.raises(ValueError, match="ByteLevel"):
        validate_tokenizer_json(tmp_path / "tokenizer.json", cfg)


def test_weights_header_shape_and_finiteness_validation(tmp_path: Path) -> None:
    safetensors_numpy = pytest.importorskip("safetensors.numpy")
    model_dir = _write_tiny_dir(tmp_path)
    cfg = resolve_config(model_dir)

    all_shapes = {
        **{f"bridgetower.{k}": v for k, v in expected_backbone_shapes(cfg).items()},
        **expected_itc_head_shapes(cfg),
        **expected_itm_head_shapes(cfg),
    }
    tensors = {k: np.zeros(shape, dtype=np.float32) for k, shape in all_shapes.items()}
    safetensors_numpy.save_file(tensors, str(model_dir / "model.safetensors"))

    loaded = load_weights(model_dir, cfg)
    assert loaded.has_itc_heads and loaded.has_itm_head

    # Wrong shape refused from safetensors header.
    bad_tensors = dict(tensors)
    bad_tensors["itm_score.fc.bias"] = np.zeros((3,), dtype=np.float32)
    safetensors_numpy.save_file(bad_tensors, str(model_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="expected"):
        load_weights(model_dir, cfg)

    # Non-finite weight refused.
    nan_tensors = dict(tensors)
    nan_tensors["itm_score.fc.bias"] = np.array([0.0, np.nan], dtype=np.float32)
    safetensors_numpy.save_file(nan_tensors, str(model_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_weights(model_dir, cfg)


def test_fp32_graph_preserves_precision_invariants(tmp_path: Path, monkeypatch) -> None:
    """Directly builds all three FP32 graphs through graph.py and verifies precision invariants."""
    import sys
    import types

    from families.bridgetower.weights import LoadedWeights

    class _FakeDataType:
        FLOAT = "FLOAT"
        HALF = "HALF"
        INT32 = "INT32"
        INT64 = "INT64"
        BOOL = "BOOL"

    class _FakeEnum:
        SUM = "SUM"
        SUB = "SUB"
        PROD = "PROD"
        DIV = "DIV"
        GREATER = "GREATER"
        AVG = "AVG"
        SQRT = "SQRT"
        ERF = "ERF"
        SIGMOID = "SIGMOID"
        TANH = "TANH"
        NONE = "NONE"
        TRANSPOSE = "TRANSPOSE"

    class _FakeTensor:
        def __init__(self, shape, dtype, name=""):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.name = name

    class _FakeLayer:
        def __init__(self, kind, inputs, output_shape, output_dtype):
            self.kind = kind
            self.inputs = list(inputs)
            self.name = ""
            self._out = _FakeTensor(output_shape, output_dtype)

        def get_output(self, idx):
            assert idx == 0
            return self._out

        def set_input(self, idx, tensor):
            while len(self.inputs) <= idx:
                self.inputs.append(None)
            self.inputs[idx] = tensor

    class _RecordingNetwork:
        def __init__(self):
            self.layers: list[_FakeLayer] = []
            self.outputs: list[_FakeTensor] = []

        def _add(self, kind, inputs, shape, dtype):
            layer = _FakeLayer(kind, inputs, shape, dtype)
            self.layers.append(layer)
            return layer

        def add_input(self, name, dtype, shape):
            return _FakeTensor(shape, dtype, name)

        def add_constant(self, shape, weights):
            dtype = {
                np.dtype(np.float32): _FakeDataType.FLOAT,
                np.dtype(np.float16): _FakeDataType.HALF,
                np.dtype(np.int32): _FakeDataType.INT32,
                np.dtype(np.int64): _FakeDataType.INT64,
            }[weights.dtype]
            return self._add("const", [], shape, dtype)

        def add_cast(self, tensor, dtype):
            return self._add("cast", [tensor], tensor.shape, dtype)

        def add_convolution_nd(self, x, out_c, kernel, weights):
            h = x.shape[2] // kernel[0]
            w = x.shape[3] // kernel[1]
            assert weights.dtype == np.dtype(np.float32 if x.dtype == _FakeDataType.FLOAT else np.float16)
            return self._add("conv", [x], (x.shape[0], out_c, h, w), x.dtype)

        def add_shuffle(self, x):
            orig_setattr = _FakeLayer.__setattr__

            class _Sh(_FakeLayer):
                def __setattr__(self, k, v):
                    orig_setattr(self, k, v)
                    if k == "reshape_dims":
                        self._out.shape = tuple(v)
                    elif k == "second_transpose":
                        self._out.shape = tuple(self._out.shape[i] for i in v)
                    elif k == "first_transpose":
                        self._out.shape = tuple(x.shape[i] for i in v)

                def set_input(self, idx, tensor):
                    super().set_input(idx, tensor)
                    if idx == 1:
                        rank = tensor.shape[0]
                        self._out.shape = tuple(-1 for _ in range(rank))

            sh = _Sh("shuffle", [x], x.shape, x.dtype)
            self.layers.append(sh)
            return sh

        def add_matrix_multiply(self, a, op_a, b, op_b):
            assert a.dtype == b.dtype
            m = a.shape[-2] if op_a == _FakeEnum.NONE else a.shape[-1]
            n = b.shape[-1] if op_b == _FakeEnum.NONE else b.shape[-2]
            batch = a.shape[:-2] if len(a.shape) >= len(b.shape) else b.shape[:-2]
            return self._add("matmul", [a, b], (*batch, m, n), a.dtype)

        def add_elementwise(self, a, b, op):
            assert a.dtype == b.dtype
            out_dtype = _FakeDataType.BOOL if op == _FakeEnum.GREATER else a.dtype
            shape = a.shape if len(a.shape) >= len(b.shape) else b.shape
            return self._add(f"ew:{op}", [a, b], shape, out_dtype)

        def add_reduce(self, x, op, axes, keep_dims=True):
            return self._add(f"reduce:{op}", [x], x.shape, x.dtype)

        def add_unary(self, x, op):
            return self._add(f"unary:{op}", [x], x.shape, x.dtype)

        def add_activation(self, x, op):
            return self._add(f"act:{op}", [x], x.shape, x.dtype)

        def add_softmax(self, x):
            return self._add("softmax", [x], x.shape, x.dtype)

        def add_select(self, cond, then_t, else_t):
            assert cond.dtype == _FakeDataType.BOOL and then_t.dtype == else_t.dtype
            return self._add("select", [cond, then_t, else_t], then_t.shape, then_t.dtype)

        def add_slice(self, x, start, size, stride):
            return self._add("slice", [x], size, x.dtype)

        def add_concatenation(self, inputs):
            assert len({t.dtype for t in inputs}) == 1
            total = sum(max(1, t.shape[0]) for t in inputs)
            return self._add("concat", inputs, (total, *inputs[0].shape[1:]), inputs[0].dtype)

        def add_gather(self, table, indices, axis=0):
            return self._add("gather", [table, indices], (*indices.shape, table.shape[-1]), table.dtype)

        def add_shape(self, x):
            return self._add("shape", [x], (len(x.shape),), _FakeDataType.INT64)

        def mark_output(self, tensor):
            self.outputs.append(tensor)

    fake_trt = types.SimpleNamespace(
        DataType=_FakeDataType,
        ElementWiseOperation=_FakeEnum,
        ReduceOperation=_FakeEnum,
        UnaryOperation=_FakeEnum,
        ActivationType=_FakeEnum,
        MatrixOperation=_FakeEnum,
        Weights=lambda arr: arr,
    )
    import families.bridgetower as bt_pkg

    had_graph_mod = "families.bridgetower.graph" in sys.modules
    orig_graph_mod = sys.modules.get("families.bridgetower.graph")
    had_graph_attr = hasattr(bt_pkg, "graph")
    orig_graph_attr = getattr(bt_pkg, "graph", None)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.delitem(sys.modules, "families.bridgetower.graph", raising=False)
    try:
        import families.bridgetower.graph as bt_graph

        model_dir = _write_tiny_dir(tmp_path)
        cfg = resolve_config(model_dir)
        all_shapes = {
            **expected_backbone_shapes(cfg),
            **expected_itc_head_shapes(cfg),
            **expected_itm_head_shapes(cfg),
        }
        weights = LoadedWeights(
            tensors={k: np.zeros(shape, dtype=np.float32) for k, shape in all_shapes.items()},
            has_itc_heads=True,
            has_itm_head=True,
        )

        for build_fn in (
            bt_graph.build_vision_network,
            bt_graph.build_text_network,
            bt_graph.build_cross_modal_network,
        ):
            net = _RecordingNetwork()
            keepalive: list[np.ndarray] = []
            build_fn(net, cfg, weights, "fp32", keepalive)
            assert net.outputs and all(t.dtype == _FakeDataType.FLOAT for t in net.outputs)
            by_name = {layer.name: layer for layer in net.layers}

            if build_fn is bt_graph.build_vision_network:
                assert by_name["vision.patch_embed"].inputs[0].dtype == _FakeDataType.FLOAT
                assert by_name["vision.patch_embed"].get_output(0).dtype == _FakeDataType.FLOAT

            for layer in net.layers:
                if layer.name.endswith((".mean", ".var", ".std", ".div", ".scale", ".shift")):
                    assert layer.get_output(0).dtype == _FakeDataType.FLOAT, layer.name
                if layer.name.endswith((".q_scaled", ".qk", ".mask_select", ".softmax", ".pv")):
                    assert layer.get_output(0).dtype == _FakeDataType.FLOAT, layer.name
                    assert all(
                        inp.dtype in (_FakeDataType.FLOAT, _FakeDataType.BOOL) for inp in layer.inputs
                    ), layer.name
                if ".qgelu." in layer.name or ".gelu." in layer.name or layer.name.endswith("_tanh"):
                    assert layer.get_output(0).dtype == _FakeDataType.FLOAT, layer.name
                if layer.name.endswith(
                    (".q.mm", ".k.mm", ".v.mm", ".qkv.mm", ".inter.mm", ".out.mm", ".c_fc.mm", ".c_proj.mm")
                ):
                    assert layer.inputs[0].dtype == _FakeDataType.FLOAT, layer.name
                    assert layer.get_output(0).dtype == _FakeDataType.FLOAT, layer.name
                if any(
                    tag in layer.name
                    for tag in ("itc_image_head", "itc_text_head", "itc_cross_modal_head", "itm_score")
                ):
                    assert layer.get_output(0).dtype == _FakeDataType.FLOAT, layer.name
    finally:
        if had_graph_mod and orig_graph_mod is not None:
            sys.modules["families.bridgetower.graph"] = orig_graph_mod
        else:
            sys.modules.pop("families.bridgetower.graph", None)
        if had_graph_attr:
            bt_pkg.graph = orig_graph_attr
        elif hasattr(bt_pkg, "graph"):
            delattr(bt_pkg, "graph")

    # Numerical regression: finite FP16 up-projection inputs overflow to -inf and produce NaN
    # in GELU/QuickGELU (-inf * 0 = NaN), whereas FP32 up-projection stays finite.
    with np.errstate(over="ignore", invalid="ignore"):
        x16 = np.full((1, 64), 40.0, dtype=np.float16)
        w16 = np.full((64, 1), -40.0, dtype=np.float16)
        up16 = np.matmul(x16, w16)
        assert np.isneginf(up16).all()
        gelu_from_fp16 = up16.astype(np.float32) * (1.0 / (1.0 + np.exp(-1.702 * up16.astype(np.float32))))
        assert np.isnan(gelu_from_fp16).all()

        up32 = np.matmul(x16.astype(np.float32), w16.astype(np.float32))
        assert np.all(np.isfinite(up32)) and np.allclose(up32, -102400.0)


def test_e2e_selection_rejects_unmatched_testcase(monkeypatch) -> None:
    from families.bridgetower.tests import test_e2e

    class _FakeConfig:
        def __init__(self, models, testcases):
            self._models = models
            self._testcases = testcases

        def getoption(self, name, default=None):
            if name == "--e2e-model":
                return self._models
            if name == "--e2e-testcase":
                return self._testcases
            return default

    manifest = {"name": "bridgetower-large-itm-mlm-itc"}
    collected_bt = {"bridgetower-large-itm-mlm-itc"}

    # Unmatched testcase-only selection must fail loudly.
    with pytest.raises(pytest.fail.Exception, match="matches no E2E case"):
        test_e2e._require_selected(
            "bridgetower-large-itm-mlm-itc",
            manifest,
            _FakeConfig([], ["does-not-exist"]),
            collected_bt,
        )

    # Testcase owned by another collected family skips cleanly.
    with pytest.raises(pytest.skip.Exception):
        test_e2e._require_selected(
            "bridgetower-large-itm-mlm-itc",
            manifest,
            _FakeConfig([], ["other-family-case"]),
            collected_bt | {"other-family-case"},
        )

    # Family model filter + unmatched testcase fails loudly.
    with pytest.raises(pytest.fail.Exception, match="matches none of the selected"):
        test_e2e._require_selected(
            "bridgetower-large-itm-mlm-itc",
            manifest,
            _FakeConfig(["bridgetower"], ["wrong-case"]),
            collected_bt,
        )


def test_pillow_bicubic_golden_matches_installed_processor() -> None:
    transformers = pytest.importorskip("transformers")
    PIL_Image = pytest.importorskip("PIL.Image")

    golden_path = Path(__file__).resolve().parent / "data" / "pillow_bicubic_golden.json"
    doc = json.loads(golden_path.read_text(encoding="utf-8"))
    for case in doc["cases"]:
        h, w, seed = case["height"], case["width"], case["seed"]
        state = seed & 0xFFFFFFFF
        buf = np.empty((h * w * 3,), dtype=np.uint8)
        for i in range(buf.size):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            buf[i] = (state >> 24) & 0xFF
        arr = buf.reshape((h, w, 3))
        proc = transformers.BridgeTowerImageProcessor(
            size={"shortest_edge": case["shortest_edge"]},
            crop_size={"shortest_edge": case["crop_size"]},
            size_divisor=case["size_divisor"],
        )
        actual = proc(PIL_Image.fromarray(arr), return_tensors="np")["pixel_values"][0]
        worst = max(abs(float(actual[c, y, x]) - exp) for c, y, x, exp in case["samples"])
        assert worst <= 1e-6, f"golden drift in {case['name']}: {worst}"


def test_e2e_reference_comparison_earns_reference_passed_badge(tmp_path: Path) -> None:
    import re

    from families.bridgetower.tests.test_e2e import reference_checks, reference_comparison_record
    from tools.e2e_report import render_case

    def verdict(case: dict) -> str:
        page = render_case(case, tmp_path)
        found = re.search(r'<section class="case"[^>]*\bdata-status="([a-z]+)"', page)
        assert found is not None, page[:400]
        return found.group(1)

    checks = reference_checks(
        cross_delta=1e-6,
        cross_cosine=0.999999,
        image_delta=1e-6,
        image_cosine=0.999999,
        text_delta=1e-6,
        text_cosine=0.999999,
        itm_delta=1e-5,
        positive_outranks_negative=True,
        agrees=True,
        embedding_tolerance=1e-4,
        logit_tolerance=1e-3,
        cosine_floor=0.999,
    )
    native_art = {"artifact": "artifacts/native_cross_embedding.npy", "size_bytes": 2176}
    ref_art = {"artifact": "artifacts/reference_cross_embedding.npy", "size_bytes": 2176}
    record = reference_comparison_record("bridgetower-large-itm-mlm-itc", native_art, ref_art, checks)
    with pytest.raises(ValueError, match="two different artifacts"):
        reference_comparison_record("dup", native_art, native_art, checks)

    data = {
        "status": "passed",
        "family": "bridgetower",
        "case": "bridgetower-large-itm-mlm-itc",
        "checks": [],
        "reference_comparison": record,
    }
    assert verdict(data) == "reference"
    same = {**record, "reference": native_art}
    assert verdict({**data, "reference_comparison": same}) == "unverified"
