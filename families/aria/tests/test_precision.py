# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precision boundary and synthetic tiny-Aria numerical parity tests."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.aria.graph import Graph
from families.aria.tests.test_model import _make_tiny_checkpoint_dir
from tensorrt_model_connect import BuildRequest, build


class _EvalTensor:
    def __init__(self, data: np.ndarray, dtype: str):
        self.data = _cast_array(data, dtype)
        self.dtype = dtype
        self.shape = self.data.shape


def _cast_array(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bfloat16":
        return np.asarray(arr, dtype=np.float32).astype(ml_dtypes.bfloat16)
    if dtype == "float32":
        return np.asarray(arr, dtype=np.float32)
    if dtype == "int32":
        return np.asarray(arr, dtype=np.int32)
    if dtype == "bool":
        return np.asarray(arr, dtype=bool)
    raise AssertionError(dtype)


def _eval_op(data_a: np.ndarray, data_b: np.ndarray, dtype: str, fn) -> _EvalTensor:
    a = data_a.astype(np.float32)
    b = data_b.astype(np.float32)
    return _EvalTensor(fn(a, b), dtype)


class _EvalLayer:
    def __init__(self, out: _EvalTensor):
        self._out = out

    def get_output(self, idx: int) -> _EvalTensor:
        assert idx == 0
        return self._out


class _EvalNetwork:
    """Executes every TensorRT Graph op at its exact declared TensorRT dtype (BF16 vs FP32)."""

    def add_constant(self, shape, weights):
        return _EvalLayer(_EvalTensor(weights.array.reshape(shape), weights.dtype))

    def add_cast(self, tensor: _EvalTensor, dtype: str):
        return _EvalLayer(_EvalTensor(tensor.data, dtype))

    def add_elementwise(self, a: _EvalTensor, b: _EvalTensor, op: str):
        assert a.dtype == b.dtype
        if op == "EQUAL":
            return _EvalLayer(_EvalTensor(np.equal(a.data, b.data), "bool"))
        ops = {
            "SUM": np.add,
            "SUB": np.subtract,
            "PROD": np.multiply,
            "DIV": np.divide,
            "MAX": np.maximum,
        }
        return _EvalLayer(_eval_op(a.data, b.data, a.dtype, ops[op]))

    def add_select(self, cond: _EvalTensor, true_val: _EvalTensor, false_val: _EvalTensor):
        assert cond.dtype == "bool" and true_val.dtype == false_val.dtype
        return _EvalLayer(_EvalTensor(np.where(cond.data, true_val.data, false_val.data), true_val.dtype))

    def add_reduce(self, tensor: _EvalTensor, op: str, axes: int, keep: bool):
        axis = tuple(i for i in range(tensor.data.ndim) if axes & (1 << i))
        if op == "MAX":
            return _EvalLayer(
                _EvalTensor(np.max(tensor.data.astype(np.float32), axis=axis, keepdims=keep), tensor.dtype)
            )
        if tensor.dtype == "bfloat16":
            # Sequential BF16 accumulation exposes precision loss if a reduction omits FP32.
            arr = tensor.data
            for ax in reversed(axis):
                acc = np.zeros(arr.shape[:ax] + arr.shape[ax + 1 :], dtype=ml_dtypes.bfloat16)
                for idx in range(arr.shape[ax]):
                    sl = np.take(arr, idx, axis=ax)
                    acc = (acc.astype(np.float32) + sl.astype(np.float32)).astype(ml_dtypes.bfloat16)
                if op == "AVG":
                    acc = (acc.astype(np.float32) / np.float32(arr.shape[ax])).astype(ml_dtypes.bfloat16)
                arr = np.expand_dims(acc, axis=ax) if keep else acc
            return _EvalLayer(_EvalTensor(arr, "bfloat16"))
        fn = np.mean if op == "AVG" else np.sum
        return _EvalLayer(_EvalTensor(fn(tensor.data.astype(np.float32), axis=axis, keepdims=keep), tensor.dtype))

    def add_unary(self, tensor: _EvalTensor, op: str):
        arr = tensor.data.astype(np.float32)
        if op == "SQRT":
            out = np.sqrt(arr)
        elif op == "RECIP":
            out = 1.0 / arr
        elif op == "NEG":
            out = -arr
        elif op == "ABS":
            out = np.abs(arr)
        else:
            raise AssertionError(op)
        return _EvalLayer(_EvalTensor(out, tensor.dtype))

    def add_activation(self, tensor: _EvalTensor, kind: str):
        arr = tensor.data.astype(np.float32)
        if kind == "SIGMOID":
            out = 1.0 / (1.0 + np.exp(-arr))
        elif kind == "TANH":
            out = np.tanh(arr)
        else:
            raise AssertionError(kind)
        return _EvalLayer(_EvalTensor(out, tensor.dtype))

    def add_matrix_multiply(self, a: _EvalTensor, _op_a: str, b: _EvalTensor, op_b: str):
        assert a.dtype == b.dtype
        lhs = a.data.astype(np.float32)
        rhs = b.data.astype(np.float32)
        if op_b == "T":
            rhs = np.swapaxes(rhs, -1, -2)
        return _EvalLayer(_EvalTensor(np.matmul(lhs, rhs), a.dtype))

    def add_softmax(self, tensor: _EvalTensor):
        class _SoftmaxLayer:
            def __init__(self, t):
                self._t = t
                self.axes = 0

            def get_output(self, idx: int):
                assert idx == 0
                axis = int(round(math.log2(self.axes)))
                arr = self._t.data.astype(np.float32)
                shifted = arr - np.max(arr, axis=axis, keepdims=True)
                exp = np.exp(shifted)
                return _EvalTensor(exp / np.sum(exp, axis=axis, keepdims=True), self._t.dtype)

        return _SoftmaxLayer(tensor)


def _install_eval_trt(monkeypatch):
    fake = types.ModuleType("tensorrt")
    fake.bfloat16 = "bfloat16"
    fake.float32 = "float32"
    fake.int32 = "int32"

    class _Weights:
        def __init__(self, arg0, *rest):
            if isinstance(arg0, str):
                # trt.Weights(trt.bfloat16, ptr, size): reconstruct from numpy caller buffer via ctypes
                import ctypes

                ptr, size = rest
                buf = (ctypes.c_uint16 * size).from_address(ptr)
                self.array = np.ctypeslib.as_array(buf).view(ml_dtypes.bfloat16).copy()
                self.dtype = arg0
            else:
                self.array = np.asarray(arg0).copy()
                self.dtype = "int32" if self.array.dtype == np.int32 else "float32"

    fake.Weights = _Weights
    fake.ElementWiseOperation = types.SimpleNamespace(
        SUM="SUM", SUB="SUB", PROD="PROD", DIV="DIV", MAX="MAX", EQUAL="EQUAL"
    )
    fake.ReduceOperation = types.SimpleNamespace(AVG="AVG", SUM="SUM", MAX="MAX")
    fake.UnaryOperation = types.SimpleNamespace(SQRT="SQRT", RECIP="RECIP", NEG="NEG", ABS="ABS")
    fake.ActivationType = types.SimpleNamespace(SIGMOID="SIGMOID", TANH="TANH")
    fake.MatrixOperation = types.SimpleNamespace(NONE="NONE", TRANSPOSE="T")
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    return fake


def test_graph_fp32_boundaries_hold_on_adversarial_inputs(monkeypatch):
    """Execute production Graph ops in BF16 mode on inputs that fail without FP32 boundaries."""
    fake_trt = _install_eval_trt(monkeypatch)
    net = _EvalNetwork()
    g = Graph(net, fake_trt.bfloat16)

    # 1. RMSNorm on large finite BF16 values (~1e20) whose squares overflow FP32 without pre-scaling.
    big_x = np.array([[1e20, -1e20, 1e20, -1e20]], dtype=np.float32)
    w_raw = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    out_big_rms = g.rms_norm(_EvalTensor(big_x, "bfloat16"), w_raw, 1e-6)
    assert out_big_rms.dtype == "bfloat16"
    assert np.max(np.abs(out_big_rms.data.astype(np.float32) - np.array([[1.0, -1.0, 1.0, -1.0]]))) <= 1e-2
    # Negative control: unscaled FP32 squaring overflows to inf and collapses normalized output to 0.
    with np.errstate(over="ignore"):
        unscaled_sq = big_x * big_x
        naive_rms = big_x / np.sqrt(np.mean(unscaled_sq, axis=-1, keepdims=True) + np.float32(1e-6))
    assert np.all(naive_rms == 0.0)

    # Also check BF16-only RMSNorm negative control vs FP32 RMSNorm on asymmetric magnitudes.
    asym_x = np.array([[64.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    out_asym_rms = g.rms_norm(_EvalTensor(asym_x, "bfloat16"), w_raw, 1e-6)
    expected_asym = (
        asym_x / np.sqrt(np.mean(asym_x**2, axis=-1, keepdims=True) + np.float32(1e-6))
    ).astype(ml_dtypes.bfloat16)
    assert np.max(np.abs(out_asym_rms.data.astype(np.float32) - expected_asym.astype(np.float32))) <= 1e-2
    # Negative control: extreme LayerNorm input [3e38, 3e38, 3e38, -3e38] overflows unscaled mean/centering.
    extreme_ln = np.array([[3e38, 3e38, 3e38, -3e38]], dtype=np.float32)
    out_ext_ln = g.layer_norm(
        _EvalTensor(extreme_ln, "bfloat16"), w_raw, np.zeros(4, dtype=np.float32), 1e-5
    )
    assert np.all(np.isfinite(out_ext_ln.data.astype(np.float32)))
    assert abs(float(out_ext_ln.data[0, 3]) - (-math.sqrt(3.0))) < 0.05
    with np.errstate(over="ignore", invalid="ignore"):
        unscaled_centered = extreme_ln - np.mean(extreme_ln, axis=-1, keepdims=True)
    assert not np.all(np.isfinite(unscaled_centered))

    # Negative control: constant large row [1e20]*4 must return exact bias, never 0*inf=NaN.
    const_big = np.full((1, 4), 1e20, dtype=np.float32)
    bias_val = np.array([0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    out_const_ln = g.layer_norm(_EvalTensor(const_big, "bfloat16"), w_raw, bias_val, 1e-5)
    assert np.all(np.isfinite(out_const_ln.data.astype(np.float32)))
    assert np.max(np.abs(out_const_ln.data.astype(np.float32) - bias_val)) <= 1e-2

    # Negative control: constant tiny row [1e-16]*4 with eps=1e-32 preserves exact configured eps (~0.7071).
    tiny_x = np.full((1, 4), 1e-16, dtype=np.float32)
    out_tiny_rms = g.rms_norm(_EvalTensor(tiny_x, "float32"), w_raw, 1e-32)
    assert abs(float(out_tiny_rms.data[0, 0]) - math.sqrt(0.5)) < 1e-4

    # Negative control: scale=1e24 with eps=1e38 preserves (eps * inv_scale) * inv_scale = 1e-10
    # instead of underflowing inv_scale^2 to 0 on a nearly constant row.
    nearly_const = np.array([[1e24, 1e24, 1e24, 1e24 + 1e18]], dtype=np.float32)
    out_eps_order = g.layer_norm(
        _EvalTensor(nearly_const, "float32"), w_raw, np.zeros(4, dtype=np.float32), 1e38
    )
    # Centered scaled diffs are ~[-2.5e-7, -2.5e-7, -2.5e-7, +7.5e-7], var_s ~ 1.875e-13 << 1e-10,
    # so denominator is dominated by sqrt(1e-10) = 1e-5 -> output is ~0.075 (not 0 and not sqrt(3)).
    assert np.all(np.isfinite(out_eps_order.data))
    expected_ext = (nearly_const - np.mean(nearly_const, dtype=np.float64)) / math.sqrt(
        float(np.mean((nearly_const - np.mean(nearly_const, dtype=np.float64)) ** 2, dtype=np.float64))
        + 1e38
    )
    assert abs(float(out_eps_order.data[0, 3]) - float(expected_ext[0, 3])) < 0.01
    assert float(out_eps_order.data[0, 3]) > 0.05

    # 2b. Attention scales Q and K before matmul so 64-dim 3e18 vectors stay finite, and -inf masks out keys even for large negative valid scores.
    q_big = _EvalTensor(np.full((1, 1, 1, 64), 3e18, dtype=np.float32), "bfloat16")
    k_big = _EvalTensor(np.full((1, 1, 2, 64), 3e18, dtype=np.float32), "bfloat16")
    v_big = _EvalTensor(np.array([[[[1.0] * 64, [3.0] * 64]]], dtype=np.float32), "bfloat16")
    mask_inf = _EvalTensor(np.array([[[[0.0, -np.inf]]]], dtype=np.float32), "float32")
    attn_masked = g.attention(
        _EvalTensor(np.full((1, 1, 1, 64), -1e10, dtype=np.float32), "float32"),
        _EvalTensor(np.full((1, 1, 2, 64), 1e10, dtype=np.float32), "float32"),
        v_big,
        scale=64.0**-0.5,
        mask=mask_inf,
    )
    assert np.max(np.abs(attn_masked.data - 1.0)) < 1e-5
    attn_out = g.attention(q_big, k_big, v_big, scale=64.0**-0.5)
    assert np.all(np.isfinite(attn_out.data))
    assert np.max(np.abs(attn_out.data - 2.0)) < 1e-4
    with np.errstate(over="ignore"):
        unscaled_dot = np.matmul(q_big.data.astype(np.float32), np.swapaxes(k_big.data.astype(np.float32), -1, -2))
    assert np.all(np.isinf(unscaled_dot))

    # 2. LayerNorm on large mean offset with BF16-distinct channels where BF16-only variance fails.
    ln_raw = np.array([[500.0, 504.0, 496.0, 500.0]], dtype=np.float32)
    out_ln = g.layer_norm(_EvalTensor(ln_raw, "bfloat16"), w_raw, np.zeros(4, dtype=np.float32), 1e-5)
    ln_f32 = ln_raw.astype(ml_dtypes.bfloat16).astype(np.float32)
    ln_ref = ((ln_f32 - ln_f32.mean()) / np.sqrt(np.mean((ln_f32 - ln_f32.mean()) ** 2) + 1e-5)).astype(
        ml_dtypes.bfloat16
    )
    assert np.all(np.isfinite(out_ln.data.astype(np.float32)))
    assert np.max(np.abs(out_ln.data.astype(np.float32) - ln_ref.astype(np.float32))) <= 2e-2
    # Verify non-trivial reference variance (channels did not collapse under BF16 rounding).
    assert float(np.max(np.abs(ln_ref.astype(np.float32)))) > 1.0
    # A naive BF16 mean/centered reduction loses precision when mean + channel sums exceed BF16 ULP.
    ln_bf16_t = _EvalTensor(np.array([[1000.0, 1008.0, 992.0, 1000.0]], dtype=np.float32), "bfloat16")
    bf16_mean = g.reduce(ln_bf16_t, fake_trt.ReduceOperation.AVG, 1, keep=True)
    bf16_centered = g.sub(ln_bf16_t, bf16_mean)
    bf16_var = g.reduce(g.mul(bf16_centered, bf16_centered), fake_trt.ReduceOperation.AVG, 1, keep=True)
    # 1000 + 1008 = 2008 -> BF16 2016; + 992 = 3008; + 1000 = 4008 -> BF16 4000; /4 = 1000, while
    # asymmetric 1000 + 8 + 8 + 8 drifts in BF16 sequential sum whereas FP32 stays exact.
    asym_raw = np.array([[1024.0, 1024.0, 1024.0, 1032.0]], dtype=np.float32)
    asym_out = g.layer_norm(_EvalTensor(asym_raw, "bfloat16"), w_raw, np.zeros(4, dtype=np.float32), 1e-5)
    asym_naive_mean = g.reduce(_EvalTensor(asym_raw, "bfloat16"), fake_trt.ReduceOperation.AVG, 1, keep=True)
    assert abs(float(asym_naive_mean.data[0, 0]) - 1026.0) >= 2.0
    assert abs(float(asym_out.data[0, 3]) - math.sqrt(3.0)) < 0.05
    assert np.all(np.isfinite(bf16_var.data.astype(np.float32)))

    # 3. Non-finite checkpoint constant checks reject both FP32 overflow and native BF16 NaN.
    with pytest.raises(ValueError, match="overflows bfloat16"):
        g.const(np.array([3.4e38], dtype=np.float32), fake_trt.bfloat16)
    with pytest.raises(ValueError, match="non-finite"):
        g.const(np.array([np.nan], dtype=np.float32).astype(ml_dtypes.bfloat16), fake_trt.bfloat16)

    # 4. SwiGLU product via silu_f32 * f32(gate) stays FP32 through the product, matching FP32 reference.
    proj_t = _EvalTensor(np.array([[10.0, -5.0, 2.5, 0.5]], dtype=np.float32), "bfloat16")
    gate_t = _EvalTensor(np.array([[20.0, 30.0, -4.0, 8.0]], dtype=np.float32), "bfloat16")
    act_f32 = g.mul(g.silu_f32(proj_t), g.f32(gate_t))
    assert act_f32.dtype == "float32"
    p32 = proj_t.data.astype(np.float32)
    g32 = gate_t.data.astype(np.float32)
    ref_swiglu = (p32 / (1.0 + np.exp(-p32))) * g32
    assert np.max(np.abs(act_f32.data - ref_swiglu)) < 1e-4

    # 5. FP32 expert reduction recovers small expert contributions cancelled by BF16 summation.
    exp_vals = np.array([[100.0], [0.125], [0.125], [0.125], [0.125], [-100.0]], dtype=np.float32)
    exp_bf16 = _EvalTensor(exp_vals, "bfloat16")
    fp32_sum = g.reduce(g.f32(exp_bf16), fake_trt.ReduceOperation.SUM, 0, keep=True)
    bf16_sum = g.reduce(exp_bf16, fake_trt.ReduceOperation.SUM, 0, keep=True)
    assert abs(float(fp32_sum.data[0, 0]) - 0.5) < 1e-6
    assert abs(float(bf16_sum.data[0, 0]) - 0.5) > 0.25


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tiny_aria_matches_transformers_reference(precision: str, tmp_path: Path):
    """End-to-end build + native run parity against PyTorch AriaForConditionalGeneration."""
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    from transformers import (
        AriaConfig,
        AriaForConditionalGeneration,
        AriaImageProcessor,
        AriaProcessor,
        AutoTokenizer,
    )

    binary = os.environ.get("TRTMC_BINARY")
    runtime = os.environ.get("TRTMC_RUNTIME_ROOT")
    if not binary or not runtime:
        pytest.skip("TRTMC_BINARY and TRTMC_RUNTIME_ROOT are required for GPU parity test")

    ckpt_dir = tmp_path / f"tiny_{precision}"
    ckpt_dir.mkdir()
    _make_tiny_checkpoint_dir(ckpt_dir, with_weights=False)

    torch.manual_seed(1234)
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    hf_cfg = AriaConfig(**raw_cfg)
    assert hf_cfg.vision_config.num_attention_heads == 4
    assert hf_cfg.vision_config.image_size == 490
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    model = AriaForConditionalGeneration(hf_cfg).to(dtype=dtype).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name and param.ndim >= 2:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
            elif "query" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)

    state = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.language_model."):
            out_k = "language_model.model." + k[len("model.language_model.") :]
        elif k.startswith("model.vision_tower."):
            out_k = "vision_tower." + k[len("model.vision_tower.") :]
        elif k.startswith("model.multi_modal_projector."):
            out_k = "multi_modal_projector." + k[len("model.multi_modal_projector.") :]
        elif k == "lm_head.weight":
            out_k = "language_model.lm_head.weight"
        else:
            out_k = k
        state[out_k] = v.detach().cpu().contiguous()
    save_file(state, str(ckpt_dir / "model.safetensors"))

    rng = np.random.default_rng(7)
    img_arr = rng.integers(0, 256, size=(30, 50, 3), dtype=np.uint8)
    img_path = tmp_path / "non_square.png"
    Image.fromarray(img_arr).save(img_path)

    capacity = 256
    max_new = 6
    bundle = tmp_path / f"tiny_{precision}.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_dir,
            output_path=bundle,
            family="aria",
            task="images_text_to_text",
            precision=precision,
            max_sequence_length=capacity,
        )
    )

    tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    img_proc = AriaImageProcessor.from_pretrained(ckpt_dir, local_files_only=True)
    chat_template = json.loads((ckpt_dir / "chat_template.json").read_text(encoding="utf-8"))[
        "chat_template"
    ]
    proc_hf = AriaProcessor(
        image_processor=img_proc,
        tokenizer=tok,
        chat_template=chat_template,
        size_conversion={"490": 4},
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "t0 t1"}]}]
    rendered = proc_hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc_hf(
        text=rendered,
        images=Image.open(img_path).convert("RGB"),
        max_image_size=490,
        return_tensors="pt",
    )
    assert tuple(inputs["pixel_values"].shape) == (1, 3, 490, 490)
    assert inputs["input_ids"].shape[1] + max_new <= capacity
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = runtime + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(
        [
            binary,
            "run",
            str(bundle),
            "--runtime-root",
            runtime,
            "--image",
            str(img_path),
            "--prompt",
            "t0 t1",
            "--set",
            f"max_new_tokens={max_new}",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    native = json.loads(proc.stdout)

    model = model.to("cuda")
    model.config._attn_implementation = "eager"
    model.config.vision_config._attn_implementation = "eager"
    model.config.text_config._attn_implementation = "eager"
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    ref_ids = out[0, inputs["input_ids"].shape[1] :].tolist()
    assert native["token_ids"] == ref_ids, (precision, native["token_ids"], ref_ids)
