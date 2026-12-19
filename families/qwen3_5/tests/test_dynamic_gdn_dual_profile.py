# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic GDN TVM-FFI BYOK kernel and dual-profile + native KV tests for Qwen3.5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from .. import model, native_kernels  # noqa: E402
from ..config import ModelConfig  # noqa: E402
from .test_chunked_prefill import MASKED, NEXT_TOKEN, PROMPT, _Stepper, _engine, _state  # noqa: E402
from .test_quantization import _calibrate, _write_checkpoint  # noqa: E402


def _reference_gdn_fp64(
    qkv: np.ndarray,
    z: np.ndarray,
    a_raw: np.ndarray,
    b_raw: np.ndarray,
    conv_state_in: np.ndarray,
    conv_w: np.ndarray,
    conv_bias: np.ndarray,
    A: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    ssm_state_in: np.ndarray,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    gate_type: str = "silu",
    eps: float = 1e-6,
    act_torch_dtype=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact token-by-token FP64 reference of Qwen3.5 Gated DeltaNet."""
    seq_len, conv_dim = qkv.shape
    d_conv = conv_state_in.shape[1]
    qk_dim = num_kv_heads * head_dim
    d_inner = num_heads * head_dim
    groups = num_heads // num_kv_heads

    conv_state = conv_state_in.astype(np.float64).copy()
    ssm_state = ssm_state_in.astype(np.float64).copy()
    conv_w64 = conv_w.astype(np.float64)
    conv_b64 = conv_bias.astype(np.float64)
    A64 = A.astype(np.float64)
    dt64 = dt_bias.astype(np.float64)
    norm64 = norm_w.astype(np.float64).reshape(num_heads, head_dim)
    out = np.zeros((seq_len, d_inner), dtype=np.float64)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for t in range(seq_len):
        x = qkv[t].astype(np.float64)
        if d_conv > 1:
            conv_state = np.concatenate([conv_state[:, 1:], x[:, None]], axis=1)
        else:
            conv_state = x[:, None]
        conv_out = (conv_state * conv_w64).sum(axis=1) + conv_b64
        act = conv_out * sigmoid(conv_out)
        if act_torch_dtype is not None:
            act = torch.from_numpy(act.astype(np.float32)).to(act_torch_dtype).double().numpy()

        q = act[:qk_dim].reshape(num_kv_heads, head_dim)
        k = act[qk_dim : 2 * qk_dim].reshape(num_kv_heads, head_dim)
        v = act[2 * qk_dim :].reshape(num_heads, head_dim)

        q = q / np.sqrt((q * q).sum(axis=-1, keepdims=True) + eps)
        k = k / np.sqrt((k * k).sum(axis=-1, keepdims=True) + eps)
        if act_torch_dtype is not None:
            q = torch.from_numpy(q.astype(np.float32)).to(act_torch_dtype).double().numpy()
            k = torch.from_numpy(k.astype(np.float32)).to(act_torch_dtype).double().numpy()
        q = np.repeat(q, groups, axis=0) / np.sqrt(float(head_dim))
        k = np.repeat(k, groups, axis=0)

        a_t = a_raw[t].astype(np.float64) + dt64
        softplus = np.where(a_t > 20.0, a_t, np.log1p(np.exp(a_t)))
        decay = np.exp(A64 * softplus)[:, None, None]
        beta = sigmoid(b_raw[t].astype(np.float64))
        if act_torch_dtype is not None:
            beta = torch.from_numpy(beta.astype(np.float32)).to(act_torch_dtype).double().numpy()
        beta = beta[:, None]

        ssm_state = ssm_state * decay
        kv_mem = np.einsum("hkv,hk->hv", ssm_state, k)
        delta = (v - kv_mem) * beta
        ssm_state = ssm_state + np.einsum("hk,hv->hkv", k, delta)
        raw_out = np.einsum("hkv,hk->hv", ssm_state, q)
        if act_torch_dtype is not None:
            raw_out = torch.from_numpy(raw_out.astype(np.float32)).to(act_torch_dtype).double().numpy()

        rms = np.sqrt((raw_out * raw_out).mean(axis=-1, keepdims=True) + eps)
        normed = (raw_out / rms) * norm64
        zt = z[t].astype(np.float64).reshape(num_heads, head_dim)
        gate = sigmoid(zt) if gate_type == "sigmoid" else zt * sigmoid(zt)
        out[t] = (normed * gate).reshape(d_inner)

    return out, conv_state, ssm_state


def _build_standalone_gdn_engine(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_conv: int,
    max_tokens: int,
    trt_dtype,
    gate_type: str = "silu",
):
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    qkv = network.add_input("qkv", trt_dtype, (-1, conv_dim))
    z = network.add_input("z", trt_dtype, (-1, d_inner))
    a_raw = network.add_input("a_raw", trt_dtype, (-1, num_heads))
    b_raw = network.add_input("b_raw", trt_dtype, (-1, num_heads))
    conv_state_in = network.add_input("conv_state_in", trt_dtype, (conv_dim, d_conv))
    conv_w = network.add_input("conv_w", trt_dtype, (conv_dim, d_conv))
    conv_bias = network.add_input("conv_bias", trt_dtype, (conv_dim,))
    A = network.add_input("A", trt.float32, (num_heads,))
    dt_bias = network.add_input("dt_bias", trt.float32, (num_heads,))
    norm_w = network.add_input("norm_w", trt.float32, (d_inner,))
    ssm_state_in = network.add_input("ssm_state_in", trt.float32, (num_heads, head_dim, head_dim))

    out, present_conv, present_ssm = native_kernels.add_gdn_forward(
        network,
        qkv=qkv,
        z=z,
        a_raw=a_raw,
        b_raw=b_raw,
        conv_state_in=conv_state_in,
        conv_w=conv_w,
        conv_bias=conv_bias,
        A=A,
        dt_bias=dt_bias,
        norm_w=norm_w,
        ssm_state_in=ssm_state_in,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_tokens=max_tokens,
        gate_type=gate_type,
        eps=1e-6,
    )
    out.name = "out"
    present_conv.name = "present_conv"
    present_ssm.name = "present_ssm"
    network.mark_output(out)
    network.mark_output(present_conv)
    network.mark_output(present_ssm)

    cfg = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    opt = min(32, max_tokens)
    profile.set_shape("qkv", (1, conv_dim), (opt, conv_dim), (max_tokens, conv_dim))
    profile.set_shape("z", (1, d_inner), (opt, d_inner), (max_tokens, d_inner))
    profile.set_shape("a_raw", (1, num_heads), (opt, num_heads), (max_tokens, num_heads))
    profile.set_shape("b_raw", (1, num_heads), (opt, num_heads), (max_tokens, num_heads))
    cfg.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, cfg)
    assert plan is not None
    return trt.Runtime(logger).deserialize_cuda_engine(plan)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("trt_dtype", "torch_dtype", "tol"),
    [
        (trt.float32, torch.float32, 1e-4),
        (trt.float16, torch.float16, 3e-3),
        (trt.bfloat16, torch.bfloat16, 2e-2),
    ],
)
@pytest.mark.parametrize("gate_type", ["silu", "sigmoid"])
def test_byok_gdn_kernel_matches_fp64_reference_across_dynamic_lengths(
    trt_dtype, torch_dtype, tol, gate_type
) -> None:
    """Dynamic BYOK GDN kernel matches token-by-token FP64 reference for T=1 and multi-chunk T>64."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not native_kernels.gdn_kernels_available():
        pytest.skip("requires TVM-FFI BYOK GDN native library")

    num_heads, num_kv_heads, head_dim, d_conv, max_tokens = 4, 2, 64, 4, 130
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    engine = _build_standalone_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=max_tokens,
        trt_dtype=trt_dtype,
        gate_type=gate_type,
    )
    context = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    rng = np.random.default_rng(42)

    for seq_len in (1, 7, 32, 33, 70, 130):
        qkv_t = torch.from_numpy(rng.normal(0, 0.4, (seq_len, conv_dim)).astype(np.float32)).to(torch_dtype)
        z_t = torch.from_numpy(rng.normal(0, 0.4, (seq_len, d_inner)).astype(np.float32)).to(torch_dtype)
        a_t = torch.from_numpy(rng.normal(-0.5, 0.5, (seq_len, num_heads)).astype(np.float32)).to(torch_dtype)
        b_t = torch.from_numpy(rng.normal(0, 0.5, (seq_len, num_heads)).astype(np.float32)).to(torch_dtype)
        conv_s_t = torch.from_numpy(rng.normal(0, 0.3, (conv_dim, d_conv)).astype(np.float32)).to(torch_dtype)
        conv_w_t = torch.from_numpy(rng.normal(0, 0.3, (conv_dim, d_conv)).astype(np.float32)).to(torch_dtype)
        conv_b_t = torch.from_numpy(rng.normal(0, 0.1, (conv_dim,)).astype(np.float32)).to(torch_dtype)
        A_t = torch.from_numpy((-np.exp(rng.normal(-1.0, 0.3, (num_heads,)))).astype(np.float32))
        dt_t = torch.from_numpy(rng.normal(0, 0.2, (num_heads,)).astype(np.float32))
        norm_w_t = torch.from_numpy(rng.normal(1.0, 0.1, (d_inner,)).astype(np.float32))
        ssm_s_t = torch.from_numpy(rng.normal(0, 0.2, (num_heads, head_dim, head_dim)).astype(np.float32))

        want_out, want_conv, want_ssm = _reference_gdn_fp64(
            qkv_t.float().numpy(),
            z_t.float().numpy(),
            a_t.float().numpy(),
            b_t.float().numpy(),
            conv_s_t.float().numpy(),
            conv_w_t.float().numpy(),
            conv_b_t.float().numpy(),
            A_t.numpy(),
            dt_t.numpy(),
            norm_w_t.numpy(),
            ssm_s_t.numpy(),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            gate_type=gate_type,
            act_torch_dtype=torch_dtype,
        )

        gpu_inputs = {
            "qkv": qkv_t.cuda(),
            "z": z_t.cuda(),
            "a_raw": a_t.cuda(),
            "b_raw": b_t.cuda(),
            "conv_state_in": conv_s_t.cuda(),
            "conv_w": conv_w_t.cuda(),
            "conv_bias": conv_b_t.cuda(),
            "A": A_t.cuda(),
            "dt_bias": dt_t.cuda(),
            "norm_w": norm_w_t.cuda(),
            "ssm_state_in": ssm_s_t.cuda(),
        }
        for name, tensor in gpu_inputs.items():
            if -1 in tuple(engine.get_tensor_shape(name)):
                assert context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        out_t = torch.empty((seq_len, d_inner), dtype=torch_dtype, device="cuda")
        conv_out_t = torch.empty((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
        ssm_out_t = torch.empty((num_heads, head_dim, head_dim), dtype=torch.float32, device="cuda")
        context.set_tensor_address("out", out_t.data_ptr())
        context.set_tensor_address("present_conv", conv_out_t.data_ptr())
        context.set_tensor_address("present_ssm", ssm_out_t.data_ptr())
        assert context.execute_async_v3(stream)
        torch.cuda.synchronize()

        got_out = out_t.float().cpu().numpy()
        got_conv = conv_out_t.float().cpu().numpy()
        got_ssm = ssm_out_t.float().cpu().numpy()

        np.testing.assert_allclose(got_conv, want_conv, rtol=0, atol=1e-6)
        out_err = np.abs(got_out - want_out).max() / max(np.abs(want_out).max(), 1e-6)
        ssm_err = np.abs(got_ssm - want_ssm).max() / max(np.abs(want_ssm).max(), 1e-6)
        assert out_err < tol, f"seq_len={seq_len} out_err={out_err}"
        assert ssm_err < tol, f"seq_len={seq_len} ssm_err={ssm_err}"


def _native_state(engine) -> dict:
    """Allocate persistent GPU state inputs (excluding cache_write_idx and aliased outputs)."""
    state = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
            continue
        if name.startswith(("cache_k_", "cache_v_", "conv_state", "ssm_state")):
            dtype = torch.float16 if engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            state[name] = torch.zeros(
                tuple(engine.get_tensor_shape(name)), dtype=dtype, device="cuda"
            )
    return state


class _NativeKvStepper:
    """Runs a dual-profile native-KV engine using profile 0 for prefill and profile 1 for decode."""

    def __init__(self, engine, profile: int, state: dict) -> None:
        self.engine = engine
        self.context = engine.create_execution_context()
        self.stream = torch.cuda.current_stream().cuda_stream
        assert self.context.set_optimization_profile_async(profile, self.stream)
        self.state = state

    def run(self, tokens: list[int], position: int) -> np.ndarray:
        rows = len(tokens)
        inputs = {
            "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(position, position + rows, dtype=torch.int32, device="cuda"),
            "cache_write_idx": torch.tensor([position], dtype=torch.int32, device="cuda"),
            "kv_len": torch.tensor([position + rows], dtype=torch.int32, device="cuda"),
        }
        for name, tensor in inputs.items():
            if -1 in tuple(self.engine.get_tensor_shape(name)):
                assert self.context.set_input_shape(name, tuple(tensor.shape))
            self.context.set_tensor_address(name, tensor.data_ptr())
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if name in self.state:
                    self.context.set_tensor_address(name, self.state[name].data_ptr())
                continue
            if name.startswith("cache_k_out_") or name.startswith("cache_v_out_"):
                alias_in = name.replace("_out_", "_")
                self.context.set_tensor_address(name, self.state[alias_in].data_ptr())
                continue
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = torch.float16 if self.engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            outputs[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, outputs[name].data_ptr())
        assert self.context.execute_async_v3(self.stream)
        torch.cuda.synchronize()
        for name, value in outputs.items():
            if name.startswith(("present_conv", "present_ssm")):
                target = self.state[
                    name.replace("present_conv", "conv_state").replace("present_ssm", "ssm_state")
                ]
                target.copy_(value.reshape(target.shape))
        return outputs["logits"][-1].float().cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(("precision", "tol"), [("fp32", 5e-3), ("fp16", 3e-2)])
def test_dual_profile_dynamic_gdn_native_kv_matches_single_engine(
    tmp_path: Path, precision: str, tol: float
) -> None:
    """One dual-profile engine (prefill>64 + T=1 decode + native KV) matches single-token stepping."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not native_kernels.gdn_kernels_available():
        pytest.skip("requires TVM-FFI BYOK GDN native library")

    max_cache = 128
    _write_checkpoint(tmp_path, quantized=False)
    # Place full_attention before linear_attention so every prefill token's causal
    # attention output feeds directly into the downstream DeltaNet state and logits.
    from safetensors.torch import load_file, save_file

    swapped = {}
    for key, tensor in load_file(str(tmp_path / "model.safetensors")).items():
        if ".layers.0." in key:
            key = key.replace(".layers.0.", ".layers.1.", 1)
        elif ".layers.1." in key:
            key = key.replace(".layers.1.", ".layers.0.", 1)
        swapped[key] = tensor
    save_file(swapped, str(tmp_path / "model.safetensors"))
    cfg_raw = json.loads((tmp_path / "config.json").read_text())
    cfg_raw["text_config"]["layer_types"] = ["full_attention", "linear_attention"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_raw))

    config = ModelConfig.from_dir(tmp_path)
    instance = model._Qwen35Model()
    weights = instance.load_weights(str(tmp_path), config)

    single = _engine(instance.build_engine(config, weights, max_cache, precision=precision))
    dual = _engine(
        instance.build_engine(
            config,
            weights,
            max_cache,
            precision=precision,
            prefill_rows=96,  # Exceeds legacy PREFILL_MAX_TOKENS=64
            dual_profile=True,
            dynamic_gdn=True,
            native_kv=True,
        )
    )
    assert dual.num_optimization_profiles == 2
    assert [tuple(s) for s in dual.get_tensor_profile_shape("token_id", 0)] == [(1,), (96,), (96,)]
    assert [tuple(s) for s in dual.get_tensor_profile_shape("token_id", 1)] == [(1,), (1,), (1,)]

    prompt = [int((i * 7 + 3) % config.vocab_size) for i in range(75)]
    next_tok = 8

    # Token-by-token reference on legacy single engine.
    want_state = _state(single)
    ref_stepper = _Stepper(single, 0, want_state)
    # _Stepper uses MAX_CACHE=32; run a local loop with max_cache=128.
    def _run_single(step_tok, pos):
        width = max_cache + 1
        mask = torch.full((1, width), MASKED, device="cuda")
        mask[:, :pos] = 0.0
        mask[:, max_cache] = 0.0
        tok = torch.tensor([step_tok], dtype=torch.int32, device="cuda")
        pos_t = torch.tensor([pos], dtype=torch.int32, device="cuda")
        ref_stepper.context.set_tensor_address("token_id", tok.data_ptr())
        ref_stepper.context.set_tensor_address("position_id", pos_t.data_ptr())
        ref_stepper.context.set_tensor_address("attention_mask", mask.data_ptr())
        outs = {}
        for i in range(single.num_io_tensors):
            name = single.get_tensor_name(i)
            if single.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if name in want_state:
                    ref_stepper.context.set_tensor_address(name, want_state[name].data_ptr())
                continue
            dtype = torch.float16 if single.get_tensor_dtype(name) == trt.float16 else torch.float32
            outs[name] = torch.empty(tuple(single.get_tensor_shape(name)), dtype=dtype, device="cuda")
            ref_stepper.context.set_tensor_address(name, outs[name].data_ptr())
        assert ref_stepper.context.execute_async_v3(ref_stepper.stream)
        torch.cuda.synchronize()
        for name, value in outs.items():
            if name.startswith(("present_conv", "present_ssm")):
                target = want_state[
                    name.replace("present_conv", "conv_state").replace("present_ssm", "ssm_state")
                ]
                target.copy_(value.reshape(target.shape))
            elif name.startswith("present_"):
                want_state[name.replace("present_", "cache_")][pos : pos + 1] = value
        return outs["logits"][-1].float().cpu().numpy()

    want_logits = [_run_single(t, i) for i, t in enumerate(prompt)]
    want_logits.append(_run_single(next_tok, len(prompt)))

    # Dual-profile engine: prefill all 75 tokens (> 64!) in ONE Profile-0 launch,
    # then decode on Profile 1.
    got_state = _native_state(dual)
    prefill = _NativeKvStepper(dual, 0, got_state)
    decode = _NativeKvStepper(dual, 1, got_state)
    got_prefill = prefill.run(prompt, 0)
    got_decode = decode.run([next_tok], len(prompt))

    for step_name, got, want in (("prefill", got_prefill, want_logits[-2]), ("decode", got_decode, want_logits[-1])):
        assert np.argmax(got) == np.argmax(want), step_name
        err = np.abs(got - want).max() / max(np.abs(want).max(), 1e-6)
        assert err < tol, f"{step_name} err={err}"

    for name, ref_tensor in want_state.items():
        if name.startswith("cache_"):
            # Reference is [max_cache, Hkv*D]; native KV is [1, Hkv, max_cache, D].
            ref = ref_tensor[: len(prompt) + 1].float().cpu().numpy()
            got = (
                got_state[name][0, :, : len(prompt) + 1, :]
                .permute(1, 0, 2)
                .reshape(len(prompt) + 1, -1)
                .float()
                .cpu()
                .numpy()
            )
        else:
            ref = ref_tensor.float().cpu().numpy()
            got = got_state[name].float().cpu().numpy()
        err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6)
        assert err < tol, f"{name} err={err}"


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_dual_profile_media_matches_single_engine(tmp_path: Path, precision: str) -> None:
    """Dual-profile engine with media_inputs=True matches single-token media in FP32 and FP16."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not native_kernels.gdn_kernels_available():
        pytest.skip("requires TVM-FFI BYOK GDN native library")

    _write_checkpoint(tmp_path, quantized=False)
    document = json.loads((tmp_path / "config.json").read_text())
    document["text_config"]["rope_parameters"].update(mrope_section=[2, 3, 3], mrope_interleaved=True)
    (tmp_path / "config.json").write_text(json.dumps(document))
    config = ModelConfig.from_dir(tmp_path)
    instance = model._Qwen35Model()
    weights = instance.load_weights(str(tmp_path), config)

    single = _engine(
        instance.build_engine(config, weights, 32, precision=precision, media_inputs=True)
    )
    dual = _engine(
        instance.build_engine(
            config,
            weights,
            32,
            precision=precision,
            media_inputs=True,
            prefill_rows=32,
            dual_profile=True,
            dynamic_gdn=True,
            native_kv=False,
        )
    )
    assert dual.num_optimization_profiles == 2

    hidden = config.hidden_size
    visual_dtype = torch.float16 if precision == "fp16" else torch.float32
    features = torch.randn(len(PROMPT), hidden, generator=torch.Generator().manual_seed(1)).to(
        visual_dtype
    )
    image = {2 + i: (2, 2 + i // 3, 2 + i % 3) for i in range(6)}
    positions = [image.get(p, (p - 3, p - 3, p - 3) if p >= 8 else (p, p, p)) for p in range(len(PROMPT))]
    decode_shift = 8 - len(PROMPT)

    def row_inputs(start, rows, offsets_1d):
        offsets, use, visual = [], [], torch.zeros(rows, hidden, dtype=visual_dtype)
        for row in range(rows):
            position = start + row
            if position < len(PROMPT):
                offsets.append([axis - position for axis in positions[position]])
            else:
                offsets.append([decode_shift] * 3)
            use.append([int(position in image)])
            if position in image:
                visual[row] = features[position]
        offsets_t = torch.tensor(offsets, dtype=torch.int32)
        return {
            "visual_embedding": visual,
            "use_visual_embedding": torch.tensor(use, dtype=torch.int32),
            "rotary_position_offsets": offsets_t[0] if offsets_1d else offsets_t,
        }

    want_state = _state(single)
    ref = _Stepper(single, 0, want_state)
    want = [ref.run([tok], pos, row_inputs(pos, 1, True)) for pos, tok in enumerate(PROMPT)]
    want.append(ref.run([NEXT_TOKEN], len(PROMPT), row_inputs(len(PROMPT), 1, True)))

    got_state = _state(dual)
    prefill = _Stepper(dual, 0, got_state)
    decode = _Stepper(dual, 1, got_state)
    got_prefill = prefill.run(PROMPT, 0, row_inputs(0, len(PROMPT), False))
    got_decode = decode.run([NEXT_TOKEN], len(PROMPT), row_inputs(len(PROMPT), 1, False))

    tol = 2e-2 if precision == "fp16" else 5e-3
    for step_name, got, want_v in (("prefill", got_prefill, want[-2]), ("decode", got_decode, want[-1])):
        assert np.argmax(got) == np.argmax(want_v), f"{precision} {step_name}"
        assert np.abs(got - want_v).max() / max(np.abs(want_v).max(), 1e-6) < tol
    for name in sorted(want_state):
        want_arr = want_state[name].float().cpu().numpy()
        got_arr = got_state[name].float().cpu().numpy()
        denom = max(float(np.abs(want_arr).max()), 1e-6)
        assert float(np.abs(got_arr - want_arr).max()) / denom < tol, f"{precision} {name}"


@pytest.mark.gpu
@pytest.mark.trt
def test_dual_profile_nvfp4_matches_single_engine(tmp_path: Path) -> None:
    """Dual-profile + dynamic GDN + native KV works cleanly with NVFP4 quantized projections."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires a GPU with FP4 tensor cores")
    if not native_kernels.gdn_kernels_available():
        pytest.skip("requires TVM-FFI BYOK GDN native library")

    _write_checkpoint(tmp_path, quantized=True)
    config = ModelConfig.from_dir(tmp_path)
    context = _calibrate(tmp_path)
    instance = model._Qwen35Model()
    weights = instance.load_weights(str(tmp_path), config, context)

    single = _engine(instance.build_engine(config, weights, 32, precision="fp16", quant_ctx=context))
    dual = _engine(
        instance.build_engine(
            config,
            weights,
            32,
            precision="fp16",
            quant_ctx=context,
            prefill_rows=32,
            dual_profile=True,
            dynamic_gdn=True,
            native_kv=True,
        )
    )

    want_state = _state(single)
    ref = _Stepper(single, 0, want_state)
    want = [ref.run([tok], pos) for pos, tok in enumerate(PROMPT)]
    want.append(ref.run([NEXT_TOKEN], len(PROMPT)))

    got_state = _native_state(dual)
    prefill = _NativeKvStepper(dual, 0, got_state)
    decode = _NativeKvStepper(dual, 1, got_state)
    got_prefill = prefill.run(PROMPT, 0)
    got_decode = decode.run([NEXT_TOKEN], len(PROMPT))

    for step_name, got, want_v in (("prefill", got_prefill, want[-2]), ("decode", got_decode, want[-1])):
        assert np.argmax(got) == np.argmax(want_v), step_name
        assert np.abs(got - want_v).max() / max(np.abs(want_v).max(), 1e-6) < 3e-2


@pytest.mark.gpu
@pytest.mark.trt
def test_byok_gdn_low_norm_and_fp16_silu_rounding() -> None:
    """Verify sqrt(sum_sq + eps) normalization on tiny vectors and FP16 conv+SiLU rounding."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not native_kernels.gdn_kernels_available():
        pytest.skip("requires TVM-FFI BYOK GDN native library")

    num_heads, num_kv_heads, head_dim, d_conv, max_tokens = 2, 2, 128, 4, 8
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    qk_dim = num_kv_heads * head_dim

    # Case 1 (FP32): tiny-norm key vector (norm=1e-4, eps=1e-6) distinguishes
    # sqrt(sum_sq + eps) (~0.0995) from max(sqrt(sum_sq), eps) (1.0).
    engine_fp32 = _build_standalone_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=max_tokens,
        trt_dtype=trt.float32,
    )
    ctx_fp32 = engine_fp32.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    conv_w_id = torch.zeros((conv_dim, d_conv), dtype=torch.float32)
    conv_w_id[:, -1] = 1.0
    conv_b_zero = torch.zeros((conv_dim,), dtype=torch.float32)
    conv_s_zero = torch.zeros((conv_dim, d_conv), dtype=torch.float32)
    A_t = torch.full((num_heads,), -0.5, dtype=torch.float32)
    dt_t = torch.zeros((num_heads,), dtype=torch.float32)
    norm_w_t = torch.ones((d_inner,), dtype=torch.float32)
    ssm_zero = torch.zeros((num_heads, head_dim, head_dim), dtype=torch.float32)

    for seq_len in (1, 4):
        qkv_t = torch.zeros((seq_len, conv_dim), dtype=torch.float32)
        qkv_t[:, :qk_dim] = 1.0
        # silu(x) ~ x / 2 near 0, so x = 2e-4 / sqrt(head_dim) gives ||k|| ~ 1e-4.
        qkv_t[:, qk_dim : 2 * qk_dim] = 2e-4 / np.sqrt(float(head_dim))
        qkv_t[:, 2 * qk_dim :] = 1.0
        z_t = torch.ones((seq_len, d_inner), dtype=torch.float32)
        a_t = torch.zeros((seq_len, num_heads), dtype=torch.float32)
        b_t = torch.zeros((seq_len, num_heads), dtype=torch.float32)
        want_out, _, want_ssm = _reference_gdn_fp64(
            qkv_t.numpy(),
            z_t.numpy(),
            a_t.numpy(),
            b_t.numpy(),
            conv_s_zero.numpy(),
            conv_w_id.numpy(),
            conv_b_zero.numpy(),
            A_t.numpy(),
            dt_t.numpy(),
            norm_w_t.numpy(),
            ssm_zero.numpy(),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            act_torch_dtype=torch.float32,
        )
        inputs = {
            "qkv": qkv_t.cuda(),
            "z": z_t.cuda(),
            "a_raw": a_t.cuda(),
            "b_raw": b_t.cuda(),
            "conv_state_in": conv_s_zero.cuda(),
            "conv_w": conv_w_id.cuda(),
            "conv_bias": conv_b_zero.cuda(),
            "A": A_t.cuda(),
            "dt_bias": dt_t.cuda(),
            "norm_w": norm_w_t.cuda(),
            "ssm_state_in": ssm_zero.cuda(),
        }
        for name, tensor in inputs.items():
            if -1 in tuple(engine_fp32.get_tensor_shape(name)):
                assert ctx_fp32.set_input_shape(name, tuple(tensor.shape))
            ctx_fp32.set_tensor_address(name, tensor.data_ptr())
        out_t = torch.empty((seq_len, d_inner), dtype=torch.float32, device="cuda")
        conv_out_t = torch.empty((conv_dim, d_conv), dtype=torch.float32, device="cuda")
        ssm_out_t = torch.empty((num_heads, head_dim, head_dim), dtype=torch.float32, device="cuda")
        ctx_fp32.set_tensor_address("out", out_t.data_ptr())
        ctx_fp32.set_tensor_address("present_conv", conv_out_t.data_ptr())
        ctx_fp32.set_tensor_address("present_ssm", ssm_out_t.data_ptr())
        assert ctx_fp32.execute_async_v3(stream)
        torch.cuda.synchronize()
        np.testing.assert_allclose(out_t.cpu().numpy(), want_out, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(ssm_out_t.cpu().numpy(), want_ssm, rtol=1e-3, atol=1e-4)

    # Case 2 (FP16): key pre-activation -21 rounds SiLU(-21) to 0 in FP16, so
    # both T=1 decode and multi-token prefill must produce zero state/output.
    engine_fp16 = _build_standalone_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=max_tokens,
        trt_dtype=trt.float16,
    )
    ctx_fp16 = engine_fp16.create_execution_context()
    for seq_len in (1, 4):
        qkv_h = torch.zeros((seq_len, conv_dim), dtype=torch.float16)
        qkv_h[:, :qk_dim] = 1.0
        qkv_h[:, qk_dim : 2 * qk_dim] = -21.0
        qkv_h[:, 2 * qk_dim :] = 2.0
        z_h = torch.ones((seq_len, d_inner), dtype=torch.float16)
        a_h = torch.zeros((seq_len, num_heads), dtype=torch.float16)
        b_h = torch.zeros((seq_len, num_heads), dtype=torch.float16)
        inputs = {
            "qkv": qkv_h.cuda(),
            "z": z_h.cuda(),
            "a_raw": a_h.cuda(),
            "b_raw": b_h.cuda(),
            "conv_state_in": conv_s_zero.half().cuda(),
            "conv_w": conv_w_id.half().cuda(),
            "conv_bias": conv_b_zero.half().cuda(),
            "A": A_t.cuda(),
            "dt_bias": dt_t.cuda(),
            "norm_w": norm_w_t.cuda(),
            "ssm_state_in": ssm_zero.cuda(),
        }
        for name, tensor in inputs.items():
            if -1 in tuple(engine_fp16.get_tensor_shape(name)):
                assert ctx_fp16.set_input_shape(name, tuple(tensor.shape))
            ctx_fp16.set_tensor_address(name, tensor.data_ptr())
        out_h = torch.empty((seq_len, d_inner), dtype=torch.float16, device="cuda")
        conv_out_h = torch.empty((conv_dim, d_conv), dtype=torch.float16, device="cuda")
        ssm_out_h = torch.empty((num_heads, head_dim, head_dim), dtype=torch.float32, device="cuda")
        ctx_fp16.set_tensor_address("out", out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_conv", conv_out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_ssm", ssm_out_h.data_ptr())
        assert ctx_fp16.execute_async_v3(stream)
        torch.cuda.synchronize()
        assert float(out_h.float().abs().max().item()) == 0.0, f"seq_len={seq_len}"
        assert float(ssm_out_h.abs().max().item()) == 0.0, f"seq_len={seq_len}"

    # Case 3 (FP16): saturated beta (sigmoid(9) rounds to 1.0 in FP16), normalized Q/K
    # rounded in FP16, and tiny recurrent output rounded before RMSNorm match the reference.
    ssm_unit = torch.full((num_heads, head_dim, head_dim), 0.1, dtype=torch.float32)
    for seq_len in (1, 4):
        qkv_h = torch.zeros((seq_len, conv_dim), dtype=torch.float16)
        qkv_h[:, :qk_dim] = 1.0
        qkv_h[:, qk_dim : 2 * qk_dim] = 1.0
        z_h = torch.ones((seq_len, d_inner), dtype=torch.float16)
        a_h = torch.zeros((seq_len, num_heads), dtype=torch.float16)
        b_h = torch.full((seq_len, num_heads), 9.0, dtype=torch.float16)
        want_out, _, want_ssm = _reference_gdn_fp64(
            qkv_h.float().numpy(),
            z_h.float().numpy(),
            a_h.float().numpy(),
            b_h.float().numpy(),
            conv_s_zero.numpy(),
            conv_w_id.numpy(),
            conv_b_zero.numpy(),
            A_t.numpy(),
            dt_t.numpy(),
            norm_w_t.numpy(),
            ssm_unit.numpy(),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            act_torch_dtype=torch.float16,
        )
        inputs = {
            "qkv": qkv_h.cuda(),
            "z": z_h.cuda(),
            "a_raw": a_h.cuda(),
            "b_raw": b_h.cuda(),
            "conv_state_in": conv_s_zero.half().cuda(),
            "conv_w": conv_w_id.half().cuda(),
            "conv_bias": conv_b_zero.half().cuda(),
            "A": A_t.cuda(),
            "dt_bias": dt_t.cuda(),
            "norm_w": norm_w_t.cuda(),
            "ssm_state_in": ssm_unit.cuda(),
        }
        for name, tensor in inputs.items():
            if -1 in tuple(engine_fp16.get_tensor_shape(name)):
                assert ctx_fp16.set_input_shape(name, tuple(tensor.shape))
            ctx_fp16.set_tensor_address(name, tensor.data_ptr())
        out_h = torch.empty((seq_len, d_inner), dtype=torch.float16, device="cuda")
        conv_out_h = torch.empty((conv_dim, d_conv), dtype=torch.float16, device="cuda")
        ssm_out_h = torch.empty((num_heads, head_dim, head_dim), dtype=torch.float32, device="cuda")
        ctx_fp16.set_tensor_address("out", out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_conv", conv_out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_ssm", ssm_out_h.data_ptr())
        assert ctx_fp16.execute_async_v3(stream)
        torch.cuda.synchronize()
        np.testing.assert_allclose(out_h.float().cpu().numpy(), want_out, rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(ssm_out_h.cpu().numpy(), want_ssm, rtol=2e-3, atol=2e-3)

    # Case 4 (FP16): subnormal recurrent output underflows to exact 0.0 when rounded to FP16
    # before RMSNorm (without pre-norm ActT rounding, RMSNorm amplifies 3e-8 to ~1.55e-5).
    ssm_tiny = torch.full((num_heads, head_dim, head_dim), 3.0e-8, dtype=torch.float32)
    A_half = torch.full((num_heads,), -0.5, dtype=torch.float32)
    for seq_len in (1, 4):
        qkv_h = torch.zeros((seq_len, conv_dim), dtype=torch.float16)
        qkv_h[:, :qk_dim] = 1.0
        z_h = torch.ones((seq_len, d_inner), dtype=torch.float16)
        a_h = torch.zeros((seq_len, num_heads), dtype=torch.float16)
        b_h = torch.zeros((seq_len, num_heads), dtype=torch.float16)
        inputs = {
            "qkv": qkv_h.cuda(),
            "z": z_h.cuda(),
            "a_raw": a_h.cuda(),
            "b_raw": b_h.cuda(),
            "conv_state_in": conv_s_zero.half().cuda(),
            "conv_w": conv_w_id.half().cuda(),
            "conv_bias": conv_b_zero.half().cuda(),
            "A": A_half.cuda(),
            "dt_bias": dt_t.cuda(),
            "norm_w": norm_w_t.cuda(),
            "ssm_state_in": ssm_tiny.cuda(),
        }
        for name, tensor in inputs.items():
            if -1 in tuple(engine_fp16.get_tensor_shape(name)):
                assert ctx_fp16.set_input_shape(name, tuple(tensor.shape))
            ctx_fp16.set_tensor_address(name, tensor.data_ptr())
        out_h = torch.empty((seq_len, d_inner), dtype=torch.float16, device="cuda")
        conv_out_h = torch.empty((conv_dim, d_conv), dtype=torch.float16, device="cuda")
        ssm_out_h = torch.empty((num_heads, head_dim, head_dim), dtype=torch.float32, device="cuda")
        ctx_fp16.set_tensor_address("out", out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_conv", conv_out_h.data_ptr())
        ctx_fp16.set_tensor_address("present_ssm", ssm_out_h.data_ptr())
        assert ctx_fp16.execute_async_v3(stream)
        torch.cuda.synchronize()
        assert float(out_h.float().abs().max().item()) == 0.0, f"seq_len={seq_len}"

    # Case 5 (FP16): large initial decay followed by small subsequent decays must not suffer
    # cumulative FP32 prefix subtraction cancellation in chunked prefill.
    head_dim_128 = 128
    conv_dim_128 = (2 * num_kv_heads + num_heads) * head_dim_128
    d_inner_128 = num_heads * head_dim_128
    qk_dim_128 = num_kv_heads * head_dim_128
    engine_128 = _build_standalone_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim_128,
        d_conv=d_conv,
        max_tokens=32,
        trt_dtype=trt.float16,
    )
    ctx_128 = engine_128.create_execution_context()
    qkv_dec = torch.zeros((32, conv_dim_128), dtype=torch.float16)
    qkv_dec[0, qk_dim_128:] = 1.0
    z_dec = torch.ones((32, d_inner_128), dtype=torch.float16)
    a_dec = torch.full((32, num_heads), -12.0, dtype=torch.float16)
    a_dec[0, :] = 128.0
    b_dec = torch.zeros((32, num_heads), dtype=torch.float16)
    conv_w_128 = torch.zeros((conv_dim_128, d_conv), dtype=torch.float32)
    conv_w_128[:, d_conv - 1] = 1.0
    conv_s_128 = torch.zeros((conv_dim_128, d_conv), dtype=torch.float32)
    conv_b_128 = torch.zeros((conv_dim_128,), dtype=torch.float32)
    A_128 = torch.full((num_heads,), -128.0, dtype=torch.float32)
    norm_128 = torch.ones((d_inner_128,), dtype=torch.float32)
    ssm_128 = torch.zeros((num_heads, head_dim_128, head_dim_128), dtype=torch.float32)
    _, _, want_ssm_128 = _reference_gdn_fp64(
        qkv_dec.float().numpy(),
        z_dec.float().numpy(),
        a_dec.float().numpy(),
        b_dec.float().numpy(),
        conv_s_128.numpy(),
        conv_w_128.numpy(),
        conv_b_128.numpy(),
        A_128.numpy(),
        dt_t.numpy(),
        norm_128.numpy(),
        ssm_128.numpy(),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim_128,
        act_torch_dtype=torch.float16,
    )
    inputs_128 = {
        "qkv": qkv_dec.cuda(),
        "z": z_dec.cuda(),
        "a_raw": a_dec.cuda(),
        "b_raw": b_dec.cuda(),
        "conv_state_in": conv_s_128.half().cuda(),
        "conv_w": conv_w_128.half().cuda(),
        "conv_bias": conv_b_128.half().cuda(),
        "A": A_128.cuda(),
        "dt_bias": dt_t.cuda(),
        "norm_w": norm_128.cuda(),
        "ssm_state_in": ssm_128.cuda(),
    }
    for name, tensor in inputs_128.items():
        if -1 in tuple(engine_128.get_tensor_shape(name)):
            assert ctx_128.set_input_shape(name, tuple(tensor.shape))
        ctx_128.set_tensor_address(name, tensor.data_ptr())
    out_128 = torch.empty((32, d_inner_128), dtype=torch.float16, device="cuda")
    conv_out_128 = torch.empty((conv_dim_128, d_conv), dtype=torch.float16, device="cuda")
    ssm_out_128 = torch.empty((num_heads, head_dim_128, head_dim_128), dtype=torch.float32, device="cuda")
    ctx_128.set_tensor_address("out", out_128.data_ptr())
    ctx_128.set_tensor_address("present_conv", conv_out_128.data_ptr())
    ctx_128.set_tensor_address("present_ssm", ssm_out_128.data_ptr())
    assert ctx_128.execute_async_v3(stream)
    torch.cuda.synchronize()
    np.testing.assert_allclose(ssm_out_128.cpu().numpy(), want_ssm_128, rtol=1e-3, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.trt
def test_native_l2_norm_matches_byok_low_norm_formula() -> None:
    """Native TRT fallback add_l2_norm matches CUDA BYOK sqrt(sum_sq + eps) on tiny-norm vectors."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from .. import graph_ops

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x_in = network.add_input("x", trt.float32, (2, 16))
    y_out = graph_ops.add_l2_norm(network, x_in, 1, eps=1e-6, dtype=np.float32)
    y_out.name = "y"
    network.mark_output(y_out)
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, cfg)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()

    # ||x|| = 1e-4, eps = 1e-6: sqrt(sum_sq + eps) gives ||y|| ~ 0.0995 (vs 1.0 for max(norm, eps)).
    x = torch.full((2, 16), 1e-4 / np.sqrt(16.0), dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    ctx.set_tensor_address("x", x.data_ptr())
    ctx.set_tensor_address("y", y.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = x.cpu().numpy() / np.sqrt((x.cpu().numpy() ** 2).sum(axis=-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(y.cpu().numpy(), expected, rtol=1e-4, atol=1e-5)


def test_byok_discovery_searches_cli_install_prefix(tmp_path: Path, monkeypatch) -> None:
    """Installing trtmc under <prefix>/bin discovers DSOs under <prefix>/lib."""
    prefix = tmp_path / "opt_trtmc"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "lib").mkdir(parents=True)
    cli = prefix / "bin" / "trtmc"
    cli.write_text("#!/bin/sh\n", encoding="utf-8")
    cli.chmod(0o755)
    family = prefix / "lib" / "libtrtmc_model_qwen3_5.so"
    bridge = prefix / "lib" / "libtrtmc_byok_tvm_ffi.so"
    family.write_bytes(b"")
    bridge.write_bytes(b"")

    monkeypatch.setattr(native_kernels, "cmake_prefixes", lambda: [])
    monkeypatch.setattr(native_kernels.byok, "__file__", str(tmp_path / "pkg" / "byok.py"))
    monkeypatch.setattr(native_kernels.shutil, "which", lambda name: str(cli) if name == "trtmc" else None)
    found_family, found_bridge = native_kernels._resolve_libraries()
    assert found_family == family.absolute()
    assert found_bridge == bridge.absolute()


def test_broken_provisioned_byok_bridge_raises_instead_of_falling_back(
    tmp_path: Path, monkeypatch
) -> None:
    """When family advertises BYOK support and a bridge is present, broken bridge fails loudly."""
    from types import SimpleNamespace

    family = tmp_path / "libtrtmc_model_qwen3_5.so"
    bridge = tmp_path / "libtrtmc_byok_tvm_ffi.so"
    family.write_bytes(b"")
    bridge.write_bytes(b"not-an-elf")

    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(native_kernels, "_resolve_libraries", lambda: (family, bridge))
    monkeypatch.setattr(
        native_kernels.ctypes,
        "CDLL",
        lambda path, mode=None: SimpleNamespace(
            trtmc_qwen3_5_has_gdn_kernels=lambda: 1,
            trtmc_qwen3_5_initialize_gdn_kernels=lambda: None,
            trtmc_qwen3_5_gdn_workspace_bytes=object(),
            __tvm_ffi_qwen3_5_gdn_forward=object(),
        )
        if Path(path) == family
        else SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="trtmc_load_byok_kernel"):
        native_kernels.gdn_kernels_available()
    native_kernels._libraries.cache_clear()

