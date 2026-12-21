# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT precision regression tests and synthetic tiny end-to-end parity tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import ml_dtypes
import numpy as np
from PIL import Image
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt_network(build_fn, feeds: dict[str, np.ndarray]):
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    outputs = build_fn(network)
    for name, tensor in outputs.items():
        tensor.name = name
        network.mark_output(tensor)
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, cfg)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    torch_map = {
        trt.float32: torch.float32,
        trt.bfloat16: torch.bfloat16,
        trt.int32: torch.int32,
    }
    device_bufs: dict[str, torch.Tensor] = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = engine.get_tensor_dtype(name)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = feeds[name]
            if dtype == trt.bfloat16:
                t = torch.from_numpy(np.ascontiguousarray(arr).view(np.int16).copy()).view(torch.bfloat16).cuda()
            else:
                t = torch.from_numpy(np.ascontiguousarray(arr).copy()).cuda()
            context.set_input_shape(name, tuple(arr.shape))
        else:
            shape = tuple(context.get_tensor_shape(name))
            t = torch.empty(shape, dtype=torch_map[dtype], device="cuda")
        device_bufs[name] = t
        context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    result = {}
    for name in outputs:
        t = device_bufs[name].cpu()
        if t.dtype == torch.bfloat16:
            result[name] = t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
        else:
            result[name] = t.numpy()
    return result


@covers_variant(precision="bf16")
def test_bf16_norm_overflow_guards():
    """Large BF16 values (~8e18) overflow naive FP32 squaring (x^2 > 3.4e38); our power-of-two guard stays finite."""
    import tensorrt as trt

    from families.qwen4_moe.trt_ops import TrtGraph

    x_large = np.full((2, 16), 8e18, dtype=np.float32).astype(ml_dtypes.bfloat16)
    gamma = np.zeros((1, 16), dtype=np.float32)
    beta = np.zeros((16,), dtype=np.float32)

    def _build(network):
        g = TrtGraph(network)
        inp = network.add_input("x", trt.bfloat16, (2, 16))
        rms = g.rms_norm_zero_centered(inp, gamma, 1e-6, axis=1, out_dtype=trt.float32)
        l2 = g.l2_norm_fp32(inp, 16, eps=1e-6)
        ln = g.layer_norm(inp, np.ones((16,), dtype=np.float32), beta, eps=1e-6, out_dtype=trt.float32)
        return {"rms": rms, "l2": l2, "ln": ln}

    out = _run_trt_network(_build, {"x": x_large})
    assert np.isfinite(out["rms"]).all()
    assert np.allclose(out["rms"], 1.0, atol=1e-2)
    assert np.isfinite(out["l2"]).all()
    assert np.allclose(out["l2"], 16**-0.5, atol=1e-2)
    assert np.isfinite(out["ln"]).all()
    assert np.allclose(out["ln"], 0.0, atol=1e-4)


@covers_variant(precision="bf16")
def test_stable_softplus_large_positive_a():
    """Large positive linear-attention gate a=100 overflows naive log(1 + exp(a)); stable form stays exact."""
    import tensorrt as trt

    from families.qwen4_moe.delta_attention import compute_deltanet_decay
    from families.qwen4_moe.ple import combine_ple_residual
    from families.qwen4_moe.trt_ops import TrtGraph
    from families.qwen4_moe.vision import apply_vision_gelu

    # Drive the production compute_deltanet_decay helper with:
    # - head 0: extreme A_log=+100 paired with a=-100 (unclamped exp(A_log)=inf -> 0*-inf=NaN)
    # - head 1: large positive a=+100 with A_log=-5 (stable decay ~0.51; naive softplus overflows to inf -> decay=0)
    # - head 2: a=0, A_log=0 -> decay=0.5
    # - head 3: a=2.5, A_log=2.0 -> reference FP64 formula
    a_log_extreme = np.array([100.0, -5.0, 0.0, 2.0], dtype=np.float32)

    def _build_decay(network):
        g = TrtGraph(network)
        a = network.add_input("a", trt.float32, (1, 4))
        return {"decay": compute_deltanet_decay(g, a, a_log_extreme, 4)}

    a_in = np.array([[-100.0, 100.0, 0.0, 2.5]], dtype=np.float32)
    decay_out = _run_trt_network(_build_decay, {"a": a_in})["decay"]
    assert np.isfinite(decay_out).all()
    assert decay_out[0, 0] == pytest.approx(1.0, abs=1e-6)
    expected_h1 = float(np.exp(-np.exp(-5.0) * 100.0))
    assert decay_out[0, 1] == pytest.approx(expected_h1, abs=1e-4)
    assert decay_out[0, 2] == pytest.approx(0.5, abs=1e-5)
    assert decay_out[0, 3] == pytest.approx(
        float(np.exp(-np.exp(2.0) * np.log1p(np.exp(2.5)))), abs=1e-6
    )

    # Drive the production PLE residual helper (combine_ple_residual) and vision GELU helper
    # (apply_vision_gelu) with inputs that expose premature BF16 rounding:
    # h=-1, s=1/512, c=1 cancels to 0 if h+s is cast to BF16 early, but preserves 1/512 in FP32.
    def _build_fp32_sum(network):
        g = TrtGraph(network)
        h = network.add_input("h", trt.bfloat16, (1, 2))
        s = network.add_input("s", trt.bfloat16, (1, 2))
        c = network.add_input("c", trt.bfloat16, (1, 2))
        out = combine_ple_residual(g, h, s, c)
        x = network.add_input("x", trt.float32, (1, 2))
        gelu_out = apply_vision_gelu(g, x, approximate=False)
        return {"ple_sum": out, "gelu": gelu_out}

    # Use h=-1, s=1/512, c=1 (and h=1, s=1/1024, c=-1): premature BF16 rounding of (h + s) rounds
    # to -1 / +1 and then cancels to 0 after + c, whereas FP32 accumulation preserves 1/512 and 1/1024.
    prec = _run_trt_network(
        _build_fp32_sum,
        {
            "h": np.array([[-1.0, 1.0]], dtype=ml_dtypes.bfloat16),
            "s": np.array([[1.0 / 512.0, 1.0 / 1024.0]], dtype=ml_dtypes.bfloat16),
            "c": np.array([[1.0, -1.0]], dtype=ml_dtypes.bfloat16),
            "x": np.array([[1.0 + 1.0 / 512.0, 1.0]], dtype=np.float32),
        },
    )
    assert float(prec["ple_sum"][0, 0]) == pytest.approx(1.0 / 512.0, abs=1e-6)
    assert float(prec["ple_sum"][0, 1]) == pytest.approx(1.0 / 1024.0, abs=1e-6)
    assert float(prec["gelu"][0, 0]) == pytest.approx(0.84375, abs=1e-5)


@covers_variant(precision="bf16")
def test_tiny_qwen4_moe_end_to_end_and_qsa_budget_negative_control(tmp_path):
    """Build tiny Qwen4-MoE bundles and verify exact token parity vs PyTorch reference across tasks + QSA budget."""
    import torch

    from families.qwen4_moe.tests.pytorch_reference import (
        Qwen4MoeReference,
        preprocess_frames_reference,
    )
    from families.qwen4_moe.tests.synthetic_checkpoint import create_tiny_qwen4_moe_checkpoint

    runtime_root = os.environ.get("TRTMC_RUNTIME_ROOT")
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime_root)
    if not runtime_root or not build_dir:
        pytest.skip("Set TRTMC_RUNTIME_ROOT and TRTMC_NATIVE_BUILD_DIR for native runtime parity test")
    runner = Path(build_dir) / "qwen4_moe_sdk_runner"
    assert runner.is_file(), f"Build qwen4_moe_sdk_runner first: {runner}"

    # Budget=8 tokens (2 compressed blocks of 4) with capacity=64 exercises the QSA top-k block selection path!
    ckpt = create_tiny_qwen4_moe_checkpoint(tmp_path / "ckpt", indexer_budget=8, indexer_compress_ratio=4)
    bundle = tmp_path / "tiny_images.bundle"
    build(
        BuildRequest(
            model_dir=ckpt,
            output_path=bundle,
            family="qwen4_moe",
            task="images_text_to_text",
            backend="trt",
            precision="bf16",
            max_sequence_length=128,
        )
    )

    # Create a deterministic 32x32 RGB image.
    img_arr = np.zeros((32, 32, 3), dtype=np.uint8)
    img_arr[:16, :16, 0] = 220
    img_arr[16:, 16:, 2] = 200
    raw_img = tmp_path / "img.rgb"
    raw_img.write_bytes(img_arr.tobytes())

    req_path = tmp_path / "req.json"
    out_path = tmp_path / "out.json"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{runtime_root}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"

    # 1. Text continuation (with QSA sparse top-k active over >8 tokens).
    import re

    def _parse_timing_launches(stderr: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for match in re.finditer(
            r'\[trtmc\.engine_timing\] label="([^"]+)" execute_ms=[0-9.]+ launches=(\d+)',
            stderr,
        ):
            counts[match.group(1)] = counts.get(match.group(1), 0) + int(match.group(2))
        return counts

    prompt = "hello hello hello hello"
    prefill_out = tmp_path / "prefill_only.json"
    req_path.write_text(
        json.dumps({"mode": "text", "prompt": prompt, "max_new_tokens": 1, "use_chat_template": False}),
        encoding="utf-8",
    )
    res_prefill = subprocess.run(
        [str(runner), str(bundle), runtime_root, str(req_path), str(prefill_out)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert res_prefill.returncode == 0, res_prefill.stderr
    prefill_launches = _parse_timing_launches(res_prefill.stderr)
    for stage in ("embed", "layer.0", "combine"):
        assert prefill_launches.get(f"{stage}.decode", 0) == 0, res_prefill.stderr

    req_path.write_text(
        json.dumps({"mode": "text", "prompt": prompt, "max_new_tokens": 6, "use_chat_template": False}),
        encoding="utf-8",
    )
    res = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(out_path)],
                         capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, res.stderr
    native_text = json.loads(out_path.read_text(encoding="utf-8"))
    decode_steps = len(native_text["token_ids"]) - 1
    assert decode_steps > 0, native_text
    timing_launches = _parse_timing_launches(res.stderr)
    assert timing_launches.get("embed.prefill") == 1, res.stderr
    assert timing_launches.get("embed.decode") == decode_steps, res.stderr
    assert timing_launches.get("layer.0.prefill") == 1, res.stderr
    assert timing_launches.get("layer.0.decode") == decode_steps, res.stderr
    assert timing_launches.get("combine.prefill") == 4, res.stderr
    assert timing_launches.get("combine.decode") == decode_steps * 4, res.stderr
    assert (
        timing_launches.get("expert.decode", 0) - prefill_launches.get("expert.decode", 0)
        == decode_steps * 4 * 2
    ), res.stderr
    assert timing_launches.get("layer.3") == 1 + decode_steps, res.stderr
    assert "layer.3.decode" not in timing_launches, res.stderr

    # Tokenize "hello hello hello hello" -> [259, 32, 259, 32, 259, 32, 259] (exact BPE for tiny vocab)
    from tokenizers import Tokenizer as HfTokenizer

    tok = HfTokenizer.from_file(str(ckpt / "tokenizer-compat" / "tokenizer.json"))
    text_ids = tok.encode(prompt, add_special_tokens=False).ids
    text_pos = [(i, i, i) for i in range(len(text_ids))]
    with Qwen4MoeReference(ckpt, device="cuda" if torch.cuda.is_available() else "cpu") as ref:
        ref_text_ids = ref.greedy_generate(
            text_ids, text_pos, len(text_ids), max_new_tokens=6, sample_vocab_size=tok.get_vocab_size()
        )
        # Negative control: verify QSA indexer_budget=4 changes logits relative to budget=8 on >8 tokens.
        long_ids = text_ids * 2  # 14 tokens > budget 8
        long_pos = [(i, i, i) for i in range(len(long_ids))]
        logits_b8 = ref.forward_full(long_ids, long_pos)[-1]
        orig_cfg = ref.cfg
        from dataclasses import replace

        ref.cfg = replace(orig_cfg, text=replace(orig_cfg.text, indexer_budget=4))
        logits_b4 = ref.forward_full(long_ids, long_pos)[-1]
        ref.cfg = orig_cfg
        assert float((logits_b8 - logits_b4).abs().max().item()) > 1e-4
    assert native_text["token_ids"] == ref_text_ids

    # 1b. Token-ID prefix + omitted max_new_tokens default budget must succeed and match text prefix.
    tok_out = tmp_path / "tok_out.json"
    req_path.write_text(
        json.dumps({"mode": "text", "token_ids": text_ids, "max_new_tokens": 6, "use_chat_template": False}),
        encoding="utf-8",
    )
    res_tok = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(tok_out)],
                             capture_output=True, text=True, env=env, check=False)
    assert res_tok.returncode == 0, res_tok.stderr
    assert json.loads(tok_out.read_text(encoding="utf-8"))["token_ids"] == ref_text_ids

    # Omitted max_new_tokens on a 128-capacity bundle must clamp default budget to remaining capacity.
    default_out = tmp_path / "default_out.json"
    long_tok_prefix = text_ids * 17
    remaining_cap = 128 - len(long_tok_prefix)
    req_path.write_text(
        json.dumps({"mode": "text", "token_ids": long_tok_prefix, "use_chat_template": False}),
        encoding="utf-8",
    )
    res_def = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(default_out)],
                             capture_output=True, text=True, env=env, check=False)
    assert res_def.returncode == 0, res_def.stderr
    def_ids = json.loads(default_out.read_text(encoding="utf-8"))["token_ids"]
    eos_set_tiny = {260, 262}
    assert 1 <= len(def_ids) <= remaining_cap
    assert all(tid not in eos_set_tiny for tid in def_ids[:-1])
    assert len(def_ids) == remaining_cap or def_ids[-1] in eos_set_tiny

    # Token-ID prefix containing media pad IDs (265/266) must be treated as ordinary text and match reference.
    pad_tok_out = tmp_path / "pad_tok_out.json"
    pad_prefix = [259, 265, 266]
    req_path.write_text(
        json.dumps({"mode": "text", "token_ids": pad_prefix, "max_new_tokens": 2, "use_chat_template": False}),
        encoding="utf-8",
    )
    res_pad = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(pad_tok_out)],
                             capture_output=True, text=True, env=env, check=False)
    assert res_pad.returncode == 0, res_pad.stderr
    with Qwen4MoeReference(ckpt, device="cuda" if torch.cuda.is_available() else "cpu") as ref:
        ref_pad_ids = ref.greedy_generate(
            pad_prefix, [(0, 0, 0), (1, 1, 1), (2, 2, 2)], 3, max_new_tokens=2, sample_vocab_size=tok.get_vocab_size()
        )
    assert json.loads(pad_tok_out.read_text(encoding="utf-8"))["token_ids"] == ref_pad_ids

    # 2. Negative control: sampling error (top_p=0) rejected before running inference.
    bad_out = tmp_path / "bad_out.json"
    req_path.write_text(
        json.dumps({"mode": "text", "prompt": prompt, "max_new_tokens": 4, "top_p": 0.0}),
        encoding="utf-8",
    )
    bad = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(bad_out)],
                         capture_output=True, text=True, env=env, check=False)
    assert bad.returncode == 1
    assert not bad_out.exists()

    # 3. Multimodal images_text_to_text end-to-end vs PyTorch reference (explicit non-thinking mode).
    img_out = tmp_path / "img_out.json"
    req_path.write_text(
        json.dumps({
            "mode": "images",
            "prompt": "hello",
            "max_new_tokens": 6,
            "enable_thinking": False,
            "files": [{"path": str(raw_img), "height": 32, "width": 32}],
        }),
        encoding="utf-8",
    )
    res_img = subprocess.run([str(runner), str(bundle), runtime_root, str(req_path), str(img_out)],
                             capture_output=True, text=True, env=env, check=False)
    assert res_img.returncode == 0, res_img.stderr
    native_img = json.loads(img_out.read_text(encoding="utf-8"))

    # Build exact Qwen4 chat prompt IDs matching C++ encode_chat_messages (effort=off).
    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    prompt_ids = (
        [261] + _enc("system\n") + _enc("Reasoning effort is set to off.") + [262] + _enc("\n")
        + [261] + _enc("user\n") + [263, 265, 265, 265, 265, 264] + _enc("hello") + [262] + _enc("\n")
        + [261] + _enc("assistant\n") + [267, 268]
    )
    # Build M-RoPE positions for the 2x2 merged image tokens (grid 4x4, merge 2).
    mm_pos: list[tuple[int, int, int]] = []
    media_mask: list[int] = []
    cur = 0
    i = 0
    while i < len(prompt_ids):
        if prompt_ids[i] == 265:
            for y in range(2):
                for x in range(2):
                    mm_pos.append((cur, cur + y, cur + x))
                    media_mask.append(1)
            cur += 2
            i += 4
        else:
            mm_pos.append((cur, cur, cur))
            media_mask.append(0)
            cur += 1
            i += 1

    with Qwen4MoeReference(ckpt, device="cuda" if torch.cuda.is_available() else "cpu") as ref:
        patches, grid = preprocess_frames_reference([img_arr], ref.cfg, video=False)
        vis_feats = ref.encode_visual(patches, grid)
        ref_img_ids = ref.greedy_generate(
            prompt_ids,
            mm_pos,
            cur,
            max_new_tokens=6,
            media_mask=media_mask,
            media_features=vis_feats,
            sample_vocab_size=tok.get_vocab_size(),
        )
    assert native_img["token_ids"] == ref_img_ids

    # 4. Video task bundle build + execution check.
    vid_bundle = tmp_path / "tiny_video.bundle"
    build(
        BuildRequest(
            model_dir=ckpt,
            output_path=vid_bundle,
            family="qwen4_moe",
            task="video_text_to_text",
            backend="trt",
            precision="bf16",
            max_sequence_length=128,
        )
    )
    vid_out = tmp_path / "vid_out.json"
    req_path.write_text(
        json.dumps({
            "mode": "video",
            "prompt": "hello",
            "max_new_tokens": 4,
            "enable_thinking": False,
            "files": [
                {"path": str(raw_img), "height": 32, "width": 32},
                {"path": str(raw_img), "height": 32, "width": 32},
            ],
            "timestamps": [0.0, 1.0],
        }),
        encoding="utf-8",
    )
    res_vid = subprocess.run([str(runner), str(vid_bundle), runtime_root, str(req_path), str(vid_out)],
                             capture_output=True, text=True, env=env, check=False)
    assert res_vid.returncode == 0, res_vid.stderr
    native_vid = json.loads(vid_out.read_text(encoding="utf-8"))
    vid_prompt_ids = (
        [261] + _enc("system\n") + _enc("Reasoning effort is set to off.") + [262] + _enc("\n")
        + [261] + _enc("user\n")
        + [263] + _enc("<0.5 seconds>") + [263, 266, 266, 266, 266, 264] + [264]
        + _enc("hello") + [262] + _enc("\n")
        + [261] + _enc("assistant\n") + [267, 268]
    )
    vid_pos: list[tuple[int, int, int]] = []
    vid_mask: list[int] = []
    vcur = 0
    vi = 0
    while vi < len(vid_prompt_ids):
        if vid_prompt_ids[vi] == 266:
            for y in range(2):
                for x in range(2):
                    vid_pos.append((vcur, vcur + y, vcur + x))
                    vid_mask.append(1)
            vcur += 2
            vi += 4
        else:
            vid_pos.append((vcur, vcur, vcur))
            vid_mask.append(0)
            vcur += 1
            vi += 1
    with Qwen4MoeReference(ckpt, device="cuda" if torch.cuda.is_available() else "cpu") as ref:
        v_patches, v_grid = preprocess_frames_reference([img_arr, img_arr], ref.cfg, video=True)
        v_feats = ref.encode_visual(v_patches, v_grid)
        ref_vid_ids = ref.greedy_generate(
            vid_prompt_ids,
            vid_pos,
            vcur,
            max_new_tokens=4,
            media_mask=vid_mask,
            media_features=v_feats,
            sample_vocab_size=tok.get_vocab_size(),
        )
        # Verify step-0 exact argmax, valid stop/budget length, and every native video token within 0.02 of reference max logit.
        vid_ids = native_vid["token_ids"]
        eos_set = set(ref.cfg.eos_token_ids)
        assert 1 <= len(vid_ids) <= 4
        assert all(tid not in eos_set for tid in vid_ids[:-1])
        assert len(vid_ids) == 4 or vid_ids[-1] in eos_set
        assert vid_ids[0] == ref_vid_ids[0]
        tf_ids = list(vid_prompt_ids) + vid_ids[:-1]
        tf_pos = list(vid_pos) + [(vcur + s, vcur + s, vcur + s) for s in range(len(vid_ids) - 1)]
        tf_mask = list(vid_mask) + [0] * (len(vid_ids) - 1)
        tf_logits = ref.forward_full(tf_ids, tf_pos, tf_mask, v_feats)[:, : tok.get_vocab_size()]
        for step_idx, chosen in enumerate(vid_ids):
            row = tf_logits[len(vid_prompt_ids) - 1 + step_idx]
            gap = float(row.max().item() - row[chosen].item())
            assert gap <= 0.02, f"video step {step_idx}: chosen {chosen} gap {gap:.5f} > 0.02"

    # Ensure PIL image save/open path works without warnings.
    img_png = tmp_path / "check.png"
    Image.fromarray(img_arr).save(img_png)
    assert img_png.is_file()
