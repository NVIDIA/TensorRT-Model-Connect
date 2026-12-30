# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit, builder contract, synthetic TRT parity, and SDK tests for Dory2.0."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from families.dory2.checkpoint import load_weights
from families.dory2.config import Dory2Config, read_eos_token_ids, read_json
from families.dory2.tests.synthetic import make_synthetic_checkpoint, make_synthetic_tokenizer_json
from families.dory2.tokenizer import validated_tokenizer


def _runtime_root() -> Path | None:
    for key in ("TRTMC_RUNTIME_ROOT", "TRTMC_NATIVE_BUILD_DIR"):
        if value := os.environ.get(key):
            path = Path(value)
            if (path / "libtrtmc_model_dory2.so").is_file():
                return path
    repo_build = Path(__file__).resolve().parents[3] / "build"
    if (repo_build / "libtrtmc_model_dory2.so").is_file():
        return repo_build
    return None


def _build_dir(runtime_root: Path) -> Path:
    candidates: list[Path] = []
    if value := os.environ.get("TRTMC_NATIVE_BUILD_DIR"):
        candidates.append(Path(value))
    if value := os.environ.get("TRTMC_BINARY"):
        candidates.append(Path(value).parent)
    candidates.append(runtime_root)
    candidates.append(Path(__file__).resolve().parents[3] / "build")
    for path in candidates:
        if (path / "test_dory2_sdk_cpp").is_file() and (path / "test_dory2_sdk_c").is_file():
            return path
    return runtime_root


def _run_json(cmd: list[str]) -> dict:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, f"Command failed: {cmd}\nstderr:\n{res.stderr}"
    return json.loads(res.stdout)


def _read_bundle_sections(bundle_path: Path) -> dict[str, bytes]:
    from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC

    with bundle_path.open("rb") as fh:
        assert fh.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        (header_size,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_size).decode("utf-8"))
        data_start = len(BUNDLE_MAGIC) + 8 + header_size
        out: dict[str, bytes] = {}
        for name, entry in header["sections"].items():
            fh.seek(data_start + int(entry["offset"]))
            out[name] = fh.read(int(entry["length"]))
        return out


def _run_trt_stage_logits(
    sections: dict[str, bytes],
    prompt_ids: list[int],
    num_loops: int,
    decode_steps: int,
    forced_tokens: list[int] | None = None,
) -> tuple[list[object], dict[str, object]]:
    """Logits after the prompt and after each decode step, run like the native runtime.

    Each decode step feeds the greedy token, or ``forced_tokens[step]`` when given.
    """
    import tensorrt as trt
    import torch

    from families.dory2.native_kernels import ensure_gdp_kernels

    ensure_gdp_kernels()
    meta = json.loads(sections["runtime.json"].decode("utf-8"))
    max_chunk = int(meta["max_prefill_chunk"])
    max_len = int(meta["max_cache_length"])
    h = int(meta["hidden_size"])
    layer_types: list[str] = meta["layer_types"]
    n_in = int(meta["n_input_layers"])
    n_rec = int(meta["n_recurrent_layers"])
    kv_heads = int(meta["num_key_value_heads"])
    head_dim = int(meta["head_dim"])
    conv_shape = tuple(int(x) for x in meta["conv_shape"])
    state_shape = tuple(int(x) for x in meta["state_shape"])
    vocab_size = int(meta["vocab_size"])

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {
        name: runtime.deserialize_cuda_engine(sections[f"{name}.plan"])
        for name in ("input", "recurrent", "output")
    }
    contexts = {
        (name, prof): engines[name].create_execution_context()
        for name in engines
        for prof in (0, 1)
    }
    stream = torch.cuda.Stream()

    def alloc_stage(begin: int, end: int) -> dict[str, torch.Tensor]:
        bufs: dict[str, torch.Tensor] = {}
        for i in range(begin, end):
            if layer_types[i] == "full_attention":
                bufs[f"cache_k_{i}"] = torch.zeros(
                    (1, kv_heads, max_len, head_dim), dtype=torch.bfloat16, device="cuda"
                )
                bufs[f"cache_v_{i}"] = torch.zeros(
                    (1, kv_heads, max_len, head_dim), dtype=torch.bfloat16, device="cuda"
                )
                bufs[f"cache_k_out_{i}"] = bufs[f"cache_k_{i}"]
                bufs[f"cache_v_out_{i}"] = bufs[f"cache_v_{i}"]
            elif layer_types[i] == "linear_attention":
                bufs[f"cache_conv_{i}"] = torch.zeros(
                    conv_shape, dtype=torch.bfloat16, device="cuda"
                )
                bufs[f"present_conv_{i}"] = torch.zeros_like(bufs[f"cache_conv_{i}"])
                bufs[f"cache_state_{i}"] = torch.zeros(
                    state_shape, dtype=torch.float32, device="cuda"
                )
                bufs[f"present_state_{i}"] = torch.zeros_like(bufs[f"cache_state_{i}"])
        return bufs

    def swap_gdp(bufs: dict[str, torch.Tensor], begin: int, end: int) -> None:
        for i in range(begin, end):
            if layer_types[i] == "linear_attention":
                bufs[f"cache_conv_{i}"], bufs[f"present_conv_{i}"] = (
                    bufs[f"present_conv_{i}"],
                    bufs[f"cache_conv_{i}"],
                )
                bufs[f"cache_state_{i}"], bufs[f"present_state_{i}"] = (
                    bufs[f"present_state_{i}"],
                    bufs[f"cache_state_{i}"],
                )

    def run_ctx(
        stage: str, prof: int, tensors: dict[str, torch.Tensor]
    ) -> None:
        eng = engines[stage]
        ctx = contexts[(stage, prof)]
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            t = tensors[name]
            if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                assert ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, int(t.data_ptr()))
        assert ctx.execute_async_v3(stream.cuda_stream)

    step_logits: list[object] = []
    pos = 0
    with torch.cuda.stream(stream):
        for (_, prof), ctx in contexts.items():
            ctx.set_optimization_profile_async(prof, stream.cuda_stream)

        in_bufs = alloc_stage(0, n_in)
        rec_bufs = [alloc_stage(n_in, n_in + n_rec) for _ in range(num_loops)]
        out_bufs = alloc_stage(n_in + n_rec, len(layer_types))
        input_h = torch.empty((max_chunk, h), dtype=torch.bfloat16, device="cuda")
        states = [
            torch.empty((max_chunk, h), dtype=torch.bfloat16, device="cuda"),
            torch.empty((max_chunk, h), dtype=torch.bfloat16, device="cuda"),
        ]
        logits_buf = torch.empty((1, vocab_size), dtype=torch.float32, device="cuda")

        def step(toks: list[int]) -> torch.Tensor:
            nonlocal pos
            count = len(toks)
            prof = 1 if count == 1 else 0
            tok_t = torch.tensor(toks, dtype=torch.int32, device="cuda")
            w_idx = torch.tensor([pos], dtype=torch.int32, device="cuda")
            k_len = torch.tensor([pos + count], dtype=torch.int32, device="cuda")

            in_io = dict(in_bufs)
            in_io.update(
                token_id=tok_t,
                cache_write_idx=w_idx,
                kv_len=k_len,
                input_h=input_h[:count],
            )
            run_ctx("input", prof, in_io)
            swap_gdp(in_bufs, 0, n_in)
            states[0][:count].copy_(input_h[:count])

            cur = 0
            for loop in range(num_loops):
                nxt = 1 - cur
                cond_row = torch.tensor(
                    [num_loops * (num_loops - 1) // 2 + loop], dtype=torch.int32, device="cuda"
                )
                reentry = torch.tensor([1 if loop > 0 else 0], dtype=torch.int32, device="cuda")
                rec_io = dict(rec_bufs[loop])
                rec_io.update(
                    input_h=input_h[:count],
                    state=states[cur][:count],
                    new_state=states[nxt][:count],
                    cond_row=cond_row,
                    is_reentry=reentry,
                    cache_write_idx=w_idx,
                    kv_len=k_len,
                )
                run_ctx("recurrent", prof, rec_io)
                swap_gdp(rec_bufs[loop], n_in, n_in + n_rec)
                cur = nxt

            out_cond = torch.tensor([num_loops - 1], dtype=torch.int32, device="cuda")
            out_io = dict(out_bufs)
            out_io.update(
                state=states[cur][:count],
                cond_row=out_cond,
                cache_write_idx=w_idx,
                kv_len=k_len,
                logits=logits_buf,
            )
            run_ctx("output", prof, out_io)
            swap_gdp(out_bufs, n_in + n_rec, len(layer_types))
            stream.synchronize()
            pos += count
            return logits_buf.squeeze(0).detach().cpu().clone()

        offset = 0
        last_logits = None
        while offset < len(prompt_ids):
            chunk = prompt_ids[offset : offset + max_chunk]
            last_logits = step(chunk)
            offset += len(chunk)
        assert last_logits is not None
        step_logits.append(last_logits)
        for index in range(decode_steps):
            nxt_tok = (
                int(last_logits.argmax().item())
                if forced_tokens is None
                else forced_tokens[index]
            )
            last_logits = step([nxt_tok])
            step_logits.append(last_logits)
        stream.synchronize()
    final_states = {
        f"input_{i}": in_bufs[f"cache_state_{i}"].detach().cpu().clone()
        for i in range(n_in)
        if layer_types[i] == "linear_attention"
    }
    for i in range(n_in):
        if layer_types[i] == "full_attention":
            final_states[f"input_kv_{i}"] = in_bufs[f"cache_k_{i}"][:, :, :pos, :].detach().cpu().clone()
    for loop in range(num_loops):
        for i in range(n_in, n_in + n_rec):
            if layer_types[i] == "linear_attention":
                final_states[f"rec_{loop}_{i}"] = (
                    rec_bufs[loop][f"cache_state_{i}"].detach().cpu().clone()
                )
            elif layer_types[i] == "full_attention":
                final_states[f"rec_kv_{loop}_{i}"] = (
                    rec_bufs[loop][f"cache_k_{i}"][:, :, :pos, :].detach().cpu().clone()
                )
    return step_logits, final_states


def test_config_and_checkpoint_validation(tmp_path: Path) -> None:
    cfg, _ = make_synthetic_checkpoint(tmp_path)
    assert cfg.num_hidden_layers == 9
    assert cfg.n_input_layers == 3
    assert cfg.n_recurrent_layers == 3
    assert cfg.n_output_layers == 3
    assert cfg.linear_num_householder == 3
    assert read_eos_token_ids(tmp_path, cfg) == (2,)
    weights = load_weights(tmp_path, cfg)
    assert "model.embed_tokens.weight" in weights
    assert "model.state_update.base_alpha_raw" in weights

    # Unsupported architecture knobs must be rejected explicitly.
    raw = read_json(tmp_path / "config.json")
    for overrides in (
        {"tie_word_embeddings": True},
        {"loop_conditioning": False},
        {"loop_seam": False},
        {"hidden_act": "silu"},
        {"layer_types": ["linear_attention"] * 8 + ["mamba"]},
        {"recurrent_kv_cache_mode": "shared"},
        {"n_input_layers": 2},
        {"linear_num_householder": 0},
        {"attention_bias": True},
    ):
        bad = dict(raw)
        bad.update(overrides)
        with pytest.raises(ValueError):
            Dory2Config.from_dict(bad)


def test_tokenizer_contract_validation(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok_data = make_synthetic_tokenizer_json()
    tok_path.write_text(json.dumps(tok_data), encoding="utf-8")
    raw_bytes, count = validated_tokenizer(tok_path, 272, (2,))
    assert count == len(tok_data["model"]["vocab"])
    assert json.loads(raw_bytes.decode("utf-8")) == tok_data

    # Reject non-special EOS or mutated pre_tokenizer.
    with pytest.raises(ValueError):
        validated_tokenizer(tok_path, 272, (3,))

    bad = json.loads(json.dumps(tok_data))
    bad["model"]["ignore_merges"] = False
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        validated_tokenizer(tok_path, 272, (2,))


def test_builder_rejects_unsupported_request_options(tmp_path: Path) -> None:
    from families.dory2.model import build as family_build
    from tensorrt_model_connect.build import BuildRequest, build

    make_synthetic_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out.bundle"

    with pytest.raises(NotImplementedError, match="dory2 does not support dynamic_kv_cache"):
        build(
            BuildRequest(
                model_dir=tmp_path / "ckpt",
                output_path=out,
                family="dory2",
                task="text_continuation",
                precision="bf16",
                dynamic_kv_cache=True,
            )
        )

    for kwargs in (
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "nvfp4"},
        {"fp32_layers": (0,)},
        {"mtp_seq_len": 2},
        {"image_height": 224},
    ):
        with pytest.raises(ValueError):
            family_build(
                BuildRequest(
                    model_dir=tmp_path / "ckpt",
                    output_path=out,
                    family="dory2",
                    task="text_continuation",
                    **({"precision": "bf16"} | kwargs),
                ),
                None,  # type: ignore[arg-type]
            )


@pytest.mark.gpu
@pytest.mark.trt
def test_synthetic_trt_parity_all_loops_and_sdk(tmp_path: Path) -> None:
    root = _runtime_root()
    if root is None:
        pytest.skip("Native libtrtmc_model_dory2.so is not built")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for TensorRT parity test")

    from families.dory2.tests.pytorch_reference import Dory2PyTorchReference
    from tensorrt_model_connect.build import BuildRequest, build

    ckpt_dir = tmp_path / "ckpt"
    make_synthetic_checkpoint(ckpt_dir, seed=19, n_recurrent_loops=4, max_position_embeddings=64)
    bundle_path = tmp_path / "dory2-synth.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_dir,
            output_path=bundle_path,
            family="dory2",
            task="text_continuation",
            precision="bf16",
            max_sequence_length=48,
        )
    )
    assert bundle_path.is_file() and bundle_path.stat().st_size > 0

    ref = Dory2PyTorchReference(ckpt_dir, device="cuda")
    build_dir = _build_dir(root)
    trtmc_bin = Path(os.environ.get("TRTMC_BINARY", str(build_dir / "trtmc")))
    sdk_c = build_dir / "test_dory2_sdk_c"
    sdk_cpp = build_dir / "test_dory2_sdk_cpp"

    prompt = "<think>hello world Jan Feb</think> 123"
    max_new = 6

    # Verify exact greedy parity for every valid loop count 1..4!
    for num_loops in (1, 2, 3, 4):
        expected = ref.generate_greedy(prompt, max_new_tokens=max_new, num_loops=num_loops)

        # Public C++ SDK with text prompt + num_loops config option.
        got_cpp = _run_json([
            str(sdk_cpp),
            str(bundle_path),
            str(root),
            "text",
            prompt,
            f"max_new_tokens={max_new}",
            f"num_loops={num_loops}",
            "temperature=0",
        ])
        assert got_cpp["token_ids"] == expected["token_ids"], (
            f"C++ SDK token mismatch at num_loops={num_loops}: "
            f"{got_cpp['token_ids']} != {expected['token_ids']}"
        )
        assert got_cpp["text"] == expected["text"]

    # Verify public C SDK with raw int32 token IDs prefix and default num_loops=4.
    prompt_ids = ref.tokenizer.encode(prompt, add_special_tokens=False).ids
    tokens_bin = tmp_path / "prompt_ids.bin"
    tokens_bin.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
    expected_default = ref.generate_greedy(prompt_ids, max_new_tokens=max_new, num_loops=4)
    got_c = _run_json([
        str(sdk_c),
        str(bundle_path),
        str(root),
        "tokens",
        str(tokens_bin),
        f"max_new_tokens={max_new}",
        "temperature=0",
    ])
    assert got_c["token_ids"] == expected_default["token_ids"]
    assert got_c["text"] == expected_default["text"]

    # Verify CLI invocation and rejection of invalid options (--kv-cache-size, out-of-range num_loops).
    if trtmc_bin.is_file():
        got_cli = _run_json([
            str(trtmc_bin),
            "run",
            str(bundle_path),
            "--runtime-root",
            str(root),
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(max_new),
            "--temperature",
            "0",
        ])
        assert got_cli["token_ids"] == expected_default["token_ids"]

        bad_kv = subprocess.run(
            [
                str(trtmc_bin),
                "run",
                str(bundle_path),
                "--runtime-root",
                str(root),
                "--kv-cache-size",
                "1GB",
                "--prompt",
                prompt,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert bad_kv.returncode != 0
        assert "dory2 does not support --kv-cache-size" in bad_kv.stderr

    bad_loops = subprocess.run(
        [
            str(sdk_cpp),
            str(bundle_path),
            str(root),
            "text",
            prompt,
            "num_loops=5",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad_loops.returncode != 0


def test_eos_override_precedence_and_reference_alignment(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from families.dory2.tests.pytorch_reference import Dory2PyTorchReference

    ckpt = tmp_path / "ckpt"
    cfg, _ = make_synthetic_checkpoint(ckpt)
    assert read_eos_token_ids(ckpt, cfg) == (2,)

    # generation_config.json with eos_token_id=None falls back to config.json.
    gen_path = ckpt / "generation_config.json"
    gen_path.write_text(json.dumps({"eos_token_id": None}), encoding="utf-8")
    assert read_eos_token_ids(ckpt, cfg) == (2,)

    # generation_config.json overrides config.json rather than silently unioning.
    gen_path.write_text(json.dumps({"eos_token_id": [1, 1]}), encoding="utf-8")
    assert read_eos_token_ids(ckpt, cfg) == (1,)

    # Verify the independent PyTorch reference follows the same override rule.
    ref = Dory2PyTorchReference(ckpt, device="cpu")
    first_tok = ref.generate_greedy([10], max_new_tokens=1, num_loops=1, eos_token_ids=())["token_ids"][0]
    other_tok = 1 if first_tok != 1 else 2

    # When config.json says eos_token_id=first_tok but generation_config.json overrides it with
    # [other_tok], neither builder nor reference should stop on first_tok (override, not union).
    ref.cfg["eos_token_id"] = first_tok
    gen_path.write_text(json.dumps({"eos_token_id": [other_tok]}), encoding="utf-8")
    assert read_eos_token_ids(ckpt, cfg) == (other_tok,)
    out = ref.generate_greedy([10], max_new_tokens=3, num_loops=1)
    assert out["token_ids"][0] == first_tok
    assert len(out["token_ids"]) == 3 or other_tok in out["token_ids"]
    assert out["token_ids"] != [first_tok]

    # When generation_config.json lists [other_tok, first_tok], generation stops on step 0.
    gen_path.write_text(json.dumps({"eos_token_id": [other_tok, first_tok]}), encoding="utf-8")
    assert read_eos_token_ids(ckpt, cfg) == (other_tok, first_tok)
    out_stop = ref.generate_greedy([10], max_new_tokens=3, num_loops=1)
    assert out_stop["token_ids"] == [first_tok]


def test_unicode_generator_roundtrip(tmp_path: Path) -> None:
    from families.dory2.tools.generate_unicode_data import (
        parse_class_ranges,
        parse_whitespace_ranges,
        render_header,
    )

    ud = tmp_path / "UnicodeData.txt"
    ud.write_text(
        "\n".join(
            [
                "0041;LATIN CAPITAL LETTER A;Lu;0;L;;;;;N;;;;0061;",
                "0042;LATIN CAPITAL LETTER B;Lu;0;L;;;;;N;;;;0062;",
                "0061;LATIN SMALL LETTER A;Ll;0;L;;;;;N;;;0041;;0041",
                "0300;COMBINING GRAVE ACCENT;Mn;230;NSM;;;;;N;;;;;",
                "0030;DIGIT ZERO;Nd;0;EN;;0;0;0;N;;;;;",
                "4E00;<CJK Ideograph, First>;Lo;0;L;;;;;N;;;;;",
                "4E05;<CJK Ideograph, Last>;Lo;0;L;;;;;N;;;;;",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pl = tmp_path / "PropList.txt"
    pl.write_text("0009..000D ; White_Space # Cc\n0020 ; White_Space # Zs\n", encoding="utf-8")
    classes = parse_class_ranges(ud)
    spaces = parse_whitespace_ranges(pl)
    assert classes == [
        (0x30, 0x30, "kNumber"),
        (0x41, 0x42, "kUpper"),
        (0x61, 0x61, "kLower"),
        (0x300, 0x300, "kMark"),
        (0x4E00, 0x4E05, "kOtherLetter"),
    ]
    assert spaces == [(0x9, 0xD), (0x20, 0x20)]
    rendered = render_header(classes, spaces)
    checked_in = (
        Path(__file__).resolve().parent.parent / "runtime" / "unicode_data.h"
    ).read_text(encoding="utf-8")
    assert "constexpr ClassRange kClasses[] = {" in rendered
    assert "constexpr CodeRange kWhiteSpace[] = {" in rendered
    assert "constexpr ClassRange kClasses[] = {" in checked_in
    assert "constexpr CodeRange kWhiteSpace[] = {" in checked_in
    assert "{0x4E00, 0x4E05, kOtherLetter}" in rendered
    assert "{0x9, 0xD}" in rendered

    import re

    checked_classes = [
        (int(lo, 16), int(hi, 16), cls)
        for lo, hi, cls in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+), (k[A-Za-z]+)\}", checked_in)
    ]
    checked_spaces = [
        (int(lo, 16), int(hi, 16))
        for lo, hi in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", checked_in)
    ]
    assert render_header(checked_classes, checked_spaces) == checked_in


def test_native_tokenizer_added_token_bytelevel_parity(tmp_path: Path) -> None:
    root = _runtime_root()
    if root is None:
        pytest.skip("Native libtrtmc_model_dory2.so is not built")
    probe = _build_dir(root) / "test_dory2_text_runtime"
    if not probe.is_file():
        pytest.skip("test_dory2_text_runtime binary is not built")

    from tokenizers import Tokenizer as HfTokenizer

    tok_data = make_synthetic_tokenizer_json()
    vocab = tok_data["model"]["vocab"]
    added_cases = [
        "<think>",
        "\u00e9",
        "\u0120",
        "a\u0120b",
        "\u4f60\u597d",
        "\U0001f680",
        "a\u0120\u4f60",
        "\u4f60\u00e9",
        "\u00e9\u4f60",
        "\u0120\U0001f680",
        "\u00c3\u00a9",
        "\u00c3\u00a9\u4f60",
    ]
    for content in added_cases:
        if content not in vocab:
            vocab[content] = len(vocab)
        tok_data["added_tokens"] = [
            entry for entry in tok_data["added_tokens"] if entry["content"] != content
        ]
        tok_data["added_tokens"].append(
            {
                "id": vocab[content],
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        )
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_data), encoding="utf-8")
    hf = HfTokenizer.from_file(str(tok_path))

    probe_samples = [
        *added_cases,
        " a\u0120\u4f60 ",
        "\u00c3\u00a9 \u4f60\u00e9 a\u0120b",
        "hello \u0120\U0001f680 world",
    ]
    for sample in probe_samples:
        got = _run_json([str(probe), "probe", str(tok_path), sample])
        expected_ids = hf.encode(sample, add_special_tokens=False).ids
        expected_decoded = hf.decode(expected_ids, skip_special_tokens=True)
        assert got["ids"] == expected_ids, f"IDs mismatch for {sample!r}"
        assert got["decoded"] == expected_decoded, f"decode mismatch for {sample!r}"


@pytest.mark.gpu
@pytest.mark.trt
def test_synthetic_runtime_chunk_boundary_logits_and_reuse(
    tmp_path: Path, monkeypatch
) -> None:
    root = _runtime_root()
    if root is None:
        pytest.skip("Native libtrtmc_model_dory2.so is not built")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for TensorRT parity test")

    import torch.nn.functional as F

    from families.dory2.tests.pytorch_reference import Dory2PyTorchReference
    from tensorrt_model_connect.build import BuildRequest, build

    # Force a small max_prefill_chunk=8 so a 17-token prompt exercises three runtime prefill chunks
    # (8 + 8 + 1), covering nonzero cache_write_idx and a trailing 1-token decode-profile chunk.
    monkeypatch.setattr("families.dory2.model._MAX_PREFILL_CHUNK", 8)

    ckpt_dir = tmp_path / "ckpt_chunk"
    make_synthetic_checkpoint(ckpt_dir, seed=29, n_recurrent_loops=4, max_position_embeddings=64)
    bundle_path = tmp_path / "dory2-chunk.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_dir,
            output_path=bundle_path,
            family="dory2",
            task="text_continuation",
            precision="bf16",
            max_sequence_length=48,
        )
    )
    sections = _read_bundle_sections(bundle_path)
    meta = json.loads(sections["runtime.json"].decode("utf-8"))
    assert meta["max_prefill_chunk"] == 8

    ref = Dory2PyTorchReference(ckpt_dir, device="cuda")
    sdk_cpp = _build_dir(root) / "test_dory2_sdk_cpp"

    # Build a prompt whose exact token length is 17 (= 8 + 8 + 1 chunks).
    prompt = "hello world Jan Feb hello world Jan Feb a"
    prompt_ids = ref.tokenizer.encode(prompt, add_special_tokens=False).ids
    while len(prompt_ids) < 17:
        prompt += " a"
        prompt_ids = ref.tokenizer.encode(prompt, add_special_tokens=False).ids
    while len(prompt_ids) > 17:
        prompt = prompt[:-1]
        prompt_ids = ref.tokenizer.encode(prompt, add_special_tokens=False).ids
    assert len(prompt_ids) == 17, f"expected 17 tokens for 8+8+1 chunk split, got {len(prompt_ids)}"

    max_new = 5
    expected_by_loops = {}
    for num_loops in (1, 2, 3, 4):
        expected = ref.generate_greedy(prompt, max_new_tokens=max_new, num_loops=num_loops)
        expected_by_loops[num_loops] = expected
        got = _run_json([
            str(sdk_cpp),
            str(bundle_path),
            str(root),
            "text",
            prompt,
            f"max_new_tokens={max_new}",
            f"num_loops={num_loops}",
            "temperature=0",
        ])
        assert got["token_ids"] == expected["token_ids"], (
            f"Chunked runtime mismatch at num_loops={num_loops}: "
            f"{got['token_ids']} != {expected['token_ids']}"
        )
        assert got["text"] == expected["text"]

    # Reuse one loaded pipeline across multiple sequential requests switching num_loops and
    # recovering cleanly after invalid-option and over-budget exceptions.
    reused = _run_json([str(sdk_cpp), str(bundle_path), str(root), "reuse", prompt, str(max_new)])
    assert reused["rejected_invalid"] is True
    assert reused["rejected_budget"] is True
    assert reused["r4_a"]["token_ids"] == expected_by_loops[4]["token_ids"]
    assert reused["r1"]["token_ids"] == expected_by_loops[1]["token_ids"]
    assert reused["r2"]["token_ids"] == expected_by_loops[2]["token_ids"]
    assert reused["r4_b"]["token_ids"] == expected_by_loops[4]["token_ids"]

    # Direct numerical logits and GDP recurrent state comparison across the 8+8+1 chunk split
    # plus 2 decode steps for num_loops in (1, 2, 4).
    for num_loops in (1, 2, 4):
        trt_logits, trt_states = _run_trt_stage_logits(
            sections, prompt_ids, num_loops=num_loops, decode_steps=2
        )
        ref_caches = ref.init_caches(num_loops)
        ref_logits = [ref.forward_logits(prompt_ids, ref_caches, num_loops).squeeze(0).cpu()]
        for _ in range(2):
            nxt = int(ref_logits[-1].argmax().item())
            ref_logits.append(ref.forward_logits([nxt], ref_caches, num_loops).squeeze(0).cpu())

        for step_idx, (got_l, exp_l) in enumerate(zip(trt_logits, ref_logits, strict=True)):
            assert torch.isfinite(got_l).all(), f"non-finite logits at loop={num_loops}, step={step_idx}"
            cos = float(F.cosine_similarity(got_l.unsqueeze(0), exp_l.unsqueeze(0)).item())
            max_diff = float((got_l - exp_l).abs().max().item())
            assert cos >= 0.9995, f"logits cosine {cos} < 0.9995 (loops={num_loops}, step={step_idx})"
            assert max_diff < 0.15, f"logits max_diff {max_diff} >= 0.15 (loops={num_loops}, step={step_idx})"
            assert int(got_l.argmax().item()) == int(exp_l.argmax().item())

        for i in range(int(meta["n_input_layers"])):
            if meta["layer_types"][i] == "linear_attention":
                exp_s = ref_caches["input"][i]["state"].cpu()
                got_s = trt_states[f"input_{i}"]
                assert torch.isfinite(got_s).all()
                assert float((got_s - exp_s).abs().max().item()) < 0.02
                assert float(F.cosine_similarity(got_s.flatten().unsqueeze(0), exp_s.flatten().unsqueeze(0)).item()) >= 0.9995
            elif meta["layer_types"][i] == "full_attention":
                exp_k = ref_caches["input"][i]["k"].float().cpu()
                got_k = trt_states[f"input_kv_{i}"].float()
                assert torch.isfinite(got_k).all()
                assert float((got_k - exp_k).abs().max().item()) < 0.05
        n_in = int(meta["n_input_layers"])
        n_rec = int(meta["n_recurrent_layers"])
        for loop in range(num_loops):
            for i in range(n_in, n_in + n_rec):
                if meta["layer_types"][i] == "linear_attention":
                    exp_s = ref_caches["recurrent"][loop][i]["state"].cpu()
                    got_s = trt_states[f"rec_{loop}_{i}"]
                    assert torch.isfinite(got_s).all()
                    assert float((got_s - exp_s).abs().max().item()) < 0.02
                    assert float(F.cosine_similarity(got_s.flatten().unsqueeze(0), exp_s.flatten().unsqueeze(0)).item()) >= 0.9995
                elif meta["layer_types"][i] == "full_attention":
                    exp_k = ref_caches["recurrent"][loop][i]["k"].float().cpu()
                    got_k = trt_states[f"rec_kv_{loop}_{i}"].float()
                    assert torch.isfinite(got_k).all()
                    assert float((got_k - exp_k).abs().max().item()) < 0.05
