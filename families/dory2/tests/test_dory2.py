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
        {"quantization": "fp8"},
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
