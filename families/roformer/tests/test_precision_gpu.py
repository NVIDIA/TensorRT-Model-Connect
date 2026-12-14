# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT precision and topology regression tests for RoFormer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from families.roformer import checkpoint as ckpt_mod
from tensorrt_model_connect import BuildRequest, build
from tools.variant_coverage import covers_variant


def _runtime_paths() -> tuple[Path, Path]:
    import os

    binary = os.environ.get("TRTMC_BINARY")
    root = os.environ.get("TRTMC_RUNTIME_ROOT")
    assert binary and Path(binary).is_file(), "GPU precision test requires TRTMC_BINARY"
    assert root and Path(root).is_dir(), "GPU precision test requires TRTMC_RUNTIME_ROOT"
    return Path(binary), Path(root)


def _run_token_ids(binary: Path, runtime_root: Path, bundle: Path, token_ids: list[int]) -> np.ndarray:
    import os

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        v for v in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if v
    )
    completed = subprocess.run(
        [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            "masked_text_to_token_scores",
            "--token-ids",
            json.dumps(token_ids),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    payload = json.loads(completed.stdout)
    return np.asarray(payload["logits"], dtype=np.float32).reshape(payload["shape"])


def _write_synthetic_roformer(
    directory: Path,
    *,
    large_intermediate_accum: bool = False,
    rotary_value: bool = False,
    embedding_size: int = 16,
) -> Path:
    import torch
    from transformers import RoFormerConfig, RoFormerForMaskedLM

    cfg = RoFormerConfig(
        vocab_size=12,
        embedding_size=embedding_size,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=16,
        type_vocab_size=2,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        rotary_value=rotary_value,
        tie_word_embeddings=not large_intermediate_accum,
    )
    torch.manual_seed(17)
    ref_model = RoFormerForMaskedLM(cfg).eval()

    # Ensure directory exists before writing checkpoint files
    directory.mkdir(parents=True, exist_ok=True)
    if large_intermediate_accum:
        with torch.no_grad():
            # 1) Embed LayerNorm gamma/beta = 70,000 (> 65,504 FP16 max): tests that LayerNorm
            #    affine output stays FP32 into Q/K/V and FFN without overflowing to Inf!
            # 2) Q/K/V weights = 20 (finite in FP16), intermediate bias = 70,000 (> 65,504):
            #    tests FP32 Q/K/V accumulation, FP32 GELU, and FP32 down-projection!
            # 3) Padded token 0 has word_embedding = 50,000 so masked V rows carry huge values,
            #    testing masked V zeroing before probs @ V.
            ref_model.roformer.embeddings.LayerNorm.weight.fill_(70000.0)
            ref_model.roformer.embeddings.LayerNorm.bias.fill_(70000.0)
            # Non-uniform alternating padded embedding so LayerNorm does not cancel it out
            alt_sign = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(embedding_size)])
            ref_model.roformer.embeddings.word_embeddings.weight[0].copy_(50000.0 * alt_sign)
            layer0 = ref_model.roformer.encoder.layer[0]
            for proj in (
                layer0.attention.self.query,
                layer0.attention.self.key,
            ):
                proj.weight.fill_(20.0)
                proj.bias.zero_()
            # Structured value projection preserving the alternating post-LayerNorm direction
            layer0.attention.self.value.weight.zero_()
            for idx in range(16):
                layer0.attention.self.value.weight[idx, idx] = 20.0 * (1.0 if idx % 2 == 0 else -1.0)
            layer0.attention.self.value.bias.zero_()
            layer0.intermediate.dense.weight.fill_(2.0)
            layer0.intermediate.dense.bias.fill_(70000.0)
            layer0.output.dense.weight.fill_(0.5)
            layer0.output.dense.bias.zero_()

    raw_cfg = cfg.to_dict()
    raw_cfg["architectures"] = ["RoFormerForMaskedLM"]
    (directory / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    (directory / "tokenizer").mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "C", "N", "O", "S", "P", "F", "I"]
    (directory / "tokenizer" / "new_vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (directory / "tokenizer" / "new_splits.txt").write_text("C N\n", encoding="utf-8")
    torch.save(ref_model.state_dict(), directory / "pytorch_model.bin")
    return directory


def _load_validated_ref_model(directory: Path, *, double: bool = False):
    import torch
    from transformers import RoFormerConfig, RoFormerForMaskedLM

    validated_cfg = ckpt_mod.load_config(directory)
    validated_state = ckpt_mod._open_torch_checkpoint(directory, validated_cfg)
    hf_cfg = RoFormerConfig(
        vocab_size=validated_cfg.vocab_size,
        embedding_size=validated_cfg.embedding_size,
        hidden_size=validated_cfg.hidden_size,
        num_hidden_layers=validated_cfg.num_hidden_layers,
        num_attention_heads=validated_cfg.num_attention_heads,
        intermediate_size=validated_cfg.intermediate_size,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=validated_cfg.max_position_embeddings,
        type_vocab_size=validated_cfg.type_vocab_size,
        layer_norm_eps=validated_cfg.layer_norm_eps,
        pad_token_id=validated_cfg.pad_token_id,
        rotary_value=validated_cfg.rotary_value,
        tie_word_embeddings=validated_cfg.tie_word_embeddings,
        attn_implementation="eager",
    )
    model = RoFormerForMaskedLM.from_pretrained(
        None, config=hf_cfg, state_dict=validated_state, dtype=torch.float32
    )
    if double:
        model = model.double()
    return model.eval()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
def test_fp16_and_bf16_survive_overflowing_ffn_sum_and_layernorm_square(tmp_path: Path):
    import torch

    binary, runtime_root = _runtime_paths()
    ckpt_dir = _write_synthetic_roformer(tmp_path / "ckpt", large_intermediate_accum=True)
    ref = _load_validated_ref_model(ckpt_dir)

    # Verify the test condition genuinely overflows naive FP16 Q/K/V and FFN up/down projections (> 65504):
    state = ckpt_mod.load_weights(ckpt_dir, ckpt_mod.load_config(ckpt_dir))
    hidden_fp16 = np.full((1, 16), 5000.0, dtype=np.float16)
    with np.errstate(over="ignore"):
        naive_q_fp16 = np.sum(
            hidden_fp16
            * state["roformer.encoder.layer.0.attention.self.query.weight"][0:1].astype(np.float16),
            dtype=np.float16,
        )
        naive_up_fp16 = np.float16(70000.0)
    assert not np.isfinite(naive_q_fp16), "test setup must overflow naive FP16 Q/K/V projection"
    assert not np.isfinite(naive_up_fp16), "test setup must exceed FP16 max in FFN GELU activation"

    token_ids = [2, 5, 4, 6, 4, 7, 3]
    mask_positions = [2, 4]
    with torch.inference_mode():
        padded = torch.tensor([token_ids + [0]], dtype=torch.long)
        attn = torch.tensor([[1] * len(token_ids) + [0]], dtype=torch.long)
        expected = ref(input_ids=padded, attention_mask=attn).logits[0, mask_positions].numpy()
    assert np.isfinite(expected).all()

    for precision, tol in (("fp16", 0.02), ("bf16", 0.08)):
        bundle = tmp_path / f"overflow-{precision}.bundle"
        build(
            BuildRequest(
                model_dir=ckpt_dir,
                output_path=bundle,
                family="roformer",
                task="masked_text_to_token_scores",
                precision=precision,
                max_sequence_length=8,
            )
        )
        actual = _run_token_ids(binary, runtime_root, bundle, token_ids)
        assert actual.shape == expected.shape
        assert np.isfinite(actual).all(), f"{precision} produced non-finite logits"
        assert float(np.max(np.abs(actual - expected))) <= tol


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
def test_masked_value_zeroing_prevents_zero_times_inf_nan_on_padded_keys(tmp_path: Path):
    import tensorrt as trt
    from tensorrt_model_connect.bundle_writer import BundleWriter

    from families.roformer import model as model_mod

    binary, runtime_root = _runtime_paths()
    ckpt_dir = _write_synthetic_roformer(tmp_path / "ckpt_inf")
    config = ckpt_mod.load_config(ckpt_dir)
    tok_assets = ckpt_mod.load_tokenizer_assets(ckpt_dir, config)
    weights = ckpt_mod.load_weights(ckpt_dir, config)
    token_ids = [2, 5, 4, 6, 3]  # length 5 < profile length 8 -> positions 5..7 are masked-out PAD

    def build_custom_bundle(path: Path, *, zero_masked_v: bool) -> Path:
        class InfPaddedValueGraph(model_mod._RoFormerEncoderGraph):
            def compute_value_fp32(
                self, hidden, root: str, heads: int, head_dim: int, cos_const, sin_const
            ):
                base_v = super().compute_value_fp32(
                    hidden, root, heads, head_dim, cos_const, sin_const
                )
                # Poison padded key positions (positions 5..7) with +Inf in V itself:
                keep = self.cast(self.network.get_input(1), self.trt.bool)
                vmask = self.reshape(keep, (1, self.length, 1))
                inf_const = self.constant_fp32([float("inf")], (1, 1, 1))
                return self.select(vmask, base_v, inf_const)

            def mask_padded_values(self, value_mask, value_fp32):
                if zero_masked_v:
                    return super().mask_padded_values(value_mask, value_fp32)
                return value_fp32

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        opts = builder.create_builder_config()
        opts.clear_flag(trt.BuilderFlag.TF32)
        logits = InfPaddedValueGraph(trt, network, config, weights, 8, "fp32").build_logits()
        logits.name = "logits"
        network.mark_output(logits)
        plan = bytes(builder.build_serialized_network(network, opts))
        writer = BundleWriter(path)
        writer.set_header(
            family="roformer", task="masked_text_to_token_scores", backend="trt"
        )
        writer.add_bytes("model.plan", plan)
        writer.add_bytes("vocab.txt", tok_assets.vocab_bytes)
        writer.add_bytes("splits.txt", tok_assets.splits_bytes)
        writer.add_json(
            "runtime.json",
            {
                "sequence_length": 8,
                "vocab_size": config.vocab_size,
                "pad_token_id": tok_assets.pad_token_id,
                "unk_token_id": tok_assets.unk_token_id,
                "cls_token_id": tok_assets.cls_token_id,
                "sep_token_id": tok_assets.sep_token_id,
                "mask_token_id": tok_assets.mask_token_id,
                "vocabulary_id": "roformer",
            },
        )
        writer.finish()
        return path

    safe_bundle = build_custom_bundle(tmp_path / "safe.bundle", zero_masked_v=True)
    safe_logits = _run_token_ids(binary, runtime_root, safe_bundle, token_ids)
    assert safe_logits.shape == (1, config.vocab_size)
    assert np.isfinite(safe_logits).all()

    unsafe_bundle = build_custom_bundle(tmp_path / "unsafe.bundle", zero_masked_v=False)
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        _run_token_ids(binary, runtime_root, unsafe_bundle, token_ids)
    assert "non-finite" in exc_info.value.stderr


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
def test_scaled_layernorm_matches_fp64_oracle_near_fp32_max(tmp_path: Path):
    import torch

    binary, runtime_root = _runtime_paths()
    ckpt_dir = _write_synthetic_roformer(tmp_path / "ckpt_3e38")
    state = ckpt_mod._open_torch_checkpoint(ckpt_dir, ckpt_mod.load_config(ckpt_dir))
    # Asymmetric [3e38, 3e38, 3e38, -3e38, ...] overflows BEFORE squaring if mean (1.5e38) is
    # subtracted unscaled (-3e38 - 1.5e38 = -4.5e38 < -3.4028e38 -> -Inf)!
    asym = torch.tensor(
        [3.0e38 if (i % 4) != 3 else -3.0e38 for i in range(16)], dtype=torch.float32
    )
    state["roformer.embeddings.token_type_embeddings.weight"][0].copy_(asym)
    # Also make padded token 0 non-uniform so removing the attention mask measurably shifts logits
    state["roformer.embeddings.word_embeddings.weight"][0].copy_(
        torch.tensor([10.0 if i % 2 == 0 else -10.0 for i in range(16)], dtype=torch.float32)
    )
    torch.save(state, ckpt_dir / "pytorch_model.bin")

    # Verify naive unscaled FP32 centering genuinely overflows to -Inf on this row:
    with np.errstate(over="ignore"):
        asym_np = asym.numpy()
        naive_centered = asym_np - np.mean(asym_np, dtype=np.float32)
    assert not np.isfinite(naive_centered).all()

    ref64 = _load_validated_ref_model(ckpt_dir, double=True)
    token_ids = [2, 5, 4, 6, 3]
    with torch.inference_mode():
        padded = torch.tensor([token_ids + [0, 0, 0]], dtype=torch.long)
        attn = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
        expected_fp64 = ref64(input_ids=padded, attention_mask=attn).logits[0, [2]].float().numpy()

    bundle = tmp_path / "ln-3e38.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_dir,
            output_path=bundle,
            family="roformer",
            task="masked_text_to_token_scores",
            precision="fp32",
            max_sequence_length=8,
        )
    )
    actual = _run_token_ids(binary, runtime_root, bundle, token_ids)
    assert actual.shape == expected_fp64.shape
    assert np.isfinite(actual).all()
    assert float(np.max(np.abs(actual - expected_fp64))) <= 1e-4

    # Constant huge row [1e20, ..., 1e20] with untied nonzero decoder.weight + LayerNorm.bias:
    # stabilized denominator prevents 0/0 NaN and returns exact affine bias projection.
    ckpt_const = _write_synthetic_roformer(tmp_path / "ckpt_const_1e20")
    raw_const_cfg = json.loads((ckpt_const / "config.json").read_text(encoding="utf-8"))
    raw_const_cfg["tie_word_embeddings"] = False
    (ckpt_const / "config.json").write_text(json.dumps(raw_const_cfg), encoding="utf-8")
    cstate = ckpt_mod._open_torch_checkpoint(ckpt_const, ckpt_mod.load_config(ckpt_const))
    cstate["roformer.embeddings.word_embeddings.weight"].zero_()
    cstate["roformer.embeddings.token_type_embeddings.weight"][0].fill_(1.0e20)
    cstate["roformer.embeddings.LayerNorm.bias"].copy_(
        torch.linspace(-1.0, 1.0, steps=16, dtype=torch.float32)
    )
    cstate["cls.predictions.decoder.weight"].copy_(
        torch.linspace(-0.5, 0.5, steps=12 * 16, dtype=torch.float32).reshape(12, 16)
    )
    torch.save(cstate, ckpt_const / "pytorch_model.bin")
    ref_const64 = _load_validated_ref_model(ckpt_const, double=True)
    with torch.inference_mode():
        exp_const = ref_const64(input_ids=padded, attention_mask=attn).logits[0, [2]].float().numpy()
    assert float(np.linalg.norm(exp_const)) > 0.1
    const_bundle = tmp_path / "ln-const-1e20.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_const,
            output_path=const_bundle,
            family="roformer",
            task="masked_text_to_token_scores",
            precision="fp32",
            max_sequence_length=8,
        )
    )
    got_const = _run_token_ids(binary, runtime_root, const_bundle, token_ids)
    assert got_const.shape == exp_const.shape
    assert np.isfinite(got_const).all()
    assert float(np.max(np.abs(got_const - exp_const))) <= 1e-4

    # Nearly-constant high-offset row [100000000, 100000008, ...] + BF16 huge Q/K (1e20) safety:
    ckpt_near = _write_synthetic_roformer(tmp_path / "ckpt_near_const")
    nstate = ckpt_mod._open_torch_checkpoint(ckpt_near, ckpt_mod.load_config(ckpt_near))
    nstate["roformer.embeddings.word_embeddings.weight"].zero_()
    nstate["roformer.embeddings.token_type_embeddings.weight"][0].copy_(
        torch.tensor(
            [100000000.0 if i % 2 == 0 else 100000008.0 for i in range(16)], dtype=torch.float32
        )
    )
    torch.save(nstate, ckpt_near / "pytorch_model.bin")
    ref_near64 = _load_validated_ref_model(ckpt_near, double=True)
    with torch.inference_mode():
        exp_near = ref_near64(input_ids=padded, attention_mask=attn).logits[0, [2]].float().numpy()
    near_bundle = tmp_path / "ln-near.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_near,
            output_path=near_bundle,
            family="roformer",
            task="masked_text_to_token_scores",
            precision="fp32",
            max_sequence_length=8,
        )
    )
    got_near = _run_token_ids(binary, runtime_root, near_bundle, token_ids)
    assert got_near.shape == exp_near.shape
    assert np.isfinite(got_near).all()
    assert float(np.max(np.abs(got_near - exp_near))) <= 1e-4

    ckpt_bf16_qk = _write_synthetic_roformer(tmp_path / "ckpt_bf16_qk")
    qk_state = ckpt_mod._open_torch_checkpoint(ckpt_bf16_qk, ckpt_mod.load_config(ckpt_bf16_qk))
    # Distinct large BF16 Q/K weights (~1e20) and distinct per-token embeddings + values so
    # clamping scores to a flat ceiling would tie keys and disagree with the FP64 oracle!
    qk_state["roformer.embeddings.word_embeddings.weight"].copy_(
        torch.linspace(-2.0, 2.0, steps=12 * 16, dtype=torch.float32).reshape(12, 16)
    )
    qk_state["roformer.encoder.layer.0.attention.self.query.weight"].copy_(
        torch.eye(16, dtype=torch.bfloat16).float() * 1.0e20
    )
    qk_state["roformer.encoder.layer.0.attention.self.key.weight"].copy_(
        torch.eye(16, dtype=torch.bfloat16).float() * 1.0e20
    )
    torch.save(qk_state, ckpt_bf16_qk / "pytorch_model.bin")
    ref_bf16_qk64 = _load_validated_ref_model(ckpt_bf16_qk, double=True)
    with torch.inference_mode():
        exp_bf16_qk = (
            ref_bf16_qk64(input_ids=padded, attention_mask=attn).logits[0, [2]].float().numpy()
        )
    bf16_qk_bundle = tmp_path / "bf16-qk.bundle"
    build(
        BuildRequest(
            model_dir=ckpt_bf16_qk,
            output_path=bf16_qk_bundle,
            family="roformer",
            task="masked_text_to_token_scores",
            precision="bf16",
            max_sequence_length=8,
        )
    )
    got_bf16_qk = _run_token_ids(binary, runtime_root, bf16_qk_bundle, token_ids)
    assert got_bf16_qk.shape == exp_bf16_qk.shape
    assert np.isfinite(got_bf16_qk).all()
    assert float(np.max(np.abs(got_bf16_qk - exp_bf16_qk))) <= 0.1


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
def test_rotary_value_projected_embeddings_and_max_profile_length(tmp_path: Path):
    import torch

    binary, runtime_root = _runtime_paths()
    ckpt_dir = _write_synthetic_roformer(
        tmp_path / "ckpt_rv", rotary_value=True, embedding_size=8
    )
    ref = _load_validated_ref_model(ckpt_dir)

    # Exact max_sequence_length = 8 tokens (no right padding) with 2 masks
    token_ids = [2, 5, 4, 6, 7, 4, 8, 3]
    mask_positions = [2, 5]
    with torch.inference_mode():
        expected = ref(input_ids=torch.tensor([token_ids], dtype=torch.long)).logits[
            0, mask_positions
        ].numpy()

    for precision, tol in (("fp32", 1e-5), ("fp16", 0.01), ("bf16", 0.05)):
        bundle = tmp_path / f"rv-{precision}.bundle"
        build(
            BuildRequest(
                model_dir=ckpt_dir,
                output_path=bundle,
                family="roformer",
                task="masked_text_to_token_scores",
                precision=precision,
                max_sequence_length=8,
            )
        )
        actual = _run_token_ids(binary, runtime_root, bundle, token_ids)
        assert actual.shape == expected.shape
        assert float(np.max(np.abs(actual - expected))) <= tol
