# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny FlexOlmo checkpoint through the bf16 and fp32 block engines against transformers."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from families.flex_olmo import model  # noqa: E402
from families.flex_olmo.checkpoint import Config, Weights, read_object  # noqa: E402
from families.flex_olmo.tests.engine_steps import teacher_forced_logits  # noqa: E402

LENGTH = 16


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """A random FP32 checkpoint in the original layout (one tensor per expert projection)."""
    from transformers import FlexOlmoConfig, FlexOlmoForCausalLM

    config = FlexOlmoConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=3,
        num_experts_per_tok=3,
        max_position_embeddings=1024,
        initializer_range=0.1,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
    )
    torch.manual_seed(0)
    reference = FlexOlmoForCausalLM(config).eval()
    directory = tmp_path_factory.mktemp("flex_olmo_tiny")
    reference.save_pretrained(directory)
    # Write the RoPE base the way the published checkpoint does (rope_theta, no rope_parameters).
    saved = json.loads((directory / "config.json").read_text())
    saved["rope_theta"] = (saved.pop("rope_parameters", None) or {}).get("rope_theta", 500000)
    (directory / "config.json").write_text(json.dumps(saved))
    from safetensors import safe_open

    with safe_open(str(directory / "model.safetensors"), "pt") as handle:
        assert "model.layers.0.mlp.experts.2.down_proj.weight" in handle.keys()
    return directory


def plans(directory: Path, precision: str, quant=None) -> dict[str, bytes]:
    """Every block plan and the head plan of ``directory``, built in memory."""
    config = Config.from_metadata(read_object(directory / "config.json"))
    sections = {}

    class Writer:
        @contextlib.contextmanager
        def open_section(self, name):
            buffer = io.BytesIO()
            yield buffer
            sections[name] = buffer.getvalue()

    tables = model.rotary_tables(LENGTH, config.dim, config.theta)
    options = (
        {"precision": precision} if quant is None else {"precision": precision, "quant": quant}
    )
    with Weights(directory, config) as weights:
        for index in range(config.layers):
            model._build_plan(
                trt,
                Writer(),
                f"block_{index}.plan",
                config,
                weights,
                LENGTH,
                False,
                index,
                tables=tables,
                **options,
            )
        model._build_plan(trt, Writer(), "head.plan", config, weights, LENGTH, False, **options)
        embedding = weights["model.embed_tokens.weight"]
    sections["embedding"] = embedding
    return sections


def decode(sections, tokens: list[int]) -> torch.Tensor:
    plans = {name: value for name, value in sections.items() if name.endswith(".plan")}
    return teacher_forced_logits(plans, sections["embedding"], [tokens])[0]


def reference_logits(directory: Path, tokens: list[int]) -> torch.Tensor:
    from transformers import FlexOlmoForCausalLM

    reference = FlexOlmoForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager"
    ).eval()
    with torch.no_grad():
        return reference(input_ids=torch.tensor([tokens])).logits[0].float()


def test_bf16_bits_round_to_nearest_even():
    values = np.array(
        [1.0, -2.5, 1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, 3.0e38, 1e-40], dtype=np.float32
    )
    restored = (model.bf16_bits(values).astype(np.uint32) << 16).view(np.float32)
    expected = torch.from_numpy(values).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(restored, expected)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tiny_engine_matches_transformers(checkpoint, precision):
    if not torch.cuda.is_available():
        pytest.skip("the engine test needs a CUDA GPU")
    tokens = np.random.default_rng(1).integers(0, 512, LENGTH).tolist()
    expected = reference_logits(checkpoint, tokens)
    sections = plans(checkpoint, precision)
    logits = decode(sections, tokens)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=-1)
    error = (logits - expected).abs().max() / expected.abs().max()
    if precision == "fp32":
        assert float(cosine.min()) > 0.99999 and float(error) < 1e-3
        assert (logits.argmax(-1) == expected.argmax(-1)).all()
    else:
        assert float(cosine.min()) > 0.999 and float(error) < 0.05
        assert (logits.argmax(-1) == expected.argmax(-1)).float().mean() >= 0.9
    # bf16 plans hold half the weight bytes of fp32 plans.
    size = sum(len(sections[name]) for name in sections if name.endswith(".plan"))
    params = 2 * (4 * 256 * 256 + 3 * 3 * 256 * 512) + 512 * 256
    assert size < (2.6 if precision == "bf16" else 4.6) * params


def test_tiny_fp8_engine_runs_fp8_gemms(checkpoint):
    if not torch.cuda.is_available():
        pytest.skip("the engine test needs a CUDA GPU")
    from transformers import FlexOlmoForCausalLM

    from families.flex_olmo import calibrate_scales, quantization

    config = Config.from_metadata(read_object(checkpoint / "config.json"))
    rng = np.random.default_rng(2)
    calibration = [rng.integers(0, 512, 32).tolist() for _ in range(4)]
    hf = FlexOlmoForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager"
    ).eval()
    scales = calibrate_scales.scales_from_amax(
        config, calibrate_scales.record_amax(hf, calibration)
    )
    quant = quantization.QuantContext(
        {name: value for name, value in scales.items() if value is not None}
    )
    tokens = rng.integers(0, 512, LENGTH).tolist()
    expected = reference_logits(checkpoint, tokens)
    sections = plans(checkpoint, "bf16", quant)
    inspector = (
        trt.Runtime(trt.Logger(trt.Logger.ERROR))
        .deserialize_cuda_engine(sections["block_0.plan"])
        .create_engine_inspector()
    )
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in layers or "Float8" in layers or "e4m3" in layers.lower()
    head = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(sections["head.plan"])
    assert (
        "e4m3"
        not in head.create_engine_inspector()
        .get_engine_information(trt.LayerInformationFormat.JSON)
        .lower()
    )
    logits = decode(sections, tokens)
    assert torch.isfinite(logits).all()
    cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=-1)
    assert float(cosine.mean()) > 0.98
