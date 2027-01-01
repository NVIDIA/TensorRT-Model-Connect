# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight quantization, calibration data, and tiny FP8 engines."""

import numpy as np
import pytest
import torch

from families.cpmant import quantization
from families.cpmant.checkpoint import Config
from families.cpmant.quantization import (
    FP8_E4M3_MAX,
    MIN_SCALE,
    calibration_sequences,
    input_names,
    input_scale,
    quantize_weight,
)
from families.cpmant.tests.test_engine import (
    CAPACITY,
    PREFIX,
    TINY,
    Runner,
    _request,
    random_weights,
)


def test_weight_scale_and_round_trip():
    rng = np.random.default_rng(1)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    # E4M3 keeps three mantissa bits: relative error at most 1/16 above the subnormals.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    assert np.abs(restored).max() == pytest.approx(np.abs(weight).max(), rel=1e-6)


@pytest.mark.parametrize("value", [0.0, np.nan, np.inf])
def test_unusable_weights_are_refused(value):
    with pytest.raises(ValueError, match="finite, positive"):
        quantize_weight(np.full((4, 4), value, dtype=np.float32))


def test_input_scale():
    assert input_scale(448.0) == pytest.approx(1.0)
    assert input_scale(1e-9) == MIN_SCALE
    for amax in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="unusable input maximum"):
            input_scale(amax)


def test_input_names_cover_every_layer():
    names = input_names(3)
    assert len(names) == 12 and len(set(names)) == 12
    assert names[0] == "encoder.layers.0.self_att.self_attention.project_qkv"
    assert names[-1] == "encoder.layers.2.ffn.ffn.w_out"


class _Tokenizer:
    """Stands in for CpmAntTokenizer: BOS then one ID per character."""

    def encode(self, text):
        return [6] + [10 + ord(character) % 1000 for character in text]


def test_calibration_sequences_paragraphs_and_windows():
    paragraphs = quantization._paragraphs()
    assert len(paragraphs) >= 20
    sequences = calibration_sequences(_Tokenizer(), 1000)
    assert sequences == calibration_sequences(_Tokenizer(), 1000)
    assert len(sequences) > len(paragraphs)
    assert all(ids[0] == 6 and len(ids) <= 1000 for ids in sequences)
    windows = sequences[len(paragraphs) :]
    assert all(len(ids) >= quantization.MIN_WINDOW for ids in windows)
    # Short engines still get every paragraph, truncated.
    short = calibration_sequences(_Tokenizer(), 40)
    assert all(len(ids) <= 40 for ids in short)
    with pytest.raises(ValueError, match="at least one token"):
        calibration_sequences(_Tokenizer(), 0)


def test_fp8_requires_fp16():
    from families.cpmant.model import build

    with pytest.raises(ValueError, match="--precision fp16"):
        build(_request(precision="fp32", quantization="fp8"), None)
    with pytest.raises(ValueError, match="unquantized or with --quantization fp8"):
        build(_request(quantization="nvfp4"), None)


def test_graph_refuses_scales_outside_the_recipe():
    from families.cpmant.graph import build_engine

    config = Config.from_dict(TINY)
    weights = random_weights(config)
    with pytest.raises(ValueError, match="build in fp16"):
        build_engine(config, weights, capacity=CAPACITY, verbose=False, observe=True)
    with pytest.raises(ValueError, match="do not match"):
        build_engine(
            config,
            weights,
            capacity=CAPACITY,
            verbose=False,
            precision="fp16",
            input_scales={"encoder.layers.0.lm_head": 1.0},
        )


def test_tiny_fp8_engine_from_observed_scales():
    import tensorrt as trt

    from families.cpmant.graph import build_engine

    config = Config.from_dict(TINY)
    weights = random_weights(config)
    plan = build_engine(
        config, weights, capacity=CAPACITY, verbose=False, precision="fp16", observe=True
    )
    sequences = [PREFIX, [6, 20, 21]]
    logger = trt.Logger(trt.Logger.WARNING)
    amax = quantization._observe(plan, config, CAPACITY, sequences, logger)
    names = input_names(config.num_hidden_layers)
    assert set(amax) == set(names) and all(value > 0 for value in amax.values())
    scales = {name: input_scale(amax[name]) for name in names}

    reference = Runner(
        build_engine(config, weights, capacity=CAPACITY, verbose=False, precision="fp16"),
        config,
        CAPACITY,
    )
    fp8 = Runner(
        build_engine(
            config,
            weights,
            capacity=CAPACITY,
            verbose=False,
            precision="fp16",
            input_scales=scales,
        ),
        config,
        CAPACITY,
    )
    expected = np.stack(reference.generate(PREFIX, 3))
    actual = np.stack(fp8.generate(PREFIX, 3))
    assert np.isfinite(actual).all()
    spread = np.abs(expected).max()
    assert np.abs(actual - expected).max() < 0.25 * spread
    # Under-scaled inputs clip: the error grows.
    broken = Runner(
        build_engine(
            config,
            weights,
            capacity=CAPACITY,
            verbose=False,
            precision="fp16",
            input_scales={name: scale * 0.1 for name, scale in scales.items()},
        ),
        config,
        CAPACITY,
    )
    clipped = np.stack(broken.generate(PREFIX, 3))
    assert np.abs(clipped - expected).max() > np.abs(actual - expected).max()
