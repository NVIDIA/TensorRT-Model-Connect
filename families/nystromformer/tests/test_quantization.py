# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, build-time calibration and a tiny FP8 engine."""

import ml_dtypes
import numpy as np
import pytest

from families.nystromformer import quantization
from families.nystromformer.calibration_text import CALIBRATION_TEXT
from families.nystromformer.model import _build_engine
from families.nystromformer.tests.test_graph import TINY, run_plan, tiny_weights
from tools.variant_coverage import covers_variant


def test_recipe_names_the_layer_projections():
    key = quantization.input_key
    assert key("nystromformer.encoder.layer.3.attention.self.query") == "layer.3.attention.self"
    assert key("nystromformer.encoder.layer.3.attention.self.value") == "layer.3.attention.self"
    assert key("nystromformer.encoder.layer.11.intermediate.dense") == "layer.11.intermediate.dense"
    assert key("nystromformer.encoder.layer.0.output.dense") == "layer.0.output.dense"
    assert key("nystromformer.encoder.layer.0.attention.output.dense") is None
    assert key("cls.predictions.transform.dense") is None


def test_calibration_sequences_cover_short_long_and_masked_inputs():
    passages = [list(range(10, 10 + n)) for n in (30, 50, 70)]
    sequences = quantization.calibration_sequences(passages, cls=2, sep=3, mask=4, max_length=40)
    assert all(s[0] == 2 and s[-1] == 3 and 3 <= len(s) <= 40 for s in sequences)
    lengths = sorted(len(s) for s in sequences)
    assert lengths[0] == quantization.SHORT_TOKENS + 2
    assert lengths[-1] == 40
    masked = [s for s in sequences if 4 in s]
    assert len(masked) == len(sequences) // 2
    assert all(s[quantization.MASK_EVERY] == 4 for s in masked)


def test_calibration_text_is_long_enough_for_full_length_runs():
    words = sum(len(text.split()) for text in CALIBRATION_TEXT)
    assert len(CALIBRATION_TEXT) >= 20 and words > 1000


def test_weight_scale_and_round_trip():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((8, 32)).astype(np.float32)
    packed, scale = quantization.quantize_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 8


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_unusable_weights_are_refused(value):
    with pytest.raises(ValueError, match="finite, nonzero"):
        quantization.quantize_weight(np.full((4, 4), value, np.float32))


def test_missing_input_scale_is_refused():
    hook = quantization.FP8Projections({})
    with pytest.raises(ValueError, match="no input scale"):
        hook.linear(None, None, "nystromformer.encoder.layer.0.output.dense", 4)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_calibrated_fp8_engine_matches_fp16_engine():
    weights = tiny_weights()
    rng = np.random.default_rng(1)
    sequences = [[2, *rng.integers(5, TINY.vocabulary, n).tolist(), 3] for n in (4, 9, 18)]
    observer = quantization.Observer()
    plan = _build_engine(TINY, dict(weights), precision="fp16", projections=observer)
    assert len(observer.outputs) == 3 * TINY.layers
    scales = quantization.activation_scales(
        plan, list(observer.outputs), sequences, TINY.vocabulary
    )
    assert all(np.isfinite(v) and v > 0 for v in scales.values())
    ids = [2, 7, 11, 4, 19, 23, 5, 31, 3]
    fp16 = run_plan(_build_engine(TINY, dict(weights), precision="fp16"), ids)
    fp8 = run_plan(
        _build_engine(
            TINY,
            dict(weights),
            precision="fp16",
            projections=quantization.FP8Projections(scales),
        ),
        ids,
    )
    under = run_plan(
        _build_engine(
            TINY,
            dict(weights),
            precision="fp16",
            projections=quantization.FP8Projections({k: v * 0.05 for k, v in scales.items()}),
        ),
        ids,
    )

    def cosine(x):
        return (
            (x * fp16).sum(-1) / np.linalg.norm(x, axis=-1) / np.linalg.norm(fp16, axis=-1)
        ).min()

    assert np.isfinite(fp8).all()
    # Random tiny weights: calibrated scales stay close, under-scaled inputs clip.
    assert cosine(fp8) > 0.98
    assert cosine(under) < cosine(fp8)
