# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

from families.mpt.config import MptConfig, weight_shapes
from families.mpt.graph import build_engine
from families.mpt.tests.engine import engine_logits
from families.mpt.tests.reference import logit_control


@pytest.mark.trt
@covers_variant(precision="fp32")
def test_large_hidden_states_at_both_profile_bounds():
    import torch
    from transformers import MptConfig as TransformersConfig, MptForCausalLM

    config = MptConfig(16, 2, 1, 64, 32, 47, 8, 0)
    rng = np.random.default_rng(42)
    weights = {
        name: rng.normal(0.0, 0.15, size=shape).astype(np.float32)
        for name, shape in weight_shapes(config).items()
    }
    embedding = "transformer.wte.weight"
    weights[embedding] *= 2000
    # A half-precision square in LayerNorm would overflow on these prefixes.
    assert torch.isinf(torch.from_numpy(weights[embedding][0]).half().square()).any()
    model = MptForCausalLM(
        TransformersConfig(
            d_model=config.width,
            n_heads=config.heads,
            n_layers=config.layers,
            max_seq_len=config.context,
            vocab_size=config.vocabulary,
        )
    ).eval()
    state = {name: torch.from_numpy(value) for name, value in weights.items()}
    model.load_state_dict({**state, "lm_head.weight": state[embedding]}, strict=True)
    plan = build_engine(config, weights, config.context)
    for ids in ([0], list(range(config.context))):
        with torch.inference_mode():
            expected = model(
                input_ids=torch.tensor([ids]),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1]
        actual = engine_logits(plan, ids)
        assert actual.shape == (1, config.vocabulary)
        # B200 calibration across these two prefixes: max absolute errors
        # 3.06e-5 and 6.11e-5, with tolerance ratios below 0.0031 and 0.0122.
        # Account for FP32 rounding at the scale of the high-magnitude logits.
        # The FP16-square negative control above overflows before this comparison.
        atol, rtol = 3e-4, 2e-4
        error = (actual - expected).abs()
        ratio = (error / (atol + rtol * expected.abs())).max().item()
        print(
            f"FP32 prefix length {len(ids)}: max absolute error {error.max().item():.7g}, "
            f"max tolerance ratio {ratio:.7g}"
        )
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        if len(ids) == config.context:
            _, wrong = logit_control(model, ids)
            with pytest.raises(AssertionError):
                torch.testing.assert_close(actual, wrong, atol=atol, rtol=rtol)
