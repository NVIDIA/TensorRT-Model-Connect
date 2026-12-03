# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
import numpy as np
import pytest
import tensorrt as trt
from families.kolibri1.model import Graph


def test_kolibri1_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata({"model_type": "kolibri1"}, {}))
    assert family == "kolibri1"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"


def test_production_attention_scale_uses_fp32_opmath():
    class NumpyGraph(Graph):
        def __init__(self):
            pass

        def cast(self, value, dtype):
            return value.astype(np.float32 if dtype == trt.float32 else np.float16)

        def const(self, value, dtype=np.float16):
            return np.asarray(value, dtype=dtype)

        def mul(self, left, right):
            return left * right

    values = np.linspace(-16, 16, 65536, dtype=np.float32).astype(np.float16)
    expected = (values.astype(np.float32) * np.float32(128**-0.5)).astype(np.float16)
    rounded_scale = values * np.float16(128**-0.5)
    assert np.any(expected != rounded_scale), "fixture must detect a half-rounded scale"
    np.testing.assert_array_equal(NumpyGraph().scale_attention(values, 128), expected)


# The 2026-11-26 and 2026-12-01 nightlies: "The capital of Germany is" -> " Berlin.\n\n",
# then the native engine chose "The" (325) where the official FP16 model chose "We" (2380).
NATIVE_GERMANY = [5513, 275, 325, 9255, 279, 6619, 735, 9224, 275, 325, 9255, 279, 10347, 735]
REFERENCE_GERMANY = [5513, 275, 2380, 1026, 318, 3515, 262, 2554, 58, 946, 1798, 735, 262, 9255]


def _reference(ids, split_values=(17.0, 16.984375), split_ids=(2380, 325, 1, 2, 3)):
    """Reference generation whose logits at step 2 rank ``split_ids`` with ``split_values``."""
    top = [{"ids": [token, 1, 2, 3, 4], "values": [20.0, 10.0, 9.0, 8.0, 7.0]} for token in ids]
    values = list(split_values) + [9.0, 8.0, 7.0][: 5 - len(split_values)]
    top[2] = {"ids": list(split_ids), "values": values}
    return {"token_ids": list(ids), "top_logits": top}


def test_greedy_parity_accepts_equal_generations():
    from families.kolibri1.tests.parity import check_generation

    reference = _reference(REFERENCE_GERMANY)
    assert check_generation({"token_ids": REFERENCE_GERMANY}, reference) == {"split_step": None}


def test_greedy_parity_accepts_a_split_at_a_reference_near_tie():
    from families.kolibri1.tests.parity import NEAR_TIE_FP16_STEPS, check_generation, fp16_bits

    # One FP16 value apart: 17.0 and 16.984375 are adjacent in [16, 32).
    assert fp16_bits(17.0) - fp16_bits(16.984375) == 1
    split = check_generation({"token_ids": NATIVE_GERMANY}, _reference(REFERENCE_GERMANY))
    assert split == {"split_step": 2, "native_token": 325, "reference_token": 2380, "fp16_steps": 1}
    edge = 17.0 - NEAR_TIE_FP16_STEPS * 0.015625
    assert (
        check_generation(
            {"token_ids": NATIVE_GERMANY}, _reference(REFERENCE_GERMANY, (17.0, edge))
        )["fp16_steps"]
        == NEAR_TIE_FP16_STEPS
    )


def test_greedy_parity_accepts_the_measured_nightly_split():
    from families.kolibri1.tests.parity import check_generation

    # The official model's logits at the split, recorded on a GB300 with transformers 5.20.0.
    reference = _reference(
        REFERENCE_GERMANY,
        (12.8671875, 12.7578125, 12.5, 12.25, 12.0),
        (2380, 325, 1, 2, 3),
    )
    split = check_generation({"token_ids": NATIVE_GERMANY}, reference)
    assert split == {
        "split_step": 2,
        "native_token": 325,
        "reference_token": 2380,
        "fp16_steps": 14,
    }


@pytest.mark.parametrize(
    ("native", "reference", "message"),
    [
        # The native token trails the reference best by one FP16 value too many.
        (NATIVE_GERMANY, "beyond", "more than"),
        # The native token is not among the reference's best logits at the split.
        (NATIVE_GERMANY, "absent", "not in the reference top"),
        # The IDs already differ before the step whose logits would be judged.
        ([5513, 9999, 325], "near", "not in the reference top"),
        # The native generation stops before the reference.
        (REFERENCE_GERMANY[:2], "near", "stopped at step 2"),
        # A logit that the FP16 reference cannot have produced.
        (NATIVE_GERMANY, "not_fp16", "is not an FP16 value"),
        # A best logit and a native logit of different signs.
        (NATIVE_GERMANY, "signs", "differ in sign"),
    ],
)
def test_greedy_parity_rejects_other_differences(native, reference, message):
    from families.kolibri1.tests.parity import NEAR_TIE_FP16_STEPS, check_generation

    references = {
        "near": _reference(REFERENCE_GERMANY),
        "beyond": _reference(
            REFERENCE_GERMANY, (17.0, 17.0 - (NEAR_TIE_FP16_STEPS + 1) * 0.015625)
        ),
        "absent": _reference(REFERENCE_GERMANY, split_ids=(2380, 1, 2, 3, 4)),
        "not_fp16": _reference(REFERENCE_GERMANY, (17.0, 16.99)),
        "signs": _reference(REFERENCE_GERMANY, (0.0078125, -0.0078125)),
    }
    with pytest.raises(AssertionError, match=message):
        check_generation({"token_ids": native}, references[reference])
