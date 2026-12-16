# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Greedy token parity between the native engine and the official FP16 model.

The native TensorRT engine and the official model compute the logits with
different FP16 kernels. Where two tokens are nearly tied, either can win, and
greedy decoding then follows a different text. A generation therefore matches
when its token IDs equal the reference's, or when the two part at a near-tie of
the reference: the IDs agree before the first differing step, and at that step
the native token's reference logit is at most ``NEAR_TIE_FP16_STEPS`` FP16
values below the reference's best. Later steps are not comparable.
"""

from __future__ import annotations

import math
import struct

# At the third step of "The capital of Germany is", where the 2026-11-26 and 2026-12-01
# nightlies split, the official FP16 model (transformers 5.20.0, GB300) ranks "We" (2380,
# 12.8671875) 14 FP16 values above the native "The" (325, 12.7578125). The case's other steps
# are at least 34 values apart. 16 FP16 values are the two BF16 values that vibevoice_asr
# measured as native logit noise.
NEAR_TIE_FP16_STEPS = 16


def fp16_bits(value: float) -> int:
    """The FP16 bit pattern of a logit that the reference produced in FP16."""
    bits = struct.unpack("<H", struct.pack("<e", value))[0]
    assert struct.unpack("<e", struct.pack("<H", bits))[0] == value, f"{value} is not an FP16 value"
    return bits


def fp16_steps(best: float, value: float) -> int:
    """How many FP16 values ``value`` lies below ``best``; both finite, of one sign."""
    assert math.isfinite(best) and math.isfinite(value), f"logits {best} and {value}"
    # With one sign, consecutive FP16 values have consecutive bit patterns.
    assert (best >= 0) == (value >= 0), f"logits {best} and {value} differ in sign"
    return abs(fp16_bits(best) - fp16_bits(value))


def first_difference(native: list[int], reference: list[int]) -> int | None:
    """The first step at which the IDs differ, or where the shorter list ends."""
    for index, (left, right) in enumerate(zip(native, reference)):
        if left != right:
            return index
    return None if len(native) == len(reference) else min(len(native), len(reference))


def check_generation(native: dict, reference: dict) -> dict:
    """Assert that one native generation matches the reference, and describe how.

    ``native`` holds ``token_ids``; ``reference`` holds ``token_ids`` and
    ``top_logits``, the reference's best logits (``ids``, ``values``) at each step.
    """
    native_ids, reference_ids = native["token_ids"], reference["token_ids"]
    step = first_difference(native_ids, reference_ids)
    if step is None:
        return {"split_step": None}
    assert step < len(native_ids), (
        f"native generation stopped at step {step}, before the reference: "
        f"{native_ids} != {reference_ids}"
    )
    assert step < len(reference["top_logits"]), (
        f"the reference recorded no logits at step {step}: {native_ids} != {reference_ids}"
    )
    choice, top = native_ids[step], reference["top_logits"][step]
    assert choice in top["ids"], (
        f"step {step}: native token {choice} is not in the reference top {len(top['ids'])} "
        f"{top['ids']}: {native_ids} != {reference_ids}"
    )
    best, value = top["values"][0], top["values"][top["ids"].index(choice)]
    distance = fp16_steps(best, value)
    assert distance <= NEAR_TIE_FP16_STEPS, (
        f"step {step}: native token {choice} trails the reference token {top['ids'][0]} by "
        f"{distance} FP16 values ({value} < {best}), more than {NEAR_TIE_FP16_STEPS}: "
        f"{native_ids} != {reference_ids}"
    )
    return {
        "split_step": step,
        "native_token": choice,
        "reference_token": top["ids"][0],
        "fp16_steps": distance,
    }
