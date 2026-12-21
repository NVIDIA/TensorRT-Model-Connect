# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-checkpoint checks for dense/full and MoE/sliding Flint layers."""

import numpy as np
import pytest

from families.flint.tests.inputs import checkpoint_dir


def assert_layer_output(name, predicted, reference):
    predicted = predicted.astype(np.float32)
    reference = reference.astype(np.float32)
    assert predicted.shape == reference.shape
    assert np.isfinite(predicted).all()

    def compare(label, actual, expected):
        relative = float(
            np.linalg.norm((actual - expected).ravel())
            / max(np.linalg.norm(expected.ravel()), 1e-12)
        )
        print(f"Flint {label}: relative_l2={relative:.8g}", flush=True)
        assert relative < 0.03

    compare(name, predicted, reference)
    if name in {"present_k", "present_v"}:
        compare(name + " new position", predicted[:, -1:, :], reference[:, -1:, :])


def expert_inputs(weights, config, layer):
    """The layer's expert stacks as engine inputs, from the bundle section order."""
    import ml_dtypes
    from families.flint.graph import EXPERT_INPUTS, expert_shape
    from families.flint.model import expert_names

    names = expert_names(config, layer)
    if not names:
        return {}
    per_input = len(names) // len(EXPERT_INPUTS)
    result = {}
    for index, (name, projection) in enumerate(EXPERT_INPUTS):
        chunks = []
        for tensor in names[index * per_input : (index + 1) * per_input]:
            with weights.view(tensor) as view:
                chunks.append(np.frombuffer(view, dtype=np.uint16).copy())
        stack = np.concatenate(chunks).view(ml_dtypes.bfloat16)
        result[name] = stack.reshape(expert_shape(config, projection))
    return result


def layer_case(layer, rows):
    import ml_dtypes
    import torch
    from families.flint.config import Config
    from families.flint.weights import Weights
    from families.flint.reference.equations import Reference

    torch.set_num_threads(8)
    root = checkpoint_dir()
    config = Config.load(root)
    weights = Weights(root)
    rng = np.random.default_rng(20261110)
    hidden = rng.normal(0, 0.2, (rows, config.hidden_size)).astype(ml_dtypes.bfloat16)
    cache_shape = (config.num_key_value_heads, 4, config.head_dim)
    k = rng.normal(0, 0.2, cache_shape).astype(ml_dtypes.bfloat16)
    v = rng.normal(0, 0.2, cache_shape).astype(ml_dtypes.bfloat16)

    def tensor(a):
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)

    # Column 0 is the masked dummy slot; rows are positions 3, 4, ...
    reference, cache_k, cache_v, outputs = Reference(root), tensor(k), tensor(v), []
    for row in range(rows):
        mask = np.zeros((1, 1, cache_k.shape[1] + 1), dtype=np.float32)
        mask[..., 0] = -1e30
        out, cache_k, cache_v = reference.layer(
            layer, tensor(hidden[row : row + 1]), cache_k, cache_v, torch.from_numpy(mask), 3 + row
        )
        outputs.append(out)
    expected = (torch.cat(outputs), cache_k, cache_v)
    inputs = {"hidden": hidden, "past_k": k, "past_v": v, **expert_inputs(weights, config, layer)}
    return config, weights, inputs, expected


@pytest.mark.gpu
@pytest.mark.parametrize("layer", [0, 2, 5])
def test_checkpoint_layer(layer):
    from families.flint.model import engine
    from families.flint.tests.gpu_runner import run

    config, weights, inputs, expected = layer_case(layer, 1)
    plan = engine(weights, config, layer, 1024)
    mask = np.zeros((1, 1, 5), dtype=np.float32)
    mask[..., 0] = -1e30
    actual = run(plan, {**inputs, "mask": mask, "position": np.array([3], dtype=np.int32)})
    for name, reference in zip(("hidden_out", "present_k", "present_v"), expected):
        assert_layer_output(name, actual[name], reference.float().numpy())


@pytest.mark.gpu
@pytest.mark.parametrize("layer", [0, 2, 5])
def test_checkpoint_prefill_layer(layer):
    """Prompt rows in one prefill call equal one-token reference steps."""
    from families.flint.model import engine
    from families.flint.tests.gpu_runner import run

    rows = 6
    config, weights, inputs, expected = layer_case(layer, rows)
    plan = engine(weights, config, layer, 1024, prefill_rows=16)
    # Row t (position 3 + t) sees the three real cache rows and rows up to t.
    mask = np.where(np.arange(4 + rows)[None] <= 4 + np.arange(rows)[:, None], 0, -1e30)
    mask[:, 0] = -1e30
    actual = run(
        plan,
        {
            **inputs,
            "mask": mask[None].astype(np.float32),
            "position": np.arange(3, 3 + rows, dtype=np.int32),
        },
    )
    for name, reference in zip(("hidden_out", "present_k", "present_v"), expected):
        assert_layer_output(name, actual[name], reference.float().numpy())
