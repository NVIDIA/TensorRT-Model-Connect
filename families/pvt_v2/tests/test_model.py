# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.pvt_v2.model import processor_config


def processor_metadata():
    return {
        "size": {"height": 224, "width": 224},
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "resample": 2,
        "rescale_factor": 1 / 255,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }


def test_processor_config_keeps_pixel_contract():
    runtime = processor_config(processor_metadata())
    assert runtime["image_size"] == 224
    assert runtime["num_classes"] == 1000
    assert runtime["resample"] == 2
    assert runtime["image_mean"] == pytest.approx([0.485, 0.456, 0.406])
    assert runtime["image_std"] == pytest.approx([0.229, 0.224, 0.225])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("do_resize", 1),
        ("size", {"height": 224.0, "width": 224}),
        ("size", {"height": 224, "width": 223}),
        ("resample", 3),
        ("image_std", [-0.1, 0.2, 0.3]),
        ("image_std", [1e-60, 0.2, 0.3]),
        ("image_mean", [0.4, float("nan"), 0.2]),
    ],
)
def test_processor_config_rejects_incompatible_values(field, value):
    with pytest.raises(ValueError):
        processor_config({**processor_metadata(), field: value})


@pytest.mark.parametrize(("invalid_dtype", "invalid_shape"), [(True, False), (False, True)])
def test_checkpoint_rejects_invalid_spatial_reduction_tensor(tmp_path, invalid_dtype, invalid_shape):
    import numpy as np
    from safetensors.numpy import save_file

    from families.pvt_v2.model import checkpoint_shapes, load_weights

    weights = {name: np.zeros(shape, dtype=np.float32) for name, shape in checkpoint_shapes().items()}
    name = "pvt_v2.encoder.layers.0.blocks.0.attention.spatial_reduction.weight"
    assert weights[name].shape == (32, 32, 8, 8)
    if invalid_dtype:
        weights[name] = weights[name].astype(np.float16)
    if invalid_shape:
        weights[name] = weights[name][:, :, :7, :].copy()
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    with pytest.raises(ValueError, match="spatial_reduction.weight"):
        load_weights(path)


def test_builder_accepts_pinned_topology_defaults():
    from families.pvt_v2.model import validate_config

    validate_config({
        "model_type": "pvt_v2",
        "architectures": ["PvtV2ForImageClassification"],
        "num_labels": 1000,
    })


@pytest.mark.parametrize(("field", "value"), [("num_channels", 3.0), ("hidden_sizes", None),
                                               ("depths", [2.0, 2, 2, 2]), ("linear_attention", True)])
def test_explicit_incompatible_topology_is_rejected(field, value):
    from families.pvt_v2.model import validate_config

    config = {
        "model_type": "pvt_v2", "architectures": ["PvtV2ForImageClassification"], "num_labels": 1000,
        field: value,
    }
    with pytest.raises(ValueError, match=field):
        validate_config(config)
