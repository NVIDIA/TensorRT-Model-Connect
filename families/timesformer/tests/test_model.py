# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_video_classification_owner():
    metadata = ModelMetadata(
        config={
            "model_type": "timesformer",
            "architectures": ["TimesformerForVideoClassification"],
        },
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "timesformer"
    assert support.tasks == ("video_classification",)
    assert support.default_precision == "fp16"


def test_base_checkpoint_is_not_claimed():
    from families.timesformer.support import describe

    for architecture in ("TimesformerModel", "VivitForVideoClassification"):
        metadata = ModelMetadata(
            config={"model_type": "timesformer", "architectures": [architecture]}, model_index={}
        )
        assert describe(metadata) is None
    assert describe(ModelMetadata(config={"model_type": "timesformer"}, model_index={})) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_frames", 8.0),
        ("qkv_bias", 1),
        ("attention_type", "joint_space_time"),
        ("layer_norm_eps", float("nan")),
        ("hidden_act", "gelu_fast"),
    ],
)
def test_rejects_unsupported_config(field, value):
    from families.timesformer.model import CONFIG, validate_config

    config = {
        **CONFIG,
        "architectures": ["TimesformerForVideoClassification"],
        "id2label": {str(i): f"action {i}" for i in range(400)},
        field: value,
    }
    with pytest.raises(ValueError, match=field):
        validate_config(config)


def test_rejects_incorrect_checkpoint_weight_dtype_and_shape():
    import torch

    from families.timesformer.model import validate_tensor

    key = "classifier.weight"
    assert tuple(validate_tensor(key, torch.ones(2, 3), (2, 3)).shape) == (2, 3)
    with pytest.raises(ValueError, match="classifier.weight"):
        validate_tensor(key, torch.ones(3, 2), (2, 3))
    with pytest.raises(ValueError, match="classifier.weight"):
        validate_tensor(key, torch.ones(2, 3, dtype=torch.float16), (2, 3))
    with pytest.raises(ValueError, match="classifier.weight"):
        validate_tensor(key, torch.full((2, 3), float("inf")), (2, 3))


def test_rejects_unsupported_preprocessing():
    from families.timesformer.model import PROCESSOR, validate_processor

    validate_processor(PROCESSOR)
    with pytest.raises(ValueError, match="image_std"):
        validate_processor({**PROCESSOR, "image_std": [0.225, 0.225, float("inf")]})
    with pytest.raises(ValueError, match="do_resize"):
        validate_processor({**PROCESSOR, "do_resize": 1})


def test_model_configuration_uses_pinned_reference_defaults():
    from transformers import TimesformerConfig

    from families.timesformer.model import CONFIG, validate_config

    # Metadata remains necessary for ownership. The checkpoint tensor loader
    # independently checks FP32 storage.
    abbreviated = {
        "model_type": "timesformer",
        "architectures": ["TimesformerForVideoClassification"],
        "id2label": {str(i): f"action {i}" for i in range(400)},
    }
    upstream = TimesformerConfig().to_dict()
    for key in CONFIG.keys() - {"torch_dtype"}:
        assert CONFIG[key] == upstream[key]
    validate_config(abbreviated)
    with pytest.raises(ValueError, match="num_frames"):
        validate_config({**abbreviated, "num_frames": None})


def test_rejects_unsupported_precision(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.timesformer.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "timesformer", "video_classification", "bf16"
    )
    with pytest.raises(ValueError, match="FP16 or FP32"):
        build(request, None)


@pytest.mark.parametrize(("field", "value"), [("max_batch_size", True), ("image_height", 224.0)])
def test_rejects_noninteger_build_options(tmp_path, field, value):
    from tensorrt_model_connect import BuildRequest

    from families.timesformer.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "model.bundle",
        "timesformer",
        "video_classification",
        "fp32",
        **{field: value},
    )
    with pytest.raises(ValueError, match=field):
        build(request, None)


def test_processor_default_fields_and_required_normalization():
    from families.timesformer.model import PROCESSOR, validate_processor

    normalization = {key: PROCESSOR[key] for key in ("image_mean", "image_std")}
    validate_processor(normalization)
    for field in normalization:
        with pytest.raises(ValueError, match=field):
            validate_processor({key: value for key, value in normalization.items() if key != field})
    with pytest.raises(ValueError, match="do_center_crop"):
        validate_processor({**normalization, "do_center_crop": None})
