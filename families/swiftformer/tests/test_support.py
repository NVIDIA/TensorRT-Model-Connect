# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata


def test_resolves_classification_only():
    from families.swiftformer.support import describe

    metadata = {"model_type": "swiftformer", "architectures": ["SwiftFormerForImageClassification"]}
    support = describe(ModelMetadata(metadata, {}))
    assert support is not None
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp32"
    metadata["architectures"] = ["SwiftFormerModel"]
    assert describe(ModelMetadata(metadata, {})) is None
