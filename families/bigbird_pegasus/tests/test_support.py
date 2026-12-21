# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.bigbird_pegasus.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_bigbird_pegasus_resolves_to_encoder_features():
    metadata = ModelMetadata(
        {
            "model_type": "bigbird_pegasus",
            "architectures": ["BigBirdPegasusForConditionalGeneration"],
        },
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "bigbird_pegasus"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(dict(metadata.config, model_type="pegasus"), {})) is None
