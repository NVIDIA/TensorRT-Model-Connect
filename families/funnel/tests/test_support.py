# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.funnel.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_full_encoder_and_decoder_resolve_to_token_features():
    metadata = ModelMetadata({"model_type": "funnel", "architectures": ["FunnelModel"]}, {})
    family, support = resolve_family(metadata)
    assert family == "funnel"
    assert support.default_task == "text_to_token_features"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata({"model_type": "funnel", "architectures": ["FunnelForPreTraining"]}, {})
        )
        is None
    )
