# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.flava.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_contrastive_checkpoint_resolves_to_image_embeddings():
    family, support = resolve_family(
        ModelMetadata({"model_type": "flava", "architectures": ["FlavaForPreTraining"]}, {})
    )
    assert family == "flava"
    assert support.default_task == "image_to_embedding"
    assert support.default_precision == "fp32"
    assert (
        describe(ModelMetadata({"model_type": "flava", "architectures": ["FlavaTextModel"]}, {}))
        is None
    )
