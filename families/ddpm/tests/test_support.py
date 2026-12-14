# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.ddpm.support import describe


def test_unconditional_ddpm_owner():
    metadata = ModelMetadata(config={"_class_name": "UNet2DModel"},
                             model_index={"_class_name": "DDPMPipeline"})
    family, support = resolve_family(metadata)
    assert family == "ddpm"
    assert support.default_task == "image_generation"
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={}, model_index={"_class_name": "DDIMPipeline"})) is None
