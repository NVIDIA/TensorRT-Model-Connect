# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_krea2_pipeline_has_one_owner():
    family, support = resolve_family(ModelMetadata({}, {"_class_name": "Krea2Pipeline"}))
    assert family == "krea2"
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"
