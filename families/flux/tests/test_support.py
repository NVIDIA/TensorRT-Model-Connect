# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from families.flux.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_flux_checkpoint_classes_and_build_selectors():
    for cls in ("FluxPipeline", "Flux2Pipeline", "Flux2KleinPipeline"):
        support = describe(ModelMetadata({}, {"_class_name": cls}))
        assert support is not None and support.default_task == "text_to_image"
        assert ("batch_text_to_image" in support.tasks) == (cls == "FluxPipeline")
        assert {"text_to_image", "image_generation", "image_generation_batch"} <= set(support.tasks)
    assert describe(ModelMetadata({}, {"_class_name": "Flux3Pipeline"})) is None
