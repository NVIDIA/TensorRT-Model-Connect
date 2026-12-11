# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.helios.support import describe


def metadata(pipeline="HeliosPipeline", scheduler="HeliosScheduler"):
    return ModelMetadata(
        config={},
        model_index={
            "_class_name": pipeline,
            "scheduler": ["diffusers", scheduler],
            "text_encoder": ["transformers", "UMT5EncoderModel"],
            "tokenizer": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "HeliosTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLWan"],
        },
    )


def test_base_pipeline_resolves_to_video_continuation():
    family, support = resolve_family(metadata())
    assert family == "helios"
    assert support.tasks == ("video_text_to_future_video",)
    assert support.default_task == "video_text_to_future_video"
    assert support.default_precision == "bf16"


def test_pyramid_and_distilled_pipelines_are_outside_base_support():
    assert describe(metadata(pipeline="HeliosPyramidPipeline")) is None
    assert describe(metadata(scheduler="HeliosDMDScheduler")) is None
