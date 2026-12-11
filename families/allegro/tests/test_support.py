# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from tensorrt_model_connect.model_support import load_model_metadata, resolve_family


def test_allegro_claims_the_text_to_video_task(tmp_path):
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "AllegroPipeline"}), encoding="utf-8"
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "allegro"
    assert support.tasks == ("text_to_video",)
    assert support.default_task == "text_to_video"
    assert support.default_precision == "bf16"


def test_allegro_rejects_other_pipelines():
    from families.allegro.support import describe
    from tensorrt_model_connect.model_support import ModelMetadata

    assert describe(ModelMetadata({}, {"_class_name": "AllegroTI2VPipeline"})) is None
