# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from tensorrt_model_connect.model_support import load_model_metadata, resolve_family


def stage_pipeline(root: Path, pipeline: str = "Cosmos2_5_TransferPipeline") -> None:
    (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline}))


def test_transfer_pipeline_resolves_through_shared_metadata(tmp_path):
    stage_pipeline(tmp_path)

    family, support = resolve_family(load_model_metadata(tmp_path))

    assert family == "cosmos2_5"
    assert support.tasks == ("video_text_to_video_edit",)
    assert support.default_task == "video_text_to_video_edit"
    assert support.default_precision == "bf16"


def test_predict_pipeline_is_not_transfer(tmp_path):
    from families.cosmos2_5.support import describe

    stage_pipeline(tmp_path, "Cosmos2_5_PredictBasePipeline")

    assert describe(load_model_metadata(tmp_path)) is None
