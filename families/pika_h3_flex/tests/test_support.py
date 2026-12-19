# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from families.pika_h3_flex.support import describe
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family


def test_pika_h3_flex_checkpoint_has_one_owner(tmp_path):
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"PikaH3FlexModularPipeline"}', encoding="utf-8"
    )
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "pika_h3_flex"
    assert support.tasks == ("text_to_audio_video",)
    assert support.default_task == "text_to_audio_video"
    assert support.default_precision == "bf16"


def test_pika_h3_flex_discovery_falls_back_to_supplemental_modular_identity(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"other_model"}', encoding="utf-8")
    (tmp_path / "modular_model_index.json").write_text(
        '{"_class_name":"PikaH3FlexModularPipeline"}', encoding="utf-8"
    )
    metadata = load_model_metadata(tmp_path)
    assert describe(metadata) is None
    family, _ = resolve_family(metadata)
    assert family == "pika_h3_flex"
    assert resolve_family(metadata, "pika_h3_flex")[0] == "pika_h3_flex"
