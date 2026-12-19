# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata

from families.modernvbert.support import describe

CHECKPOINT_CONFIG = {
    "model_type": "modernvbert",
    "architectures": ["BiModernVBert"],
    "auto_map": {"AutoModelForMaskedLM": "modeling_vsplade.VSPLADEForMaskedLM"},
}


def test_selects_vsplade_checkpoint():
    support = describe(ModelMetadata(CHECKPOINT_CONFIG, {}))
    assert support is not None
    assert support.tasks == ("image_to_embedding", "image_text_to_embedding", "text_to_embedding")
    assert support.default_task == "image_to_embedding"
    assert support.default_precision == "bf16"


def test_rejects_generic_modernvbert_and_unrelated_backbones():
    assert describe(ModelMetadata({"model_type": "modernvbert"}, {})) is None
    wrong_backbone = {**CHECKPOINT_CONFIG, "model_type": "modernbert"}
    assert describe(ModelMetadata(wrong_backbone, {})) is None


def test_rejects_malformed_auto_map():
    for auto_map in (None, [], {"AutoModelForMaskedLM": ["VSPLADEForMaskedLM"]}):
        assert describe(ModelMetadata({**CHECKPOINT_CONFIG, "auto_map": auto_map}, {})) is None
