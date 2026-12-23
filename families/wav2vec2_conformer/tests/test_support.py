# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.wav2vec2_conformer.support import describe


def test_conformer_owner():
    metadata = ModelMetadata(config={"model_type": "wav2vec2-conformer", "architectures": ["Wav2Vec2ConformerForCTC"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "wav2vec2_conformer"
    assert support.default_task == "transcription"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "wav2vec2"}, model_index={})) is None
