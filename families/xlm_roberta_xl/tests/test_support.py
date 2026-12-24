# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.xlm_roberta_xl.support import describe


def test_xlm_roberta_xl_owner():
    metadata = ModelMetadata(config={"model_type": "xlm-roberta-xl", "architectures": ["XLMRobertaXLForMaskedLM"]},
                             model_index={})
    family, support = resolve_family(metadata)
    assert family == "xlm_roberta_xl"
    assert support.default_task == "encoding"
    assert support.default_precision == "fp16"
    assert describe(ModelMetadata(config={"model_type": "xlm-roberta"}, model_index={})) is None
