# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.rfd4_proteina.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_exact_pipeline_resolves_to_molecular_structure_decoder():
    metadata = ModelMetadata({}, {"_class_name": "RFD4ProteinaPipeline"})
    family, support = resolve_family(metadata)
    assert family == "rfd4_proteina" and support.default_task == "molecular_document_to_structure"
    assert describe(ModelMetadata({}, {"_class_name": "OtherPipeline"})) is None
