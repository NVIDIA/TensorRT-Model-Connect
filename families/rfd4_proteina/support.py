# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.pipeline_class == "RFD4ProteinaPipeline":
        return FamilySupport(
            ("molecular_document_to_structure",), "molecular_document_to_structure", "fp32"
        )
    return None
