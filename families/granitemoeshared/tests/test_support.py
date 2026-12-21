# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


def test_exact_checkpoint_identity():
    from families.granitemoeshared.support import describe
    from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

    metadata = ModelMetadata(
        config={"model_type": "granitemoeshared", "architectures": ["GraniteMoeSharedForCausalLM"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "granitemoeshared"
    assert describe(metadata) == support
    assert support is not None
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                config={"model_type": "granitemoe", "architectures": ["GraniteMoeForCausalLM"]},
                model_index={},
            )
        )
        is None
    )
