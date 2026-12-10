# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.llama.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_llama_declares_continuation_and_accepts_legacy_bundles():
    for name in ("llama", "LLaMA"):
        support = describe(ModelMetadata(config={"model_type": name}, model_index={}))
        assert support is not None and support.default_task == "text_continuation"
        assert support.tasks == ("text_continuation", "text_generation")
    assert describe(ModelMetadata(config={"model_type": "gpt2"}, model_index={})) is None
