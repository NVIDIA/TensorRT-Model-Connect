# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for roberta."""

from tensorrt_model_connect.model_support import family_support


_roberta = family_support(
    model_types=("camembert", "roberta", "xlm-roberta"),
    tasks=("embedding", "encoding"),
    default_task="encoding",
)

_data2vec_text = family_support(
    model_types=("data2vec-text",),
    architectures=("Data2VecTextModel",),
    tasks=("encoding",),
    default_task="encoding",
)


def describe(metadata):
    # Data2VecText uses the same absolute-position, post-norm encoder as
    # RoBERTa. Its published base checkpoint has no task head.
    return _data2vec_text(metadata) or _roberta(metadata)
