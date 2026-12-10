# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the published AuraFlow UMT5 embedding into the reference pipeline."""


def load_text_encoder(directory):
    from transformers import UMT5EncoderModel

    # The checkpoint stores only shared.weight. Its legacy config disables
    # tying, which would leave encoder.embed_tokens.weight newly initialized.
    encoder, loading = UMT5EncoderModel.from_pretrained(
        directory,
        dtype="float32",
        local_files_only=True,
        use_safetensors=True,
        tie_word_embeddings=True,
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"AuraFlow reference text encoder did not load every weight: {loading}")
    return encoder
