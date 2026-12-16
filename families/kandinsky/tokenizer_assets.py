# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize the effective tokenizer configurations used by the reference."""

def load_tokenizers(decoder, prior):
    from transformers import CLIPTokenizerFast, XLMRobertaTokenizer

    xlm = XLMRobertaTokenizer.from_pretrained(decoder / "tokenizer", local_files_only=True)
    clip = CLIPTokenizerFast.from_pretrained(prior / "tokenizer", local_files_only=True)
    return xlm, clip
