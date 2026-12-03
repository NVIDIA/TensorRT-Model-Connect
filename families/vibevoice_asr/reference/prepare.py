# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch the pinned tokenizer the VibeVoice-ASR bundle builder reads offline."""

from huggingface_hub import snapshot_download

from families.vibevoice_asr.model import TOKENIZER_FILES, TOKENIZER_REPOSITORY, TOKENIZER_REVISION


if __name__ == "__main__":
    snapshot_download(TOKENIZER_REPOSITORY, revision=TOKENIZER_REVISION, allow_patterns=TOKENIZER_FILES)
