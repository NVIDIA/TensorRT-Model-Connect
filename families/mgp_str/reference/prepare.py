# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefetch the GPT-2 and BERT subword tokenizer files used by MGP-STR."""

from families.mgp_str.model import BPE_REPOSITORY, BPE_REVISION, WP_REPOSITORY, WP_REVISION

BPE_TOKENIZER_FILES = (
    "config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
)
WP_TOKENIZER_FILES = (
    "config.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
)

PINNED_EXTERNAL_FILE_SHA256 = {
    "gpt2/config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "gpt2/vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "gpt2/merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "gpt2/tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "gpt2/tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "bert/config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "bert/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "bert/tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "bert/tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
}

EXPECTED_EXTERNAL_FILES = [
    *(
        {
            "path": f"gpt2/{fn}",
            "url": f"https://huggingface.co/{BPE_REPOSITORY}/resolve/{BPE_REVISION}/{fn}",
        }
        for fn in BPE_TOKENIZER_FILES
    ),
    *(
        {
            "path": f"bert/{fn}",
            "url": f"https://huggingface.co/{WP_REPOSITORY}/resolve/{WP_REVISION}/{fn}",
        }
        for fn in WP_TOKENIZER_FILES
    ),
]

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        BPE_REPOSITORY, revision=BPE_REVISION, allow_patterns=list(BPE_TOKENIZER_FILES)
    )
    snapshot_download(WP_REPOSITORY, revision=WP_REVISION, allow_patterns=list(WP_TOKENIZER_FILES))
