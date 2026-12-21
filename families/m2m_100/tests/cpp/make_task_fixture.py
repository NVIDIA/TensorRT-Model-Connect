# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

from tensorrt_model_connect.bundle_writer import BundleWriter

writer = BundleWriter(sys.argv[1])
writer.set_header(family="m2m_100", task="text_translation", backend="fixture")
writer.add_bytes("encoder.plan", b"E")
writer.add_bytes("engine.plan", b"D")
writer.add_json(
    "runtime.json",
    {
        "hidden_size": 2,
        "vocab_size": 8,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "pad_token_id": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "max_source_length": 4,
        "decoder_start_token_id": 2,
        "scale_embedding": False,
        "has_vision_engine": True,
        "is_encoder_decoder": True,
        "precision": "fp32",
        "max_cache_length": 5,
        "decoder_engine_layout": "single",
    },
)
tokens = ["<s>", "<pad>", "</s>", "a", "eng_Latn", "fra_Latn", "<unk>", "▁"]
writer.add_json(
    "tokenizer.json",
    {
        "normalizer": {"normalizers": [{"type": "Precompiled"}], "type": "Sequence"},
        "pre_tokenizer": {"add_prefix_space": True, "replacement": "▁", "type": "Metaspace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
        },
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "dropout": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "vocab": {token: i for i, token in enumerate(tokens)},
            "merges": [],
        },
        "added_tokens": [
            {"content": tokens[i], "id": i, "special": True} for i in [0, 1, 2, 4, 5, 6]
        ],
    },
)
writer.add_json("tokenizer_config.json", {"tokenizer_class": "NllbTokenizer"})
writer.add_json("special_tokens_map.json", {"additional_special_tokens": ["eng_Latn", "fra_Latn"]})
writer.finish()
