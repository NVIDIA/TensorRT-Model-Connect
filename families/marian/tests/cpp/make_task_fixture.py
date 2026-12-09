# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

from tensorrt_model_connect.bundle_writer import BundleWriter

writer = BundleWriter(sys.argv[1])
writer.set_header(family="marian", task="conditional_text_generation", backend="fixture")
writer.add_bytes("encoder.plan", b"E")
writer.add_bytes("engine.plan", b"D")
writer.add_json("runtime.json", {
    "hidden_size": 2, "vocab_size": 6, "bos_token_id": 0, "eos_token_id": 2, "pad_token_id": 1,
    "decoder_start_token_id": 1, "max_source_positions": 4, "encoder_layers": 1, "decoder_layers": 1,
    "encoder_ffn_dim": 4, "decoder_ffn_dim": 4, "encoder_attention_heads": 1,
    "decoder_attention_heads": 1, "has_vision_engine": True,
    "scale_embedding": False, "activation_function": "swish", "precision": "fp32",
    "max_cache_length": 5, "decoder_engine_layout": "single", "tensor_parallel_size": 1,
    "tensor_parallel_mode": "single",
})
writer.add_json("tokenizer.json", {"model": {"type": "Unigram", "unk_id": 0,
    "vocab": [[x, 0.0] for x in ("<unk>", "<pad>", "</s>", "a", "b", "c")]}})
writer.finish()
