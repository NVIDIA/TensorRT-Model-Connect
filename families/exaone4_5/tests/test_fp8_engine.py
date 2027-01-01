# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tiny checkpoint calibrates, builds FP8 GEMMs and tracks the BF16 decoder."""

import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from .test_config import checkpoint_config

VOCAB = 96


def _tiny_checkpoint(directory):
    from families.exaone4_5.checkpoint import Checkpoint
    from families.exaone4_5.config import ModelConfig

    data = checkpoint_config()
    data["text_config"].update(
        hidden_size=128, intermediate_size=256, num_attention_heads=2, num_key_value_heads=1
    )
    data["vision_config"].update(
        hidden_size=8, out_hidden_size=128, num_heads=2, num_key_value_heads=1, intermediate_size=16
    )
    data["text_config"]["vocab_size"] = data["vocab_size"] = VOCAB
    config = ModelConfig.from_dict(data)
    rng = np.random.default_rng(0)
    weights = {}
    for name, shape in Checkpoint.expected(config).items():
        if "norm" in name:
            values = 1.0 + 0.1 * rng.standard_normal(shape)
        else:
            values = rng.standard_normal(shape) / np.sqrt(shape[-1])
        weights[name] = values.astype(ml_dtypes.bfloat16)
    shard = "model-00001-of-00001.safetensors"
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, shard)})
    )
    save_file(weights, directory / shard)
    return Checkpoint(directory, config), config


class _Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return type("Encoding", (), {"ids": [ord(c) % VOCAB for c in text]})()


def _logits(plan, embeddings, config, capacity):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    text = config.text
    keep = []
    for index in range(len(text.local_attention)):
        for stem in ("k", "v"):
            cache = torch.zeros(
                (1, text.kv_heads, capacity, text.head_dim), dtype=torch.bfloat16, device="cuda"
            )
            keep.append(cache)
            context.set_tensor_address(f"cache_{stem}_{index}", cache.data_ptr())
            context.set_tensor_address(f"present_{stem}_{index}", cache.data_ptr())
    rows = embeddings.shape[0]
    inputs = {
        "inputs_embeds": embeddings,
        "position_id": torch.arange(rows, dtype=torch.int32, device="cuda"),
        "cache_write_indices": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "key_value_lengths": torch.full((1,), rows, dtype=torch.int32, device="cuda"),
        "key_positions": torch.arange(32, dtype=torch.int32, device="cuda"),
    }
    for name, value in inputs.items():
        context.set_input_shape(name, tuple(value.shape))
        context.set_tensor_address(name, value.data_ptr())
    logits = torch.empty((1, config.vocab_size), dtype=torch.float32, device="cuda")
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits[0].double().cpu().numpy(), engine


@pytest.mark.trt
def test_fp8_decoder_calibrates_and_tracks_bf16(tmp_path):
    import tensorrt as trt
    import torch

    from families.exaone4_5.calibration import calibrate
    from families.exaone4_5.checkpoint import TEXT
    from families.exaone4_5.decoder import build_decoder
    from families.exaone4_5.quantization import Fp8Context

    assert torch.cuda.is_available()
    ck, config = _tiny_checkpoint(tmp_path)
    scales = calibrate(ck, config, _Tokenizer())
    assert len(scales) == len(config.text.local_attention)
    capacity = 64
    ids = torch.tensor([ord(c) % VOCAB for c in "The sign says PARK."], device="cuda")
    table = ck.get(f"{TEXT}.embed_tokens.weight")
    embed = torch.from_numpy(table.view(np.int16)).cuda().view(torch.bfloat16)[ids]
    reference, _ = _logits(
        bytes(build_decoder(ck, config, capacity, False)), embed, config, capacity
    )

    def run(multiplier):
        fp8 = Fp8Context(scales, input_scale_multiplier=multiplier)
        return _logits(
            bytes(build_decoder(ck, config, capacity, False, fp8)), embed, config, capacity
        )

    logits, engine = run(1.0)
    assert np.isfinite(logits).all()
    cosine = logits @ reference / np.linalg.norm(logits) / np.linalg.norm(reference)
    assert cosine > 0.99
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "FP8" in layers or "Float8" in layers
    broken, _ = run(0.1)
    broken_cosine = broken @ reference / np.linalg.norm(broken) / np.linalg.norm(reference)
    assert broken_cosine < cosine
