# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from tensorrt_model_connect.model_support import ModelMetadata

from families.visual_bert.model import Config
from families.visual_bert.support import describe
from tools.variant_coverage import covers_variant


def _config():
    return {
        "model_type": "visual_bert",
        "architectures": ["VisualBertForPreTraining"],
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "max_position_embeddings": 512,
        "vocab_size": 30522,
        "type_vocab_size": 2,
        "visual_embedding_dim": 2048,
        "layer_norm_eps": 1e-12,
    }


@pytest.mark.parametrize(
    "override, message",
    [
        ({"bypass_transformer": True}, "bypass"),
        ({"hidden_size": 767}, "divisible"),
        ({"type_vocab_size": 1}, "type_vocab_size"),
        ({"visual_embedding_dim": True}, "visual_embedding_dim"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": 1e-50}, "layer_norm_eps"),
        ({"hidden_size": None}, "hidden_size"),
        ({"tie_word_embeddings": 1}, "tie_word_embeddings"),
    ],
)
def test_builder_rejects_unsupported_topology(tmp_path, override, message):
    (tmp_path / "config.json").write_text(json.dumps(_config() | override), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        Config.load(tmp_path)


def test_preserves_checkpoint_shape_and_epsilon(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    config = Config.load(tmp_path)
    assert (config.visual_width, config.type_vocab, config.positions) == (2048, 2, 512)
    assert config.epsilon == 1e-12


def test_omissions_use_visualbert_defaults(tmp_path):
    minimal = {"model_type": "visual_bert", "architectures": ["VisualBertForPreTraining"]}
    (tmp_path / "config.json").write_text(json.dumps(minimal), encoding="utf-8")
    config = Config.load(tmp_path)
    assert (config.hidden, config.heads, config.layers) == (768, 12, 12)
    assert (config.intermediate, config.positions, config.vocab) == (3072, 512, 30522)
    assert (config.visual_width, config.type_vocab, config.epsilon) == (512, 2, 1e-12)
    assert config.tie_word_embeddings is True


def test_tied_parameters_reconstruct_only_missing_checkpoint_keys():
    from families.visual_bert.model import _complete_tied_weights

    word_key = "visual_bert.embeddings.word_embeddings.weight"
    decoder_key = "cls.predictions.decoder.weight"
    bias_key = "cls.predictions.bias"
    decoder_bias_key = "cls.predictions.decoder.bias"
    weights = {word_key: object(), bias_key: object()}
    actual = _complete_tied_weights(weights, True)
    assert actual[decoder_key] is weights[word_key]
    assert actual[decoder_bias_key] is weights[bias_key]
    assert decoder_key not in _complete_tied_weights(weights, False)

    decoder = object()
    separate = weights | {decoder_key: decoder}
    assert _complete_tied_weights(separate, True)[decoder_key] is decoder
    assert _complete_tied_weights({decoder_key: decoder}, True)[word_key] is decoder


@pytest.mark.parametrize("length", [True, 3.5])
def test_build_rejects_nonintegral_profile_length(tmp_path, length):
    from tensorrt_model_connect import BuildRequest

    from families.visual_bert.model import build
    from families.visual_bert.support import TASK

    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="visual_bert",
        task=TASK,
        precision="fp32",
        max_sequence_length=length,
    )
    with pytest.raises(ValueError, match="max_sequence_length"):
        build(request, None)


def _tiny_config():
    return Config(
        hidden=64,
        heads=4,
        layers=2,
        intermediate=128,
        positions=32,
        vocab=160,
        type_vocab=2,
        visual_width=64,
        epsilon=1e-12,
        tie_word_embeddings=True,
    )


def _tiny_weights(config, seed=0):
    import torch

    generator = torch.Generator().manual_seed(seed)
    hidden, inter = config.hidden, config.intermediate
    shapes = {
        "visual_bert.embeddings.word_embeddings.weight": (config.vocab, hidden),
        "visual_bert.embeddings.token_type_embeddings.weight": (config.type_vocab, hidden),
        "visual_bert.embeddings.position_embeddings.weight": (config.positions, hidden),
        "visual_bert.embeddings.visual_token_type_embeddings.weight": (config.type_vocab, hidden),
        "visual_bert.embeddings.visual_position_embeddings.weight": (config.positions, hidden),
        "visual_bert.embeddings.visual_projection.weight": (hidden, config.visual_width),
        "visual_bert.pooler.dense.weight": (hidden, hidden),
        "cls.seq_relationship.weight": (2, hidden),
        "cls.predictions.transform.dense.weight": (hidden, hidden),
        "cls.predictions.decoder.weight": (config.vocab, hidden),
    }
    norms = ["visual_bert.embeddings.LayerNorm", "cls.predictions.transform.LayerNorm"]
    for index in range(config.layers):
        prefix = f"visual_bert.encoder.layer.{index}"
        for name in ("query", "key", "value"):
            shapes[f"{prefix}.attention.self.{name}.weight"] = (hidden, hidden)
        shapes[f"{prefix}.attention.output.dense.weight"] = (hidden, hidden)
        shapes[f"{prefix}.intermediate.dense.weight"] = (inter, hidden)
        shapes[f"{prefix}.output.dense.weight"] = (hidden, inter)
        norms += [f"{prefix}.attention.output.LayerNorm", f"{prefix}.output.LayerNorm"]
    weights = {}
    for name, shape in shapes.items():
        weights[name] = torch.randn(shape, generator=generator) * 0.1
        if "embeddings." not in name or "projection" in name:
            weights[name.removesuffix("weight") + "bias"] = torch.randn(shape[0], generator=generator) * 0.02
    for name in norms:
        weights[f"{name}.weight"] = 1.0 + torch.randn(hidden, generator=generator) * 0.1
        weights[f"{name}.bias"] = torch.randn(hidden, generator=generator) * 0.02
    # The masked-language-model decoder is tied to the word embeddings, as in the checkpoint.
    weights["cls.predictions.decoder.weight"] = weights["visual_bert.embeddings.word_embeddings.weight"]
    return weights


def _run_plan(plan, config, ids, regions, masked_key=None):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    text, count = len(ids), len(regions)
    bias = torch.zeros(1, 1, text + count)
    if masked_key is not None:
        bias[0, 0, masked_key] = torch.finfo(torch.float32).min
    inputs = {
        "input_ids": torch.tensor(ids, dtype=torch.int32),
        "text_segment_ids": torch.zeros(text, dtype=torch.int32),
        "position_ids": torch.arange(text, dtype=torch.int32),
        "region_features": torch.tensor(np.asarray(regions, dtype=np.float32)),
        "region_segment_ids": torch.ones(count, dtype=torch.int32),
        "alignment": torch.zeros(count, text),
        "attention_bias": bias,
    }
    inputs = {name: value.cuda().contiguous() for name, value in inputs.items()}
    outputs = {
        "token_logits": torch.empty(text + count, config.vocab, device="cuda"),
        "relation_logits": torch.empty(1, 2, device="cuda"),
    }
    for name, value in inputs.items():
        context.set_input_shape(name, tuple(value.shape))
        context.set_tensor_address(name, value.data_ptr())
    for name, value in outputs.items():
        assert engine.get_tensor_dtype(name) == trt.float32
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs["token_logits"].cpu().numpy(), outputs["relation_logits"].cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_plan_tracks_fp32_plan_with_masked_keys():
    import torch

    from families.visual_bert.network import build_plan

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT graph test")
    config = _tiny_config()
    weights = _tiny_weights(config)
    rng = np.random.default_rng(3)
    ids = [5, 17, 33, 2, 60, 9]
    regions = rng.standard_normal((3, config.visual_width))
    plans = {
        precision: build_plan(config, weights, 16, 8, precision=precision, verbose=False)
        for precision in ("fp32", "fp16")
    }
    for masked_key in (None, 2):
        reference = _run_plan(plans["fp32"], config, ids, regions, masked_key)
        actual = _run_plan(plans["fp16"], config, ids, regions, masked_key)
        for got, expected in zip(actual, reference, strict=True):
            assert np.isfinite(got).all()
            assert np.abs(got - expected).max() <= 0.02 * np.abs(expected).max() + 1e-3


def test_fp16_is_the_default_and_bf16_is_refused(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.visual_bert.model import build
    from families.visual_bert.support import TASK

    support = describe(ModelMetadata(_config(), {}))
    assert support.default_precision == "fp16"
    (tmp_path / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="visual_bert",
        task=TASK,
        precision="bf16",
    )
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, None)
