# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from math import prod
import json
from unittest.mock import Mock, call

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.vibevoice_acoustic_tokenizer import model
from tensorrt_model_connect import BuildRequest


@pytest.fixture
def config():
    return {
        "architectures": ["VibeVoiceAcousticTokenizerModel"],
        "channels": 1,
        "depths": [3, 3, 3, 3, 3, 3, 8],
        "downsampling_ratios": [2, 2, 4, 5, 5, 8],
        "dtype": "bfloat16",
        "ffn_expansion": 4,
        "hidden_act": "gelu",
        "hidden_size": 64,
        "kernel_size": 7,
        "model_type": "vibevoice_acoustic_tokenizer",
        "num_filters": 32,
        "rms_norm_eps": 1e-5,
    }


@pytest.fixture
def processor():
    return {
        "eps": 1e-6,
        "feature_extractor_type": "VibeVoiceAcousticTokenizerFeatureExtractor",
        "feature_size": 1,
        "normalize_audio": True,
        "padding_side": "right",
        "padding_value": 0.0,
        "return_attention_mask": True,
        "sampling_rate": 24000,
        "target_dB_FS": -25,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("downsampling_ratios", [8, 5, 5, 4, 2, 2]),
        ("upsampling_ratios", [2, 2, 4, 5, 5, 8]),
        ("decoder_depths", [3, 3, 3, 3, 3, 3, 8]),
        ("hidden_act", "gelu_new"),
        ("channels", True),
        ("channels", 1.0),
        ("num_filters", 32.0),
        ("downsampling_ratios", [2.0, 2, 4, 5, 5, 8]),
        ("upsampling_ratios", [8.0, 5, 5, 4, 2, 2]),
        ("decoder_depths", [8.0, 3, 3, 3, 3, 3, 3]),
    ],
)
def test_rejects_unsupported_model_geometry(config, processor, field, value):
    model.validate_config(config, processor)
    config[field] = value
    with pytest.raises(ValueError, match=field):
        model.validate_config(config, processor)


def test_rejects_mismatched_normalization(config, processor):
    processor["normalize_audio"] = False
    with pytest.raises(ValueError, match="normalize_audio"):
        model.validate_config(config, processor)


def test_processor_preserves_real_numbers_and_rejects_noninteger_rate(config, processor):
    processor["target_dB_FS"] = -25.0
    processor["padding_value"] = 0
    model.validate_config(config, processor)
    processor["sampling_rate"] = 24000.0
    with pytest.raises(ValueError, match="sampling_rate"):
        model.validate_config(config, processor)


def test_omitted_model_and_processor_defaults_match_reference(config, processor):
    for key in ("hidden_act", "rms_norm_eps", "ffn_expansion", "dtype"):
        del config[key]
    del processor["normalize_audio"]
    del processor["target_dB_FS"]
    model.validate_config(config, processor)


def test_legacy_dtype_and_explicit_null_are_distinct(config, processor):
    del config["dtype"]
    config["torch_dtype"] = "bfloat16"
    model.validate_config(config, processor)
    config["torch_dtype"] = "float32"
    with pytest.raises(ValueError, match="torch_dtype"):
        model.validate_config(config, processor)
    del config["torch_dtype"]
    config["hidden_act"] = None
    with pytest.raises(ValueError, match="hidden_act"):
        model.validate_config(config, processor)


def test_checkpoint_layout_matches_published_parameter_count():
    tensors = model.expected_tensors()
    assert len(tensors) == 552
    assert sum(prod(shape) for shape in tensors.values()) == 687_392_001
    assert tensors["encoder.conv_layers.5.conv.conv.weight"] == (2048, 1024, 16)
    assert tensors["decoder.conv_layers.0.convtr.convtr.weight"] == (2048, 1024, 16)
    assert tensors["decoder.stem.stage.7.ffn.linear2.weight"] == (2048, 8192)
    assert tensors["encoder.stem.stage.0.mixer.conv.weight"] == (32, 1, 7)


@pytest.mark.parametrize(
    ("tensors", "error"),
    [
        ({}, "missing"),
        ({"kernel": np.ones(3, np.float32)}, "BF16"),
        ({"kernel": np.ones((1, 3), ml_dtypes.bfloat16)}, "shape"),
        (
            {"kernel": np.ones(3, ml_dtypes.bfloat16), "extra": np.ones(1, ml_dtypes.bfloat16)},
            "unexpected",
        ),
    ],
)
def test_rejects_incompatible_safetensors_header(tmp_path, tensors, error):
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError, match=error):
        model.Checkpoint(path, {"kernel": (3,)})


def test_loads_bfloat16_kernel_as_contiguous_float32(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"kernel": np.array([0.25, -1.5, 2.0], dtype=ml_dtypes.bfloat16)}, path)
    weights = model.Checkpoint(path, {"kernel": (3,)})
    kernel = weights.float32("kernel")
    assert kernel.dtype == np.float32 and kernel.flags.c_contiguous
    np.testing.assert_array_equal(kernel, [0.25, -1.5, 2.0])


@pytest.mark.parametrize("precision", ["fp16", "fp32", "FP16"])
def test_build_serializes_towers_independently(tmp_path, config, processor, monkeypatch, precision):
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    checkpoint = object()
    monkeypatch.setattr(model, "Checkpoint", lambda *_: checkpoint)
    compile_tower = Mock(return_value=b"engine")
    monkeypatch.setattr(model, "_compile", compile_tower)
    writer = Mock()
    model.build(BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="vibevoice_acoustic_tokenizer",
        task="audio_to_audio",
        precision=precision,
    ), writer)
    work = precision.lower()
    assert compile_tower.call_args_list == [call(checkpoint, False, "encoder", work),
                                          call(checkpoint, False, "decoder", work)]
    assert writer.add_bytes.call_args_list == [call("encode.plan", memoryview(b"engine")),
                                               call("decode.plan", memoryview(b"engine"))]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"precision": "bf16"}, "FP32"),
        ({"backend": "trt_rtx"}, "backend=trt"),
        ({"max_batch_size": 2}, "batch"),
        ({"dynamic_kv_cache": True}, "dynamic_kv_cache"),
        ({"quantization": "int8"}, "quantization"),
        ({"max_sequence_length": 3200}, "profiles"),
        ({"graph_transform": lambda network: network}, "graph_transform"),
    ],
)
def test_rejects_unsupported_build_requests_before_loading_weights(tmp_path, overrides, error):
    arguments = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "model.bundle",
        "family": "vibevoice_acoustic_tokenizer",
        "task": "audio_to_audio",
        "precision": "fp32",
    }
    arguments.update(overrides)
    expected = NotImplementedError if overrides.get("dynamic_kv_cache") else ValueError
    with pytest.raises(expected, match=error):
        model.build(BuildRequest(**arguments), None)


@pytest.mark.trt
def test_fp16_block_keeps_float32_residual_stream():
    import tensorrt as trt
    import torch

    width, frames = 16, 40
    rng = np.random.default_rng(0)
    tensors = {
        name: (rng.standard_normal(shape) * (0.5 if name.endswith("weight") else 0.1)).astype(
            np.float32
        )
        for name, shape in model._block_tensors("block", width).items()
    }

    class Weights:
        def float32(self, name):
            return tensors[name]

    source = (rng.standard_normal((1, width, 1, frames)) * 300).astype(np.float32)
    results = {}
    logger = trt.Logger(trt.Logger.WARNING)
    for precision in ("fp32", "fp16"):
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        graph = model.Graph(trt, network, Weights(), precision)
        x = network.add_input("x", trt.float32, source.shape)
        y = graph.block(x, "block", width)
        # The residual stream is float32 in both precisions, so large inputs survive.
        assert y.dtype == trt.float32
        y.name = "y"
        network.mark_output(y)
        plan = builder.build_serialized_network(network, config)
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inputs = torch.as_tensor(source, device="cuda")
        outputs = torch.empty_like(inputs)
        assert context.set_tensor_address("x", inputs.data_ptr())
        assert context.set_tensor_address("y", outputs.data_ptr())
        stream = torch.cuda.current_stream()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        results[precision] = outputs.cpu().numpy()
    assert np.isfinite(results["fp16"]).all()
    update = results["fp32"] - source
    error = np.linalg.norm(results["fp16"] - results["fp32"]) / np.linalg.norm(update)
    assert error < 5e-3, error
