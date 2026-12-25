# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.granite4_vision.model import build
from families.granite4_vision.graph import Graph


def test_unsupported_profiles(tmp_path):
    for extra, message in (
        ({"precision": "fp16"}, "FP32"),
        ({"image_width": 980}, "384x384"),
        ({"max_sequence_length": 64}, "512-token"),
    ):
        kwargs = dict(
            model_dir=tmp_path,
            output_path=tmp_path / "model.bundle",
            family="granite4_vision",
            task="images_text_to_text",
            precision="fp32",
        )
        kwargs.update(extra)
        with pytest.raises(ValueError, match=message):
            build(BuildRequest(**kwargs), None)


@pytest.mark.parametrize("task", ["images_text_to_text", "vision_language_generation"])
def test_both_build_task_names_select_the_same_image_profile(tmp_path, task):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "unused.bundle",
        family="granite4_vision",
        task=task,
        precision="fp32",
        image_width=16,
    )
    with pytest.raises(ValueError, match="384x384"):
        build(request, None)


def test_missing_weights_are_not_initialized():
    with pytest.raises(ValueError, match="missing model.text_model"):
        Graph(None, {}).weight("model.text_model.embed_tokens.weight")


def test_bf16_is_the_default_precision():
    from tensorrt_model_connect.model_support import ModelMetadata
    from families.granite4_vision.support import describe

    support = describe(ModelMetadata(config={"model_type": "granite4_vision"}, model_index={}))
    assert support.default_precision == "bf16"


@pytest.mark.gpu
@pytest.mark.trt
def test_bf16_projection_runs_a_bf16_gemm_between_fp32_activations():
    import numpy as np

    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = np.random.default_rng(0)
    weights = {
        "proj.weight": (rng.standard_normal((96, 64)) / 8).astype(np.float32),
        "proj.bias": rng.standard_normal(96).astype(np.float32),
    }
    rows = rng.standard_normal((1, 5, 64)).astype(np.float32)
    logger = trt.Logger(trt.Logger.WARNING)
    outputs = {}
    for dtype in (trt.float32, trt.bfloat16):
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph = Graph(network, weights, dtype)
        value = network.add_input("value", trt.float32, rows.shape)
        result = graph.linear(value, "proj")
        assert result.dtype == trt.float32
        result.name = "projection"
        network.mark_output(result)
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        engine = trt.Runtime(logger).deserialize_cuda_engine(
            builder.build_serialized_network(network, config)
        )
        context = engine.create_execution_context()
        tensors = {
            "value": torch.tensor(rows, device="cuda"),
            "projection": torch.empty((1, 5, 96), device="cuda"),
        }
        for key, tensor in tensors.items():
            assert context.set_tensor_address(key, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[dtype] = tensors["projection"].cpu().numpy()
    expected = rows @ weights["proj.weight"].T + weights["proj.bias"]
    np.testing.assert_allclose(outputs[trt.float32], expected, atol=1e-4, rtol=1e-4)
    assert not np.array_equal(outputs[trt.bfloat16], outputs[trt.float32])
    np.testing.assert_allclose(outputs[trt.bfloat16], expected, atol=0.05, rtol=0.02)
