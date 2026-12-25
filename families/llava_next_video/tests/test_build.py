# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from tensorrt_model_connect import BuildRequest
from families.llava_next_video.model import build


def test_dynamic_cache_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "video.bundle",
        "llava_next_video",
        "video_text_to_text",
        "fp32",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(request, None)


def test_frame_count_is_rejected(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "video.bundle",
        "llava_next_video",
        "video_text_to_text",
        "fp32",
        video_num_frames=3,
    )
    with pytest.raises(ValueError, match="two ordered frames"):
        build(request, None)


def test_other_precisions_are_rejected(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "video.bundle", "llava_next_video", "video_text_to_text", "bf16"
    )
    with pytest.raises(ValueError, match="FP16 or FP32"):
        build(request, None)


def run_tiny(c, weights, mode, **options):
    """Build one tiny engine and run it on fixed frames or a fixed prompt; FP32 outputs."""
    import tensorrt as trt
    import torch
    from families.llava_next_video.model import compile_engine

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        compile_engine(weights, c.to_dict(), mode, capacity=48, **options)
    )
    context = engine.create_execution_context()
    generator = torch.Generator().manual_seed(7)
    if mode == "vision":
        inputs = dict(pixel_values=torch.randn(2, 3, 28, 28, generator=generator))
    else:
        ids = torch.zeros(1, 48, dtype=torch.int32)
        ids[0, :33] = torch.arange(33, dtype=torch.int32) % 53 + 3
        ids[0, 2:10] = 61
        indices = torch.full_like(ids, -1)
        indices[0, 2:10] = torch.arange(8, dtype=torch.int32)
        inputs = dict(
            input_ids=ids,
            video_indices=indices,
            last_index=torch.tensor([32], dtype=torch.int32),
            video_features=torch.randn(8, 32, generator=generator),
        )
    tensors = {name: value.cuda().contiguous() for name, value in inputs.items()}
    outputs = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
    for name, value in {**tensors, **outputs}.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    info = (
        engine.create_engine_inspector()
        .get_engine_information(trt.LayerInformationFormat.JSON)
        .lower()
    )
    return {name: value.cpu() for name, value in outputs.items()}, info


@pytest.mark.gpu
@pytest.mark.parametrize("mode, output", [("vision", "video_features"), ("text", "logits")])
def test_tiny_fp16_engines_track_fp32(mode, output):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.llava_next_video.tests.math_check import tiny_model

    c, m = tiny_model()
    weights = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    full, _ = run_tiny(c, weights, mode)
    half, _ = run_tiny(c, weights, mode, half=True)
    expected, actual = full[output].reshape(-1), half[output].reshape(-1)
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(actual, expected, dim=0) > 0.9995
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
