# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.variant_coverage import covers_variant


def test_text_graph_zeroes_padded_queries():
    torch = pytest.importorskip("torch")
    from transformers import T5Config, T5EncoderModel

    from families.kandinsky3.graphs import TextEncoder

    torch.manual_seed(2)
    encoder = T5EncoderModel(
        T5Config(vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=4)
    ).eval()
    ids = torch.tensor([[5, 1, 0, 0]], dtype=torch.int32)
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
    with torch.no_grad():
        unmasked = encoder(input_ids=ids, attention_mask=mask, return_dict=False)[0]
        context = TextEncoder(encoder)(ids, mask)
    torch.testing.assert_close(context[:, :2], unmasked[:, :2])
    assert torch.count_nonzero(unmasked[:, 2:])
    torch.testing.assert_close(context[:, 2:], torch.zeros_like(context[:, 2:]))


def test_t5_export_has_constant_reduction_axes(tmp_path):
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from transformers import T5Config, T5EncoderModel

    from families.kandinsky3.graphs import TextEncoder
    from families.kandinsky3.model import _export_onnx

    encoder = T5EncoderModel(
        T5Config(vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=4)
    ).eval()
    ids = torch.ones((1, 4), dtype=torch.int32)
    path = tmp_path / "text.onnx"
    _export_onnx(path, TextEncoder(encoder), (ids, ids), ["input_ids", "mask"], "context")

    graph = onnx.load(path, load_external_data=False).graph
    constants = {tensor.name for tensor in graph.initializer}
    constants.update(
        value for node in graph.node if node.op_type == "Constant" for value in node.output
    )
    assert any(node.op_type in {"ReduceMean", "RMSNormalization"} for node in graph.node)
    for node in graph.node:
        if node.op_type.startswith("Reduce") and len(node.input) == 2:
            assert node.input[1] in constants


@pytest.mark.trt
def test_fp32_masked_attention_can_build_with_dynamic_context():
    import tensorrt as trt

    from families.kandinsky3.model import _make_attention_decomposable

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    query = network.add_input("query", trt.float32, (1, 6, 1024, 64))
    key = network.add_input("key", trt.float32, (1, 6, -1, 64))
    value = network.add_input("value", trt.float32, (1, 6, -1, 64))
    mask = network.add_input("mask", trt.float32, (1, 1, 1, -1))
    attention = network.add_attention(
        query, key, value, trt.AttentionNormalizationOp.SOFTMAX, False
    )
    attention.mask = mask
    network.mark_output(attention.get_output(0))

    _make_attention_decomposable(network)
    assert attention.decomposable
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    for operand in (key, value):
        profile.set_shape(operand.name, (1, 6, 2, 64), (1, 6, 32, 64), (1, 6, 128, 64))
    profile.set_shape(mask.name, (1, 1, 1, 2), (1, 1, 1, 32), (1, 1, 1, 128))
    config.add_optimization_profile(profile)
    assert builder.build_serialized_network(network, config) is not None


@pytest.mark.trt
@pytest.mark.parametrize("key_count", [4096, 16384])
def test_fp32_spatial_attention_with_movq_head_width(key_count):
    from types import SimpleNamespace

    import tensorrt as trt
    import torch

    from families.kandinsky3.model import _compile

    class SpatialAttention(torch.nn.Module):
        def forward(self, query, key, value):
            return torch.nn.functional.scaled_dot_product_attention(query, key, value)

    query = torch.full((1, 1, 4, 512), 128.0)
    query[:, :, 1] *= -1
    query[:, :, 2] = 0
    key = torch.full((1, 1, key_count, 512), 64.0)
    key[:, :, ::257, 0] += 0.125
    generator = torch.Generator().manual_seed(120)
    value = torch.randn((1, 1, key_count, 512), generator=generator)
    scores = query @ key.transpose(-1, -2) / (512**0.5)
    expected = (torch.softmax(scores, dim=-1) @ value).cuda()
    assert not torch.isfinite(torch.softmax(scores.half(), dim=-1)).all()

    sections = {}
    writer = SimpleNamespace(add_bytes=lambda name, data: sections.__setitem__(name, bytes(data)))
    _compile(
        writer,
        "attention.plan",
        SpatialAttention(),
        (query, key, value),
        ["query", "key", "value"],
        "output",
        False,
    )
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(sections["attention.plan"])
    assert engine is not None
    context = engine.create_execution_context()
    operands = {"query": query.cuda(), "key": key.cuda(), "value": value.cuda()}
    output = torch.empty_like(expected)
    for name, tensor in {**operands, "output": output}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(output, expected, atol=0.001, rtol=0.003)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("beta_schedule", "linear"),
        ("trained_betas", [0.001] * 1000),
        ("rescale_betas_zero_snr", True),
    ],
)
def test_scheduler_rejects_settings_outside_the_checkpoint(monkeypatch, tmp_path, setting, value):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from families.kandinsky3.model import _scheduler

    config = {
        "num_train_timesteps": 1000,
        "beta_schedule": "squaredcos_cap_v2",
        "trained_betas": None,
        "rescale_betas_zero_snr": False,
        "timestep_spacing": "leading",
        "steps_offset": 1,
        "prediction_type": "epsilon",
        "variance_type": "fixed_small",
        "thresholding": False,
        "clip_sample": True,
        "clip_sample_range": 1.0,
    }
    scheduler = SimpleNamespace(config=config, alphas_cumprod=torch.full((1000,), 0.5))
    monkeypatch.setattr(
        diffusers.DDPMScheduler, "from_pretrained", lambda *args, **kwargs: scheduler
    )
    assert len(_scheduler(tmp_path)) == 1000
    config[setting] = value
    with pytest.raises(ValueError, match=f"Unsupported Kandinsky 3 DDPM setting: {setting}"):
        _scheduler(tmp_path)


def _tiny_unet():
    import torch
    from diffusers import Kandinsky3UNet

    torch.manual_seed(3)
    return Kandinsky3UNet(
        in_channels=4,
        time_embedding_dim=32,
        groups=4,
        attention_head_dim=8,
        layers_per_block=2,
        block_out_channels=(16, 32),
        cross_attention_dim=32,
        encoder_hid_dim=4096,
    ).eval()


def _tiny_movq():
    import torch
    from diffusers import VQModel

    torch.manual_seed(4)
    return VQModel(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "AttnDownEncoderBlock2D"),
        up_block_types=("AttnUpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=8,
        vq_embed_dim=4,
        num_vq_embeddings=16,
        norm_type="spatial",
    ).eval()


def _run_plan(plan, tensors, output, shape):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    result = torch.empty(shape, dtype=torch.float32, device="cuda")
    for name, value in tensors.items():
        if -1 in tuple(engine.get_tensor_shape(name)):
            context.set_input_shape(name, tuple(value.shape))
        context.set_tensor_address(name, value.data_ptr())
    context.set_tensor_address(output, result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy()


def _tiny_engine_errors(dtype, tmp_path):
    """Largest absolute UNet and MoVQ errors of tiny engines against the PyTorch FP32 graphs."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    from families.kandinsky3.graphs import Decoder, Denoiser
    from families.kandinsky3.model import _compile

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        generator = torch.Generator().manual_seed(5)
        latents = torch.randn((1, 4, 16, 16), generator=generator)
        timestep = torch.tensor([321], dtype=torch.int32)
        context = torch.randn((1, 7, 4096), generator=generator)
        mask = torch.ones((1, 7), dtype=torch.int32)
        mask[:, 5:] = 0
        with torch.inference_mode():
            expected = Denoiser(_tiny_unet())(latents, timestep, context, mask).numpy()
            expected_image = Decoder(_tiny_movq())(latents).numpy()
        sections = {}
        writer = SimpleNamespace(
            add_bytes=lambda name, data: sections.__setitem__(name, bytes(data))
        )
        _compile(
            writer,
            "unet.plan",
            Denoiser(_tiny_unet(), dtype),
            (latents, timestep, torch.zeros((1, 32, 4096)), torch.ones((1, 32), dtype=torch.int32)),
            ["latents", "timestep", "context", "attention_mask"],
            "epsilon",
            False,
            dynamic_context=True,
        )
        _compile(
            writer,
            "movq.plan",
            Decoder(_tiny_movq(), dtype),
            (latents,),
            ["latents"],
            "image",
            False,
        )
        prediction = _run_plan(
            sections["unet.plan"],
            {
                "latents": latents.cuda(),
                "timestep": timestep.cuda(),
                "context": context.cuda(),
                "attention_mask": mask.cuda(),
            },
            "epsilon",
            expected.shape,
        )
        image = _run_plan(
            sections["movq.plan"], {"latents": latents.cuda()}, "image", expected_image.shape
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
    assert np.isfinite(prediction).all() and np.isfinite(image).all()
    return float(np.abs(prediction - expected).max()), float(np.abs(image - expected_image).max())


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
def test_tiny_fp32_engines_match_pytorch(tmp_path):
    import torch

    prediction, image = _tiny_engine_errors(torch.float32, tmp_path)
    assert prediction < 1e-3 and image < 1e-3


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_tiny_fp16_engines_stay_close_to_pytorch_fp32(tmp_path):
    import torch

    prediction, image = _tiny_engine_errors(torch.float16, tmp_path)
    assert prediction < 6e-2 and image < 6e-2
