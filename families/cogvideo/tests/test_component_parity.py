# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-component TensorRT graph parity and FP16 precision regression tests for cogvideo.

Builds tiny synthetic checkpoints using the official transformers / diffusers
classes (``T5EncoderModel``, ``CogVideoXTransformer3DModel``,
``AutoencoderKLCogVideoX``) and compares TensorRT outputs against PyTorch
reference outputs (TF32 disabled) in FP32, BF16 and FP16, plus precision
regression tests for FP16 overflow boundaries.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
trt = pytest.importorskip("tensorrt")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

if not torch.cuda.is_available():
    pytest.skip("component parity needs a CUDA GPU", allow_module_level=True)

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel  # noqa: E402
from diffusers.models.embeddings import get_timestep_embedding  # noqa: E402
from transformers import T5Config, T5EncoderModel  # noqa: E402

from families.cogvideo.checkpoint import (  # noqa: E402
    SafetensorsDirectory,
    TextEncoderConfig,
    TransformerConfig,
    VaeConfig,
)
from families.cogvideo.model import _plan  # noqa: E402
from families.cogvideo.text_encoder_builder import build_text_encoder_network  # noqa: E402
from families.cogvideo.transformer_builder import build_transformer_network  # noqa: E402
from families.cogvideo.vae_builder import (  # noqa: E402
    build_vae_decoder_network,
    expected_vae_cache_specs,
)


def _run_plan(plan, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    device_tensors: dict[str, torch.Tensor] = {}
    outputs: dict[str, torch.Tensor] = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = engine.get_tensor_mode(name)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = engine.get_tensor_dtype(name)
        tdtype = torch.int32 if dtype == trt.int32 else torch.float32
        if mode == trt.TensorIOMode.INPUT:
            arr = np.ascontiguousarray(inputs[name])
            assert arr.shape == shape, f"input {name}: {arr.shape} != {shape}"
            tensor = torch.from_numpy(arr).to(device="cuda", dtype=tdtype).contiguous()
            device_tensors[name] = tensor
            context.set_tensor_address(name, int(tensor.data_ptr()))
        else:
            tensor = torch.empty(shape, device="cuda", dtype=tdtype)
            device_tensors[name] = tensor
            outputs[name] = tensor
            context.set_tensor_address(name, int(tensor.data_ptr()))
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()
    return {name: tensor.cpu().numpy() for name, tensor in outputs.items()}


def _no_tf32():
    class _Ctx:
        def __enter__(self):
            self.matmul = torch.get_float32_matmul_precision()
            self.cudnn = torch.backends.cudnn.allow_tf32
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False

        def __exit__(self, *_args):
            torch.set_float32_matmul_precision(self.matmul)
            torch.backends.cudnn.allow_tf32 = self.cudnn

    return _Ctx()


@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_text_encoder_component_parity(tmp_path: Path, precision: str) -> None:
    torch.manual_seed(0)
    cfg = T5Config(
        vocab_size=64,
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=2,
        num_heads=2,
        relative_attention_num_buckets=8,
        relative_attention_max_distance=16,
        feed_forward_proj="gated-gelu",
        dense_act_fn="gelu_new",
        is_gated_act=True,
        dropout_rate=0.0,
    )
    model = T5EncoderModel(cfg).eval()
    save_dir = tmp_path / "text_encoder"
    model.save_pretrained(save_dir)

    te_cfg = TextEncoderConfig(
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_heads=2,
        num_layers=2,
        vocab_size=64,
        num_buckets=8,
        max_distance=16,
        eps=cfg.layer_norm_epsilon,
    )
    length = 12
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "t5",
        precision,
        lambda g: build_text_encoder_network(g, weights, te_cfg, length),
        verbose=False,
    )
    ids = np.array([[5, 11, 23, 7, 1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32)
    trt_out = _run_plan(plan, {"input_ids": ids})["text_embeddings"]

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    with _no_tf32(), torch.no_grad():
        ref_model = T5EncoderModel.from_pretrained(save_dir, torch_dtype=dtype).cuda().eval()
        ref_out = ref_model(torch.from_numpy(ids).cuda())[0].float().cpu().numpy()

    assert trt_out.shape == ref_out.shape
    rel_err = float(np.max(np.abs(trt_out - ref_out)) / max(float(np.max(np.abs(ref_out))), 1e-6))
    bound = 2e-5 if precision == "fp32" else (2e-2 if precision == "fp16" else 5e-2)
    assert np.isfinite(trt_out).all()
    assert rel_err <= bound, f"T5 {precision} rel_err={rel_err:.6e} > {bound}"


def test_text_encoder_fp16_large_geglu_and_unscaled_attention_no_overflow(tmp_path: Path) -> None:
    """Precision regression: large T5 residual/attention/GEGLU activations match FP32 in FP16.

    Without FP32 residual stream from layer 0, FP32 unscaled attention, and FP32
    GEGLU product + wo, scaling embeddings/o/wi_0/wi_1 so attention residual and
    wi_0 * wi_1 exceed 65504 overflows FP16 to Inf/NaN.
    """
    torch.manual_seed(7)
    cfg = T5Config(
        vocab_size=32,
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_layers=1,
        num_heads=2,
        relative_attention_num_buckets=8,
        relative_attention_max_distance=16,
        feed_forward_proj="gated-gelu",
        dense_act_fn="gelu_new",
        is_gated_act=True,
        dropout_rate=0.0,
    )
    model = T5EncoderModel(cfg).eval()
    with torch.no_grad():
        # Push layer-0 attention residual > 65504 and wi_0 * wi_1 > 65504 while keeping weights in FP16 range.
        model.shared.weight.clamp_(-1.0, 1.0).mul_(40000.0)
        model.encoder.block[0].layer[0].SelfAttention.q.weight.fill_(20.0)
        model.encoder.block[0].layer[0].SelfAttention.k.weight.fill_(20.0)
        model.encoder.block[0].layer[0].SelfAttention.o.weight.fill_(4000.0)
        model.encoder.block[0].layer[1].DenseReluDense.wi_0.weight.fill_(60.0)
        model.encoder.block[0].layer[1].DenseReluDense.wi_1.weight.fill_(60.0)
        model.encoder.block[0].layer[1].DenseReluDense.wo.weight.fill_(1e-4)
    save_dir = tmp_path / "t5_overflow"
    model.save_pretrained(save_dir)

    te_cfg = TextEncoderConfig(
        d_model=32,
        d_kv=16,
        d_ff=64,
        num_heads=2,
        num_layers=1,
        vocab_size=32,
        num_buckets=8,
        max_distance=16,
        eps=cfg.layer_norm_epsilon,
    )
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "t5_overflow",
        "fp16",
        lambda g: build_text_encoder_network(g, weights, te_cfg, 8),
        verbose=False,
    )
    ids = np.array([[3, 4, 5, 1, 0, 0, 0, 0]], dtype=np.int32)
    out = _run_plan(plan, {"input_ids": ids})["text_embeddings"]
    with _no_tf32(), torch.no_grad():
        ref_model = T5EncoderModel.from_pretrained(save_dir, torch_dtype=torch.float32).cuda().eval()
        ref = ref_model(torch.from_numpy(ids).cuda())[0].float().cpu().numpy()
    assert out.shape == ref.shape
    assert np.isfinite(out).all(), "FP16 T5 encoder overflowed on large residual/GEGLU/attention"
    rel_err = float(np.max(np.abs(out - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    assert rel_err <= 2e-2, f"FP16 T5 overflow test rel_err={rel_err:.6e} > 2e-2"


@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_transformer_component_parity(tmp_path: Path, precision: str) -> None:
    torch.manual_seed(1)
    model = CogVideoXTransformer3DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        flip_sin_to_cos=True,
        freq_shift=0,
        time_embed_dim=32,
        text_embed_dim=32,
        num_layers=2,
        dropout=0.0,
        attention_bias=True,
        sample_width=8,
        sample_height=8,
        sample_frames=9,
        patch_size=2,
        temporal_compression_ratio=4,
        max_text_seq_length=10,
        activation_fn="gelu-approximate",
        timestep_activation_fn="silu",
        norm_elementwise_affine=True,
        norm_eps=1e-5,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        use_rotary_positional_embeddings=False,
    ).eval()
    save_dir = tmp_path / "transformer"
    model.save_pretrained(save_dir)

    tr_cfg = TransformerConfig(
        num_layers=2,
        num_heads=4,
        head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        max_text_seq_length=10,
        patch_size=2,
        sample_height=8,
        sample_width=8,
        sample_frames=9,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "dit",
        precision,
        lambda g: build_transformer_network(g, weights, tr_cfg, 3, 8, 8, 10),
        verbose=False,
    )

    rng = np.random.default_rng(123)
    hidden = rng.standard_normal((1, 3, 4, 8, 8)).astype(np.float32) * 0.5
    enc = rng.standard_normal((1, 10, 32)).astype(np.float32) * 0.5
    timestep = 637
    temb = get_timestep_embedding(
        torch.tensor([timestep], dtype=torch.long),
        tr_cfg.inner_dim,
        flip_sin_to_cos=True,
        downscale_freq_shift=0,
    ).numpy()
    trt_out = _run_plan(
        plan,
        {
            "hidden_states": hidden,
            "encoder_hidden_states": enc,
            "timestep_embedding": temb,
        },
    )["noise_pred"]

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    with _no_tf32(), torch.no_grad():
        ref_model = (
            CogVideoXTransformer3DModel.from_pretrained(save_dir, torch_dtype=dtype).cuda().eval()
        )
        ref_out = (
            ref_model(
                hidden_states=torch.from_numpy(hidden).to(device="cuda", dtype=dtype),
                encoder_hidden_states=torch.from_numpy(enc).to(device="cuda", dtype=dtype),
                timestep=torch.tensor([timestep], device="cuda", dtype=torch.long),
                return_dict=False,
            )[0]
            .float()
            .cpu()
            .numpy()
        )

    assert trt_out.shape == ref_out.shape
    rel_err = float(np.max(np.abs(trt_out - ref_out)) / max(float(np.max(np.abs(ref_out))), 1e-6))
    bound = 5e-5 if precision == "fp32" else (2e-2 if precision == "fp16" else 5e-2)
    assert np.isfinite(trt_out).all()
    assert rel_err <= bound, f"DiT {precision} rel_err={rel_err:.6e} > {bound}"


def test_transformer_fp16_large_gelu_and_gate_no_overflow(tmp_path: Path) -> None:
    """Precision regression: large FF pre-GELU activations (>113) do not overflow FP16 GELU-tanh."""
    torch.manual_seed(9)
    model = CogVideoXTransformer3DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        num_layers=1,
        sample_width=4,
        sample_height=4,
        sample_frames=9,
        patch_size=2,
        max_text_seq_length=6,
        use_rotary_positional_embeddings=False,
    ).eval()
    with torch.no_grad():
        # Bias of 200 causes x^3 = 8e6 >> 65504 if GELU-tanh runs in FP16 instead of FP32.
        model.transformer_blocks[0].ff.net[0].proj.bias.fill_(200.0)
        model.transformer_blocks[0].ff.net[2].weight.mul_(0.001)
    save_dir = tmp_path / "dit_overflow"
    model.save_pretrained(save_dir)
    tr_cfg = TransformerConfig(
        num_layers=1,
        num_heads=4,
        head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        max_text_seq_length=6,
        patch_size=2,
        sample_height=4,
        sample_width=4,
        sample_frames=9,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    weights = SafetensorsDirectory(save_dir)
    # Structural check: every GELU_TANH layer must take FP32 input (would fail if FP32 cast removed).
    from families.cogvideo.graph_ops import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_transformer_network(Graph(net, "fp16"), weights, tr_cfg, 3, 4, 4, 6)
    gelu_layers = []
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        if layer.type == trt.LayerType.ACTIVATION:
            layer.__class__ = trt.IActivationLayer
            if layer.type == trt.ActivationType.GELU_TANH:
                gelu_layers.append(layer)
    assert gelu_layers, "expected GELU_TANH activation layers in transformer"
    assert all(layer.get_input(0).dtype == trt.float32 for layer in gelu_layers)
    # Every projection of an FP16 build is an FP16 GEMM; the residual stream stays FP32.
    matmuls = [
        net.get_layer(i)
        for i in range(net.num_layers)
        if net.get_layer(i).type == trt.LayerType.MATRIX_MULTIPLY
    ]
    assert matmuls and all(layer.get_output(0).dtype == trt.float16 for layer in matmuls)

    plan = _plan(
        "dit_overflow",
        "fp16",
        lambda g: build_transformer_network(g, weights, tr_cfg, 3, 4, 4, 6),
        verbose=False,
    )
    rng = np.random.default_rng(11)
    hidden = rng.standard_normal((1, 3, 4, 4, 4)).astype(np.float32) * 0.2
    enc = rng.standard_normal((1, 6, 32)).astype(np.float32) * 0.2
    temb = get_timestep_embedding(
        torch.tensor([500], dtype=torch.long), 64, flip_sin_to_cos=True, downscale_freq_shift=0
    ).numpy()
    out = _run_plan(
        plan,
        {"hidden_states": hidden, "encoder_hidden_states": enc, "timestep_embedding": temb},
    )["noise_pred"]
    with _no_tf32(), torch.no_grad():
        ref_model = (
            CogVideoXTransformer3DModel.from_pretrained(save_dir, torch_dtype=torch.float32)
            .cuda()
            .eval()
        )
        ref = (
            ref_model(
                hidden_states=torch.from_numpy(hidden).to(device="cuda", dtype=torch.float32),
                encoder_hidden_states=torch.from_numpy(enc).to(device="cuda", dtype=torch.float32),
                timestep=torch.tensor([500], device="cuda", dtype=torch.long),
                return_dict=False,
            )[0]
            .float()
            .cpu()
            .numpy()
        )
    assert out.shape == ref.shape
    assert np.isfinite(out).all(), "FP16 DiT overflowed on large GELU-tanh pre-activation"
    rel_err = float(np.max(np.abs(out - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    assert rel_err <= 2e-2, f"FP16 DiT GELU overflow test rel_err={rel_err:.6e} > 2e-2"


@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("latent_frames", [3, 4, 5, 7])
def test_vae_decoder_component_parity(
    tmp_path: Path, precision: str, latent_frames: int
) -> None:
    """Verify single-chunk (3->9f), even (4->16f), 1-step (5->17f) and 2-step cache-carry (7->25f) decode.

    Uses unequal block_out_channels (8, 16, 16, 32) so every channel-transition
    resnet exercises the 1x1x1 conv_shortcut path.
    """
    from families.cogvideo.vae_builder import vae_chunk_plan

    torch.manual_seed(2)
    vae = AutoencoderKLCogVideoX(
        in_channels=3,
        out_channels=3,
        down_block_types=("CogVideoXDownBlock3D",) * 4,
        up_block_types=("CogVideoXUpBlock3D",) * 4,
        block_out_channels=(8, 16, 16, 32),
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=4,
        norm_eps=1e-6,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    save_dir = tmp_path / f"vae_{precision}_{latent_frames}"
    vae.save_pretrained(save_dir)

    vae_cfg = VaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 16, 16, 32),
        layers_per_block=1,
        groups=4,
        eps=1e-6,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
    )
    weights = SafetensorsDirectory(save_dir)
    init_lat, step_chunks = vae_chunk_plan(latent_frames)
    has_step = step_chunks > 0
    init_plan = _plan(
        "vae_init",
        precision,
        lambda g: build_vae_decoder_network(
            g, weights, vae_cfg, init_lat, 4, 4, with_cache_inputs=False, emit_cache_outputs=has_step
        ),
        verbose=False,
    )
    step_plan = None
    if has_step:
        step_plan = _plan(
            "vae_step",
            precision,
            lambda g: build_vae_decoder_network(
                g, weights, vae_cfg, 2, 4, 4, with_cache_inputs=True, emit_cache_outputs=True
            ),
            verbose=False,
        )

    rng = np.random.default_rng(77)
    z = rng.standard_normal((1, 4, latent_frames, 4, 4)).astype(np.float32) * 0.5
    out0 = _run_plan(init_plan, {"latents": z[:, :, :init_lat]})
    chunks = [out0["frames"]]
    if has_step:
        specs = expected_vae_cache_specs(vae_cfg, 4, 4)
        caches = {key: out0[f"{key}_out"] for key, _ in specs}
        cursor = init_lat
        for _ in range(step_chunks):
            step_inputs = {"latents": z[:, :, cursor : cursor + 2]}
            for key, _ in specs:
                step_inputs[f"{key}_in"] = caches[key]
            out_step = _run_plan(step_plan, step_inputs)
            chunks.append(out_step["frames"])
            caches = {key: out_step[f"{key}_out"] for key, _ in specs}
            cursor += 2
    trt_out = np.concatenate(chunks, axis=2)

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    with _no_tf32(), torch.no_grad():
        ref_vae = AutoencoderKLCogVideoX.from_pretrained(save_dir, torch_dtype=dtype).cuda().eval()
        ref_out = ref_vae.decode(torch.from_numpy(z).to(device="cuda", dtype=dtype)).sample
        ref_out = ref_out.float().cpu().numpy()

    assert trt_out.shape == ref_out.shape
    rel_err = float(np.max(np.abs(trt_out - ref_out)) / max(float(np.max(np.abs(ref_out))), 1e-6))
    bound = 5e-5 if precision == "fp32" else (2e-2 if precision == "fp16" else 5e-2)
    assert np.isfinite(trt_out).all()
    assert rel_err <= bound, f"VAE {precision} T={latent_frames} rel_err={rel_err:.6e} > {bound}"


def test_vae_decoder_fp16_large_groupnorm_no_overflow(tmp_path: Path) -> None:
    """Precision regression: >65504 VAE residual stream survives GroupNorm, conv_shortcut, and upsampler.

    Uses unequal block_out_channels (8, 16, 16, 32) and opposite-sign ±40000
    biases in conv_in + mid_block.resnets[0].conv2 so the residual stream
    reaches ±80000 (>65504 FP16 max) and flows through up_blocks.0.upsamplers.0
    and channel-changing conv_shortcut layers without FP16 overflow.
    """
    torch.manual_seed(13)
    vae = AutoencoderKLCogVideoX(
        in_channels=3,
        out_channels=3,
        down_block_types=("CogVideoXDownBlock3D",) * 4,
        up_block_types=("CogVideoXUpBlock3D",) * 4,
        block_out_channels=(8, 16, 16, 32),
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=4,
        norm_eps=1e-6,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    with torch.no_grad():
        # Push residual stream to ±80000 (>65504 FP16 max) across mid_block -> upsamplers.0 -> conv_shortcut.
        signs = torch.tensor([1.0, -1.0] * 16, dtype=torch.float32)
        vae.decoder.conv_in.conv.bias.copy_(signs * 40000.0)
        vae.decoder.mid_block.resnets[0].conv2.conv.bias.copy_(signs * 40000.0)
        vae.decoder.conv_out.conv.weight.mul_(0.01)
    save_dir = tmp_path / "vae_overflow"
    vae.save_pretrained(save_dir)
    vae_cfg = VaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 16, 16, 32),
        layers_per_block=1,
        groups=4,
        eps=1e-6,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
    )
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "vae_overflow",
        "fp16",
        lambda g: build_vae_decoder_network(
            g, weights, vae_cfg, 1, 2, 2, with_cache_inputs=False, emit_cache_outputs=False
        ),
        verbose=False,
    )
    z = np.random.default_rng(19).standard_normal((1, 4, 1, 2, 2)).astype(np.float32) * 0.25
    out = _run_plan(plan, {"latents": z})["frames"]
    with _no_tf32(), torch.no_grad():
        ref_vae = AutoencoderKLCogVideoX.from_pretrained(save_dir, torch_dtype=torch.float32).cuda().eval()
        ref = ref_vae.decode(torch.from_numpy(z).to(device="cuda", dtype=torch.float32)).sample
        ref = ref.float().cpu().numpy()
    assert out.shape == ref.shape
    assert np.isfinite(out).all(), "FP16 VAE decoder overflowed on large intra-group spread"
    rel_err = float(np.max(np.abs(out - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    assert rel_err <= 2e-2, f"FP16 VAE large-spread norm rel_err={rel_err:.6e} > 2e-2"


def test_vae_decoder_spatial_norm_uses_diffusers_fixed_eps(tmp_path: Path) -> None:
    """Parity test: CogVideoXSpatialNorm3D uses fixed eps=1e-6 even when config norm_eps differs."""
    torch.manual_seed(23)
    vae = AutoencoderKLCogVideoX(
        in_channels=3,
        out_channels=3,
        down_block_types=("CogVideoXDownBlock3D",) * 4,
        up_block_types=("CogVideoXUpBlock3D",) * 4,
        block_out_channels=(8, 8, 8, 8),
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=4,
        norm_eps=1e-1,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    save_dir = tmp_path / "vae_eps"
    vae.save_pretrained(save_dir)
    vae_cfg = VaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        groups=4,
        eps=1e-1,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
    )
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "vae_eps",
        "fp32",
        lambda g: build_vae_decoder_network(
            g, weights, vae_cfg, 1, 2, 2, with_cache_inputs=False, emit_cache_outputs=False
        ),
        verbose=False,
    )
    z = np.random.default_rng(29).standard_normal((1, 4, 1, 2, 2)).astype(np.float32) * 0.05
    trt_out = _run_plan(plan, {"latents": z})["frames"]
    with _no_tf32(), torch.no_grad():
        ref_vae = AutoencoderKLCogVideoX.from_pretrained(save_dir, torch_dtype=torch.float32).cuda().eval()
        ref_out = ref_vae.decode(torch.from_numpy(z).to(device="cuda", dtype=torch.float32)).sample
        ref_out = ref_out.float().cpu().numpy()
    assert trt_out.shape == ref_out.shape
    rel_err = float(np.max(np.abs(trt_out - ref_out)) / max(float(np.max(np.abs(ref_out))), 1e-6))
    assert rel_err <= 5e-5, f"VAE spatial norm eps parity rel_err={rel_err:.6e} > 5e-5"


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_transformer_wide_head_dim_uses_fp32_attention(tmp_path: Path, precision: str) -> None:
    """Precision regression: head_dim > 256 routes FP16/BF16 to explicit FP32 attention.

    Verifies the built TRT network contains no IAttentionLayer and runs softmax
    in FP32, and checks output agreement against PyTorch.
    """
    from families.cogvideo.graph_ops import Graph

    torch.manual_seed(31)
    model = CogVideoXTransformer3DModel(
        num_attention_heads=1,
        attention_head_dim=320,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        num_layers=1,
        sample_width=4,
        sample_height=4,
        sample_frames=1,
        patch_size=2,
        max_text_seq_length=4,
        use_rotary_positional_embeddings=False,
    ).eval()
    save_dir = tmp_path / f"dit_wide_head_{precision}"
    model.save_pretrained(save_dir)
    tr_cfg = TransformerConfig(
        num_layers=1,
        num_heads=1,
        head_dim=320,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        max_text_seq_length=4,
        patch_size=2,
        sample_height=4,
        sample_width=4,
        sample_frames=1,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    weights = SafetensorsDirectory(save_dir)

    # Structural path assertion: must use explicit FP32 softmax, not IAttentionLayer.
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_transformer_network(Graph(net, precision), weights, tr_cfg, 1, 4, 4, 4)
    layer_types = [net.get_layer(i).type for i in range(net.num_layers)]
    assert trt.LayerType.ATTENTION_INPUT not in layer_types
    fp32_softmaxes = [
        net.get_layer(i)
        for i in range(net.num_layers)
        if net.get_layer(i).type == trt.LayerType.SOFTMAX
        and net.get_layer(i).get_input(0).dtype == trt.float32
    ]
    assert len(fp32_softmaxes) == 1, f"expected 1 FP32 softmax layer, got {len(fp32_softmaxes)}"

    plan = _plan(
        f"dit_wide_head_{precision}",
        precision,
        lambda g: build_transformer_network(g, weights, tr_cfg, 1, 4, 4, 4),
        verbose=False,
    )
    rng = np.random.default_rng(37)
    hidden = rng.standard_normal((1, 1, 4, 4, 4)).astype(np.float32) * 0.5
    enc = rng.standard_normal((1, 4, 32)).astype(np.float32) * 0.5
    temb = get_timestep_embedding(
        torch.tensor([250], dtype=torch.long), 320, flip_sin_to_cos=True, downscale_freq_shift=0
    ).numpy()
    out = _run_plan(
        plan,
        {"hidden_states": hidden, "encoder_hidden_states": enc, "timestep_embedding": temb},
    )["noise_pred"]
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    with _no_tf32(), torch.no_grad():
        ref_model = (
            CogVideoXTransformer3DModel.from_pretrained(save_dir, torch_dtype=dtype).cuda().eval()
        )
        ref = (
            ref_model(
                hidden_states=torch.from_numpy(hidden).to(device="cuda", dtype=dtype),
                encoder_hidden_states=torch.from_numpy(enc).to(device="cuda", dtype=dtype),
                timestep=torch.tensor([250], device="cuda", dtype=torch.long),
                return_dict=False,
            )[0]
            .float()
            .cpu()
            .numpy()
        )
    assert out.shape == ref.shape
    assert np.isfinite(out).all()
    rel_err = float(np.max(np.abs(out - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    bound = 2e-2 if precision == "fp16" else 5e-2
    assert rel_err <= bound, f"wide-head DiT {precision} rel_err={rel_err:.6e} > {bound}"


def test_transformer_fp16_large_residual_stream_no_overflow(tmp_path: Path) -> None:
    """Precision regression: FP32 residual stream survives >65504 intermediate sum between blocks."""
    torch.manual_seed(41)
    model = CogVideoXTransformer3DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        num_layers=2,
        sample_width=4,
        sample_height=4,
        sample_frames=1,
        patch_size=2,
        max_text_seq_length=4,
        use_rotary_positional_embeddings=False,
    ).eval()
    with torch.no_grad():
        # Push block 0 ff.net.2 down-projection AND residual stream past FP16 max (65504)
        # with alternating signs so mean~0 and channel spread ~1e5: FP16 down-projection or
        # FP16 residual stream overflows Inf -> NaN in block 1 norm.
        d = 64
        signs = torch.tensor([1.0, -1.0] * (d // 2), dtype=torch.float32)
        model.transformer_blocks[0].norm2.linear.bias.zero_()
        model.transformer_blocks[0].norm2.linear.weight.zero_()
        model.transformer_blocks[0].norm2.linear.bias[2 * d : 3 * d].fill_(5.0)
        model.transformer_blocks[0].ff.net[0].proj.bias.fill_(100.0)
        model.transformer_blocks[0].ff.net[2].weight.copy_(signs[:, None].expand(d, 4 * d) * 3.0)
        model.transformer_blocks[0].ff.net[2].bias.zero_()
    save_dir = tmp_path / "dit_residual_overflow"
    model.save_pretrained(save_dir)
    tr_cfg = TransformerConfig(
        num_layers=2,
        num_heads=4,
        head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=32,
        max_text_seq_length=4,
        patch_size=2,
        sample_height=4,
        sample_width=4,
        sample_frames=1,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    weights = SafetensorsDirectory(save_dir)
    plan = _plan(
        "dit_residual_overflow",
        "fp16",
        lambda g: build_transformer_network(g, weights, tr_cfg, 1, 4, 4, 4),
        verbose=False,
    )
    rng = np.random.default_rng(43)
    hidden = rng.standard_normal((1, 1, 4, 4, 4)).astype(np.float32) * 0.2
    enc = rng.standard_normal((1, 4, 32)).astype(np.float32) * 0.2
    temb = get_timestep_embedding(
        torch.tensor([300], dtype=torch.long), 64, flip_sin_to_cos=True, downscale_freq_shift=0
    ).numpy()
    out = _run_plan(
        plan,
        {"hidden_states": hidden, "encoder_hidden_states": enc, "timestep_embedding": temb},
    )["noise_pred"]
    with _no_tf32(), torch.no_grad():
        ref_model = (
            CogVideoXTransformer3DModel.from_pretrained(save_dir, torch_dtype=torch.float32)
            .cuda()
            .eval()
        )
        ref = (
            ref_model(
                hidden_states=torch.from_numpy(hidden).to(device="cuda", dtype=torch.float32),
                encoder_hidden_states=torch.from_numpy(enc).to(device="cuda", dtype=torch.float32),
                timestep=torch.tensor([300], device="cuda", dtype=torch.long),
                return_dict=False,
            )[0]
            .float()
            .cpu()
            .numpy()
        )
    assert out.shape == ref.shape
    assert np.isfinite(out).all(), "FP16 DiT residual stream overflowed between transformer blocks"
    rel_err = float(np.max(np.abs(out - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    assert rel_err <= 2e-2, f"FP16 DiT residual overflow test rel_err={rel_err:.6e} > 2e-2"


def test_graph_constant_rejects_non_finite_fp32() -> None:
    """Graph.constant rejects NaN/Inf weights in FP32 and BF16 overflow during cast."""
    from families.cogvideo.graph_ops import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(net, "fp32")
    with pytest.raises(ValueError, match="non-finite"):
        graph.constant(np.array([1.0, np.nan], dtype=np.float32), trt.float32)
    with pytest.raises(ValueError, match="non-finite"):
        graph.constant(np.array([1.0, np.inf], dtype=np.float32), trt.float32)
    with pytest.raises(ValueError, match="overflows BF16"):
        graph.constant(np.array([np.finfo(np.float32).max], dtype=np.float32), trt.bfloat16)


def test_transformer_unsupported_narrow_head_dim_uses_fp32_attention(tmp_path: Path) -> None:
    """head_dim=12 (below 16 / not multiple of 8) routes to FP32 attention instead of failing fused build."""
    from families.cogvideo.graph_ops import Graph

    torch.manual_seed(51)
    model = CogVideoXTransformer3DModel(
        num_attention_heads=4,
        attention_head_dim=12,
        in_channels=4,
        out_channels=4,
        time_embed_dim=16,
        text_embed_dim=16,
        num_layers=1,
        sample_width=4,
        sample_height=4,
        sample_frames=1,
        patch_size=2,
        max_text_seq_length=4,
        use_rotary_positional_embeddings=False,
    ).eval()
    save_dir = tmp_path / "dit_head12"
    model.save_pretrained(save_dir)
    tr_cfg = TransformerConfig(
        num_layers=1,
        num_heads=4,
        head_dim=12,
        in_channels=4,
        out_channels=4,
        time_embed_dim=16,
        text_embed_dim=16,
        max_text_seq_length=4,
        patch_size=2,
        sample_height=4,
        sample_width=4,
        sample_frames=1,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    weights = SafetensorsDirectory(save_dir)
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_transformer_network(Graph(net, "fp16"), weights, tr_cfg, 1, 4, 4, 4)
    layer_types = [net.get_layer(i).type for i in range(net.num_layers)]
    assert trt.LayerType.ATTENTION_INPUT not in layer_types
    plan = _plan(
        "dit_head12",
        "fp16",
        lambda g: build_transformer_network(g, weights, tr_cfg, 1, 4, 4, 4),
        verbose=False,
    )
    assert plan.nbytes > 0


def test_t5_relative_position_buckets_exact_cuda_parity() -> None:
    """Verify relative_position_buckets(226, 32, 128) matches CUDA T5Attention exactly."""
    from transformers.models.t5.modeling_t5 import T5Attention

    from families.cogvideo.text_encoder_builder import relative_position_buckets

    pos = torch.arange(226, dtype=torch.long, device="cuda")
    ref = (
        T5Attention._relative_position_bucket(
            pos[None, :] - pos[:, None],
            bidirectional=True,
            num_buckets=32,
            max_distance=128,
        )
        .cpu()
        .numpy()
    )
    got = relative_position_buckets(226, 32, 128)
    assert got.shape == ref.shape
    assert np.array_equal(got, ref)
