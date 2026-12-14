# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoencoderKLCogVideoX 3D causal decoder TensorRT graphs.

``AutoencoderKLCogVideoX._decode`` processes the latent sequence in temporal
chunks of 2 frames (with the initial chunk holding ``2 + (T_lat % 2)`` frames
when ``T_lat >= 3`` and odd, or ``1`` when ``T_lat == 1``), carrying the last 2
input frames of every 3x3x3 causal convolution across chunks in ``conv_cache``.

We build:
- ``vae_decoder_init.plan`` for chunk 0 (no input caches; outputs caches if
  ``has_next_chunks`` is true);
- ``vae_decoder_step.plan`` for every subsequent 2-frame chunk (takes and
  returns the exact causal conv caches).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import SafetensorsDirectory, VaeConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph_ops import Graph


def vae_chunk_plan(latent_frames: int) -> tuple[int, int]:
    """Return ``(init_latent_frames, step_chunk_count)`` matching ``AutoencoderKLCogVideoX._decode``."""
    if latent_frames < 1:
        raise ValueError(f"latent_frames must be >= 1, got {latent_frames}")
    if latent_frames == 1:
        return 1, 0
    if latent_frames == 2:
        return 2, 0
    if latent_frames % 2 == 1:
        return 3, (latent_frames - 3) // 2
    return 2, (latent_frames - 2) // 2


def decoded_chunk_frames(latent_chunk: int, temporal_compression_ratio: int) -> int:
    """Output frame count of one decoder chunk (matches ``CogVideoXUpsample3D``)."""
    levels = temporal_compression_ratio.bit_length() - 1
    frames = latent_chunk
    for _ in range(levels):
        if frames > 1 and frames % 2 == 1:
            frames = 1 + 2 * (frames - 1)
        elif frames > 1:
            frames = 2 * frames
    return frames


def expected_vae_decoder_tensors(config: VaeConfig) -> dict[str, tuple[int, ...]]:
    """Exact tensor names and shapes required in ``vae/`` safetensors for the decoder."""
    rev = list(reversed(config.block_out_channels))
    z_ch = config.latent_channels
    expected: dict[str, tuple[int, ...]] = {
        "decoder.conv_in.conv.weight": (rev[0], z_ch, 3, 3, 3),
        "decoder.conv_in.conv.bias": (rev[0],),
        "decoder.norm_out.norm_layer.weight": (rev[-1],),
        "decoder.norm_out.norm_layer.bias": (rev[-1],),
        "decoder.norm_out.conv_y.conv.weight": (rev[-1], z_ch, 1, 1, 1),
        "decoder.norm_out.conv_y.conv.bias": (rev[-1],),
        "decoder.norm_out.conv_b.conv.weight": (rev[-1], z_ch, 1, 1, 1),
        "decoder.norm_out.conv_b.conv.bias": (rev[-1],),
        "decoder.conv_out.conv.weight": (config.out_channels, rev[-1], 3, 3, 3),
        "decoder.conv_out.conv.bias": (config.out_channels,),
    }

    def add_resnet(prefix: str, in_ch: int, out_ch: int) -> None:
        expected[f"{prefix}.norm1.norm_layer.weight"] = (in_ch,)
        expected[f"{prefix}.norm1.norm_layer.bias"] = (in_ch,)
        expected[f"{prefix}.norm1.conv_y.conv.weight"] = (in_ch, z_ch, 1, 1, 1)
        expected[f"{prefix}.norm1.conv_y.conv.bias"] = (in_ch,)
        expected[f"{prefix}.norm1.conv_b.conv.weight"] = (in_ch, z_ch, 1, 1, 1)
        expected[f"{prefix}.norm1.conv_b.conv.bias"] = (in_ch,)
        expected[f"{prefix}.conv1.conv.weight"] = (out_ch, in_ch, 3, 3, 3)
        expected[f"{prefix}.conv1.conv.bias"] = (out_ch,)
        expected[f"{prefix}.norm2.norm_layer.weight"] = (out_ch,)
        expected[f"{prefix}.norm2.norm_layer.bias"] = (out_ch,)
        expected[f"{prefix}.norm2.conv_y.conv.weight"] = (out_ch, z_ch, 1, 1, 1)
        expected[f"{prefix}.norm2.conv_y.conv.bias"] = (out_ch,)
        expected[f"{prefix}.norm2.conv_b.conv.weight"] = (out_ch, z_ch, 1, 1, 1)
        expected[f"{prefix}.norm2.conv_b.conv.bias"] = (out_ch,)
        expected[f"{prefix}.conv2.conv.weight"] = (out_ch, out_ch, 3, 3, 3)
        expected[f"{prefix}.conv2.conv.bias"] = (out_ch,)
        if in_ch != out_ch:
            expected[f"{prefix}.conv_shortcut.weight"] = (out_ch, in_ch, 1, 1, 1)
            expected[f"{prefix}.conv_shortcut.bias"] = (out_ch,)

    for r in range(2):
        add_resnet(f"decoder.mid_block.resnets.{r}", rev[0], rev[0])

    prev_ch = rev[0]
    for block_idx, out_ch in enumerate(rev):
        for r in range(config.layers_per_block + 1):
            in_ch = prev_ch if r == 0 else out_ch
            add_resnet(f"decoder.up_blocks.{block_idx}.resnets.{r}", in_ch, out_ch)
        if block_idx < len(rev) - 1:
            expected[f"decoder.up_blocks.{block_idx}.upsamplers.0.conv.weight"] = (
                out_ch,
                out_ch,
                3,
                3,
            )
            expected[f"decoder.up_blocks.{block_idx}.upsamplers.0.conv.bias"] = (out_ch,)
        prev_ch = out_ch
    return expected


def expected_vae_cache_specs(
    config: VaeConfig,
    latent_height: int,
    latent_width: int,
) -> list[tuple[str, tuple[int, int, int, int, int]]]:
    """Ordered list of ``(cache_key, [1, C, 2, H, W])`` for every 3x3x3 causal conv."""
    rev = list(reversed(config.block_out_channels))
    specs: list[tuple[str, tuple[int, int, int, int, int]]] = []

    def add(channels: int, height: int, width: int) -> None:
        specs.append((f"cache_{len(specs):02d}", (1, channels, 2, height, width)))

    h, w = latent_height, latent_width
    add(config.latent_channels, h, w)  # conv_in
    for _ in range(2):  # mid_block
        add(rev[0], h, w)
        add(rev[0], h, w)
    prev_ch = rev[0]
    for block_idx, out_ch in enumerate(rev):
        for r in range(config.layers_per_block + 1):
            in_ch = prev_ch if r == 0 else out_ch
            add(in_ch, h, w)
            add(out_ch, h, w)
        if block_idx < len(rev) - 1:
            h *= 2
            w *= 2
        prev_ch = out_ch
    add(rev[-1], h, w)  # conv_out
    return specs


def _causal_conv3d(
    graph: Graph,
    tensor: trt.ITensor,
    weight: object,
    bias: object,
    cache_in: trt.ITensor | None,
) -> tuple[trt.ITensor, trt.ITensor]:
    """``CogVideoXCausalConv3d`` (kernel=3, pad_mode='first')."""
    n, c, t, h, w = tensor.shape
    if cache_in is None:
        first = graph.slice(tensor, (0, 0, 0, 0, 0), (n, c, 1, h, w))
        padded = graph.concat([first, first, tensor], axis=2)
    else:
        padded = graph.concat([cache_in, tensor], axis=2)
    # Last 2 frames of padded input become next chunk's cache (matches inputs[:, :, -2:]).
    cache_out = graph.slice(padded, (0, 0, t, 0, 0), (n, c, 2, h, w))
    out = graph.conv3d(padded, weight, bias, padding=(0, 1, 1))
    return out, cache_out


_SPATIAL_NORM_EPS = 1e-6


def _spatial_norm_3d(
    graph: Graph,
    weights: SafetensorsDirectory,
    prefix: str,
    f: trt.ITensor,
    zq: trt.ITensor,
    groups: int,
) -> trt.ITensor:
    """``CogVideoXSpatialNorm3D`` with FP32 GroupNorm (fixed eps=1e-6 as in diffusers) and FP32 modulation."""
    import tensorrt as trt

    _, _, tf, hf, wf = f.shape
    nz, cz, tz, _, _ = zq.shape
    if tf > 1 and tf % 2 == 1:
        z_first = graph.slice(zq, (0, 0, 0, 0, 0), (nz, cz, 1, zq.shape[3], zq.shape[4]))
        z_rest = graph.slice(zq, (0, 0, 1, 0, 0), (nz, cz, tz - 1, zq.shape[3], zq.shape[4]))
        z_first = graph.resize_nearest_nd(z_first, (nz, cz, 1, hf, wf))
        z_rest = graph.resize_nearest_nd(z_rest, (nz, cz, tf - 1, hf, wf))
        zq_interp = graph.concat([z_first, z_rest], axis=2)
    else:
        zq_interp = graph.resize_nearest_nd(zq, (nz, cz, tf, hf, wf))

    conv_y = graph.conv3d(
        zq_interp,
        weights[f"{prefix}.conv_y.conv.weight"],
        weights[f"{prefix}.conv_y.conv.bias"],
        padding=(0, 0, 0),
    )
    conv_b = graph.conv3d(
        zq_interp,
        weights[f"{prefix}.conv_b.conv.weight"],
        weights[f"{prefix}.conv_b.conv.bias"],
        padding=(0, 0, 0),
    )
    norm_f = graph.group_norm_3d(
        f,
        groups,
        weights[f"{prefix}.norm_layer.weight"],
        weights[f"{prefix}.norm_layer.bias"],
        _SPATIAL_NORM_EPS,
        output_dtype=trt.float32,
    )
    return graph.add(
        graph.mul(norm_f, graph.cast(conv_y, trt.float32)),
        graph.cast(conv_b, trt.float32),
    )


def _upsample_3d(
    graph: Graph,
    weights: SafetensorsDirectory,
    prefix: str,
    tensor: trt.ITensor,
    compress_time: bool,
) -> trt.ITensor:
    """``CogVideoXUpsample3D``: nearest 3D/2D resize followed by framewise 2D 3x3 conv."""
    n, c, t, h, w = tensor.shape
    if compress_time:
        if t > 1 and t % 2 == 1:
            x_first = graph.slice(tensor, (0, 0, 0, 0, 0), (n, c, 1, h, w))
            x_rest = graph.slice(tensor, (0, 0, 1, 0, 0), (n, c, t - 1, h, w))
            x_first = graph.resize_nearest_nd(x_first, (n, c, 1, 2 * h, 2 * w))
            x_rest = graph.resize_nearest_nd(x_rest, (n, c, 2 * (t - 1), 2 * h, 2 * w))
            tensor = graph.concat([x_first, x_rest], axis=2)
        elif t > 1:
            tensor = graph.resize_nearest_nd(tensor, (n, c, 2 * t, 2 * h, 2 * w))
        else:
            tensor = graph.resize_nearest_nd(tensor, (n, c, 1, 2 * h, 2 * w))
    else:
        tensor = graph.resize_nearest_nd(tensor, (n, c, t, 2 * h, 2 * w))

    n2, c2, t2, h2, w2 = tensor.shape
    # Framewise 2D conv: [1, C, T, H, W] -> [T, C, H, W] -> conv2d -> [1, C, T, H, W]
    flat = graph.reshape(graph.transpose(tensor, (0, 2, 1, 3, 4)), (n2 * t2, c2, h2, w2))
    conv = graph.conv2d(
        flat,
        weights[f"{prefix}.conv.weight"],
        weights[f"{prefix}.conv.bias"],
        stride=1,
        padding=1,
    )
    return graph.transpose(graph.reshape(conv, (n2, t2, c2, h2, w2)), (0, 2, 1, 3, 4))


def build_vae_decoder_network(
    graph: Graph,
    weights: SafetensorsDirectory,
    config: VaeConfig,
    latent_chunk_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    with_cache_inputs: bool,
    emit_cache_outputs: bool,
) -> None:
    """Build one CogVideoX 3D VAE decoder chunk network (init or step)."""
    import tensorrt as trt

    weights.require_tensors(expected_vae_decoder_tensors(config))
    network = graph.network
    compute = graph.dtype
    cache_specs = expected_vae_cache_specs(config, latent_height, latent_width)

    latents_in = network.add_input(
        "latents",
        trt.float32,
        (1, config.latent_channels, latent_chunk_frames, latent_height, latent_width),
    )
    zq = graph.cast(latents_in, compute)

    cache_inputs: list[trt.ITensor | None] = []
    if with_cache_inputs:
        for key, shape in cache_specs:
            cin = network.add_input(f"{key}_in", trt.float32, shape)
            cache_inputs.append(graph.cast(cin, compute))
    else:
        cache_inputs = [None] * len(cache_specs)

    cache_outputs: list[trt.ITensor] = []
    cache_idx = 0

    def next_causal(tensor: trt.ITensor, prefix: str) -> trt.ITensor:
        nonlocal cache_idx
        out, cout = _causal_conv3d(
            graph,
            tensor,
            weights[f"{prefix}.conv.weight"],
            weights[f"{prefix}.conv.bias"],
            cache_inputs[cache_idx],
        )
        cache_outputs.append(cout)
        cache_idx += 1
        return out

    stream_conv_dtype = trt.float32 if compute == trt.float16 else compute

    def resnet_block(tensor: trt.ITensor, prefix: str, in_ch: int, out_ch: int) -> trt.ITensor:
        h = _spatial_norm_3d(graph, weights, f"{prefix}.norm1", tensor, zq, config.groups)
        h = graph.cast(graph.silu(h), compute)
        h = next_causal(h, f"{prefix}.conv1")
        h = _spatial_norm_3d(graph, weights, f"{prefix}.norm2", h, zq, config.groups)
        h = graph.cast(graph.silu(h), compute)
        h = next_causal(h, f"{prefix}.conv2")
        shortcut = tensor
        if in_ch != out_ch:
            shortcut = graph.conv3d(
                graph.cast(tensor, stream_conv_dtype),
                weights[f"{prefix}.conv_shortcut.weight"],
                weights[f"{prefix}.conv_shortcut.bias"],
                padding=(0, 0, 0),
            )
        return graph.add(graph.cast(h, trt.float32), graph.cast(shortcut, trt.float32))

    rev = list(reversed(config.block_out_channels))
    temporal_levels = config.temporal_compression_ratio.bit_length() - 1

    hidden = next_causal(zq, "decoder.conv_in")

    # Mid block (2 resnets)
    for r in range(2):
        hidden = resnet_block(hidden, f"decoder.mid_block.resnets.{r}", rev[0], rev[0])

    # Up blocks
    prev_ch = rev[0]
    for block_idx, out_ch in enumerate(rev):
        for r in range(config.layers_per_block + 1):
            in_ch = prev_ch if r == 0 else out_ch
            hidden = resnet_block(hidden, f"decoder.up_blocks.{block_idx}.resnets.{r}", in_ch, out_ch)
        if block_idx < len(rev) - 1:
            hidden = _upsample_3d(
                graph,
                weights,
                f"decoder.up_blocks.{block_idx}.upsamplers.0",
                graph.cast(hidden, stream_conv_dtype),
                compress_time=block_idx < temporal_levels,
            )
        prev_ch = out_ch

    # Post-process
    hidden = _spatial_norm_3d(graph, weights, "decoder.norm_out", hidden, zq, config.groups)
    hidden = graph.cast(graph.silu(hidden), compute)
    hidden = next_causal(hidden, "decoder.conv_out")

    if cache_idx != len(cache_specs):
        raise RuntimeError(f"internal VAE cache count mismatch: {cache_idx} vs {len(cache_specs)}")

    frames = graph.cast(hidden, trt.float32)
    frames.name = "frames"
    network.mark_output(frames)

    if emit_cache_outputs:
        for (key, _), cout in zip(cache_specs, cache_outputs, strict=True):
            out_f32 = graph.cast(cout, trt.float32)
            out_f32.name = f"{key}_out"
            network.mark_output(out_f32)
