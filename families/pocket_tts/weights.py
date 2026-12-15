# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from .support import VOICE_FILE


def _parameters():
    groups = {name: {} for name in ("assets", "backbone", "flow", "codec")}
    groups["assets"] = {
        "flow_lm.conditioner.embed.weight": (4001, 1024),
        "flow_lm.bos_emb": (32,),
    }

    def linear(group, prefix, out_features, in_features, *, bias):
        group[prefix + ".weight"] = (out_features, in_features)
        if bias:
            group[prefix + ".bias"] = (out_features,)

    def norm(group, prefix, width):
        group[prefix + ".weight"] = (width,)
        group[prefix + ".bias"] = (width,)

    def transformer(group, prefix, count, width, *, codec=False):
        for index in range(count):
            layer = f"{prefix}.layers.{index}"
            for name in ("norm1", "norm2"):
                norm(group, f"{layer}.{name}", width)
            linear(group, layer + ".self_attn.in_proj", width * 3, width, bias=False)
            linear(group, layer + ".self_attn.out_proj", width, width, bias=False)
            feedforward = layer + ".gating" if codec else layer
            linear(group, feedforward + ".linear1", 4 * width, width, bias=False)
            linear(group, feedforward + ".linear2", width, 4 * width, bias=False)
            if codec:
                group[layer + ".layer_scale_1.scale"] = (width,)
                group[layer + ".layer_scale_2.scale"] = (width,)

    backbone = groups["backbone"]
    transformer(backbone, "flow_lm.transformer", 6, 1024)
    norm(backbone, "flow_lm.out_norm", 1024)
    linear(backbone, "flow_lm.out_eos", 1, 1024, bias=True)

    flow = groups["flow"]
    flow["flow_lm.input_linear.weight"] = (1024, 32)
    prefix = "flow_lm.flow_net"
    linear(flow, prefix + ".input_proj", 512, 32, bias=True)
    linear(flow, prefix + ".cond_embed", 512, 1024, bias=True)
    for index in range(2):
        step = f"{prefix}.time_embed.{index}"
        flow[step + ".freqs"] = (128,)
        linear(flow, step + ".mlp.0", 512, 256, bias=True)
        linear(flow, step + ".mlp.2", 512, 512, bias=True)
        flow[step + ".mlp.3.alpha"] = (512,)
    for index in range(6):
        block = f"{prefix}.res_blocks.{index}"
        norm(flow, block + ".in_ln", 512)
        linear(flow, block + ".adaLN_modulation.1", 1536, 512, bias=True)
        linear(flow, block + ".mlp.0", 512, 512, bias=True)
        linear(flow, block + ".mlp.2", 512, 512, bias=True)
    linear(flow, prefix + ".final_layer.adaLN_modulation.1", 1024, 512, bias=True)
    linear(flow, prefix + ".final_layer.linear", 32, 512, bias=True)

    codec = groups["codec"]
    codec.update(
        {
            "flow_lm.emb_mean": (32,),
            "flow_lm.emb_std": (32,),
            "mimi.quantizer.output_proj.weight": (512, 1, 32),
            "mimi.upsample.convtr.convtr.convtr.weight": (512, 32, 1),
        }
    )
    transformer(codec, "mimi.decoder_transformer.transformer", 2, 512, codec=True)

    def conv(prefix, channels_out, kernel, channels_in):
        codec[prefix + ".weight"] = (channels_out, kernel, channels_in)
        codec[prefix + ".bias"] = (channels_out,)

    conv("mimi.decoder.init_conv1d.conv.conv", 512, 7, 512)
    for index, ratio in enumerate((6, 5, 4)):
        prefix = f"mimi.decoder.layers.{index}"
        width = 256 // (2**index)
        conv(prefix + ".upsample.convtr.convtr", width, 2 * ratio, width * 2)
        conv(prefix + ".residuals.0.block.0.conv.conv", width // 2, 3, width)
        conv(prefix + ".residuals.0.block.1.conv.conv", width, 1, width // 2)
    conv("mimi.decoder.final_conv1d.conv.conv", 1, 3, 64)
    return groups


def _read_tensor(archive, name, shape, dtype):
    import torch

    if name not in archive.keys():
        raise ValueError(f"Pocket TTS checkpoint is missing {name}")
    header = archive.get_slice(name)
    if tuple(header.get_shape()) != shape or header.get_dtype() != dtype:
        raise ValueError(f"Pocket TTS tensor {name} must have shape {shape} and type {dtype}")
    value = archive.get_tensor(name).float()
    if not torch.isfinite(value).all():
        raise ValueError(f"Pocket TTS tensor {name} must be finite")
    return value


def _require_known_inference_keys(names, expected):
    # These sections only encode an external audio prompt. The voice sidecar
    # already contains the conditioning sequence consumed by FlowLM.
    unused = ("mimi.encoder.", "mimi.encoder_transformer.", "mimi.downsample.")
    unexpected = sorted(
        name
        for name in set(names) - expected
        if name != "speaker_proj_weight" and not name.startswith(unused)
    )
    if unexpected:
        raise ValueError(f"unexpected Pocket TTS checkpoint tensors: {', '.join(unexpected)}")


def load_weights(root):
    from safetensors import safe_open

    groups = _parameters()
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as archive:
        expected = set().union(*groups.values())
        _require_known_inference_keys(archive.keys(), expected)
        weights = {
            group: {
                name: _read_tensor(archive, name, shape, "BF16")
                for name, shape in parameters.items()
            }
            for group, parameters in groups.items()
        }
    return weights, _read_voice(root / VOICE_FILE)


def _read_voice(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as archive:
        if archive.keys() != ["audio_prompt"]:
            raise ValueError("Pocket TTS voice file must contain only audio_prompt")
        return _read_tensor(archive, "audio_prompt", (1, 125, 1024), "F32")
