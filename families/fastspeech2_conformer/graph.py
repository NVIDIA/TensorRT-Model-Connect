# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conformer acoustics, native duration expansion boundary and HiFi-GAN.

The decoder and vocoder build in fp16 by default (``Fp16Graph``: fp16 weights and
compute, layer norms in fp32, fp32 inputs and outputs) and the acoustic model always
builds in fp32, so the predicted durations and the frame count match the fp32 model.
"""

from pathlib import Path
import torch


class AcousticGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        mask = torch.ones_like(input_ids, dtype=torch.float32)
        hidden = self.model.encoder(
            input_ids.to(torch.int64), mask.unsqueeze(-2), return_dict=True
        )[0]
        padding = torch.zeros_like(input_ids, dtype=torch.bool).unsqueeze(-1)
        pitch = self.model.pitch_predictor(hidden, padding)
        energy = self.model.energy_predictor(hidden, padding)
        duration = self.model.duration_predictor(hidden).to(torch.int32)
        return hidden + self.model.energy_embed(energy) + self.model.pitch_embed(pitch), duration


class DecoderGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder
        self.postnet = model.speech_decoder_postnet

    def forward(self, hidden):
        return self.postnet(self.decoder(hidden, None, return_dict=True)[0])[1]


class _Fp32LayerNorm(torch.nn.Module):
    """LayerNorm that takes its statistics and affine term in fp32 inside an fp16 graph."""

    def __init__(self, norm):
        super().__init__()
        self.shape, self.eps = norm.normalized_shape, norm.eps
        self.weight = torch.nn.Parameter(norm.weight.detach().float(), requires_grad=False)
        self.bias = torch.nn.Parameter(norm.bias.detach().float(), requires_grad=False)

    def forward(self, value):
        normalized = torch.nn.functional.layer_norm(
            value.float(), self.shape, self.weight, self.bias, self.eps
        )
        return normalized.to(value.dtype)


class Fp16Graph(torch.nn.Module):
    """Run ``module`` in fp16 behind fp32 inputs and outputs; layer norms stay fp32."""

    def __init__(self, module):
        super().__init__()
        self.module = module.half()
        for name, child in list(self.module.named_modules()):
            if isinstance(child, torch.nn.LayerNorm):
                parent, _, leaf = name.rpartition(".")
                setattr(self.module.get_submodule(parent), leaf, _Fp32LayerNorm(child))

    def forward(self, value):
        return self.module(value.half()).float()


def export_plan(
    module, inputs, names, outputs, directory: Path, max_length, *, verbose=False, device="cpu"
):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = {name: {1: "length"} for name in names + outputs}
    if outputs == ("audio",):
        axes["audio"] = {1: "samples"}
    with torch.inference_mode():
        torch.onnx.export(
            module.to(device).eval(),
            tuple(value.to(device) for value in inputs),
            str(path),
            input_names=list(names),
            output_names=list(outputs),
            dynamic_axes=axes,
            opset_version=17,
            dynamo=False,
            external_data=True,
            do_constant_folding=True,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(
            "fastspeech2_conformer graph import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("fastspeech2_conformer graph inputs disagree with the native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    shape = list(inputs[0].shape)
    minimum = shape.copy()
    minimum[1] = 1
    maximum = shape.copy()
    maximum[1] = max_length
    profile.set_shape(names[0], tuple(minimum), tuple(shape), tuple(maximum))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("fastspeech2_conformer TensorRT component build failed")
    return bytes(plan)
