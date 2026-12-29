# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BART generator math for RAG's one-document provided-context path."""

from pathlib import Path
import torch


class EncoderGraph(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.encoder = generator.model.encoder

    def forward(self, input_ids, attention_mask):
        # The engine inputs and outputs stay FP32 for every build precision.
        dtype = self.encoder.embed_tokens.weight.dtype
        mask = (1 - attention_mask.to(dtype)[:, None, None, :]).expand(
            1, 1, 300, 300
        ) * torch.finfo(dtype).min
        return self.encoder(
            input_ids=input_ids.to(torch.int64), attention_mask=mask, return_dict=True
        ).last_hidden_state.float()


class DecoderGraph(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.decoder = generator.model.decoder
        self.head = generator.lm_head
        self.register_buffer("bias", generator.final_logits_bias)

    def forward(self, decoder_ids, encoder_hidden, attention_mask):
        dtype = self.bias.dtype
        positions = torch.arange(decoder_ids.shape[1], device=decoder_ids.device)
        causal = torch.where(
            positions[:, None] >= positions[None, :],
            torch.zeros((), dtype=dtype, device=decoder_ids.device),
            torch.full((), torch.finfo(dtype).min, dtype=dtype, device=decoder_ids.device),
        )[None, None]
        cross = (1 - attention_mask.to(dtype)[:, None, None, :]).expand(
            1, 1, decoder_ids.shape[1], 300
        ) * torch.finfo(dtype).min
        output = self.decoder(
            input_ids=decoder_ids.to(torch.int64),
            attention_mask=causal,
            encoder_hidden_states=encoder_hidden.to(dtype),
            encoder_attention_mask=cross,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        return (self.head(output[:, -1]) + self.bias).float()


def export_plan(module, inputs, names, output, directory: Path, verbose=False, decoder=False):
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = {"decoder_ids": {1: "decoder_length"}} if decoder else None
    with torch.inference_mode():
        torch.onnx.export(
            module.eval(),
            inputs,
            str(path),
            input_names=list(names),
            output_names=[output],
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
            "rag import failed: "
            + "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    if [network.get_input(i).name for i in range(network.num_inputs)] != list(names):
        raise ValueError("rag graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if decoder:
        profile = builder.create_optimization_profile()
        profile.set_shape("decoder_ids", (1, 1), (1, 8), (1, 32))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("rag TensorRT component build failed")
    return bytes(plan)
