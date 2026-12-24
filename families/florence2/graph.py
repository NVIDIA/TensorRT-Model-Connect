# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static DaViT/BART encoder and greedy decoder operations for TensorRT."""

import tensorrt as trt
import torch


class Encoder(torch.nn.Module):
    def __init__(self, model, text_ids):
        super().__init__()
        self.model = model.model
        self.register_buffer(
            "text_embeddings", self.model.get_input_embeddings()(text_ids).detach()
        )

    def forward(self, pixels):
        # The engine inputs and outputs stay FP32 for every build precision.
        pixels = pixels.to(self.text_embeddings.dtype)
        image = self.model.get_image_features(pixels).pooler_output
        embeddings = torch.cat((image, self.text_embeddings), dim=1)
        return self.model.language_model.encoder(inputs_embeds=embeddings).last_hidden_state.float()


class Decoder(torch.nn.Module):
    def __init__(self, model, capacity):
        super().__init__()
        self.decoder = model.model.language_model.decoder
        self.head = model.lm_head
        mask = torch.full((1, 1, capacity, capacity), -torch.inf, dtype=torch.float32).triu(diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, ids, step, encoder_states):
        hidden = self.decoder(
            input_ids=ids,
            attention_mask=self.mask,
            encoder_hidden_states=encoder_states.to(self.mask.dtype),
            use_cache=False,
        ).last_hidden_state
        return self.head(hidden.index_select(1, step)).float()


def build_plan(module, inputs, names, output, directory, verbose):
    directory.mkdir()
    onnx_path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            module,
            inputs,
            str(onnx_path),
            input_names=names,
            output_names=[output],
            opset_version=18,
            dynamo=False,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Florence-2 {output} ONNX import failed:\n{errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 2
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"Florence-2 failed to build the {output} engine")
    return bytes(plan)
