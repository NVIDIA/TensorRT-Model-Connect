# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The three mathematical components of Sana; TensorRT owns GPU lowering."""

from pathlib import Path
import torch
import tensorrt as trt


class TextGraph(torch.nn.Module):
    """Gemma 2 hidden states; the engine returns FP32 at every precision."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids.to(torch.int64),
            attention_mask=attention_mask.to(torch.int64),
            use_cache=False,
            return_dict=False,
        )[0].float()


class FP32CrossAttention:
    """``SanaAttnProcessor2_0`` with the cross-attention scores and softmax in FP32.

    The text-conditioned query reaches a few thousand, so BF16 scores cannot
    resolve the softmax over the 300 text rows. The unconditional (empty
    prompt) branch, whose mask keeps one or two rows, is then wrong. The
    projections and the value product keep the build precision.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        batch_size, sequence_length, _ = context.shape
        query = attn.to_q(hidden_states)
        key = attn.to_k(context)
        value = attn.to_v(context)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        head_dim = key.shape[-1] // attn.heads
        query, key, value = (
            item.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            for item in (query, key, value)
        )
        scores = torch.matmul(query.float() * attn.scale, key.float().transpose(-1, -2))
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            scores = (
                scores
                + attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1]).float()
            )
        result = torch.matmul(torch.softmax(scores, dim=-1).to(value.dtype), value)
        result = result.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        result = attn.to_out[1](attn.to_out[0](result))
        return result / attn.rescale_output_factor


def fp32_cross_attention(model):
    """Run the cross-attention scores of a reduced-precision ``model`` in FP32."""
    if model.dtype != torch.float32:
        for block in model.transformer_blocks:
            if block.attn2 is not None:
                block.attn2.set_processor(FP32CrossAttention())
    return model


class DenoisingGraph(torch.nn.Module):
    """Flow prediction with FP32 inputs and output around the model's compute type."""

    def __init__(self, model):
        super().__init__()
        self.model = fp32_cross_attention(model)

    def forward(self, sample, timestep, encoder_hidden_states, encoder_attention_mask):
        dtype = self.model.dtype
        return self.model(
            sample.to(dtype),
            encoder_hidden_states=encoder_hidden_states.to(dtype),
            encoder_attention_mask=encoder_attention_mask.to(torch.int64),
            timestep=timestep,
            return_dict=False,
        )[0].float()


class DecodeGraph(torch.nn.Module):
    """DC autoencoder decoding with FP32 latents and pixels."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents):
        return self.model.decode(latents.to(self.model.dtype), return_dict=False)[0].float()


def export_plan(
    module,
    inputs,
    names,
    output,
    directory: Path,
    *,
    text_lengths=None,
    verbose=False,
    detailed=False,
):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = (
        None
        if text_lengths is None
        else {
            "input_ids": {1: "text_length"},
            "attention_mask": {1: "text_length"},
            "hidden_states": {1: "text_length"},
        }
    )
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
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
            "sana graph import failed: "
            + "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        )
    if [network.get_input(index).name for index in range(network.num_inputs)] != list(names):
        raise ValueError("sana graph inputs disagree with the native component contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if detailed:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if text_lengths is not None:
        minimum, maximum = text_lengths
        profile = builder.create_optimization_profile()
        for name in names:
            profile.set_shape(name, (1, minimum), (1, maximum), (1, maximum))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("sana TensorRT component build failed")
    return bytes(plan)
