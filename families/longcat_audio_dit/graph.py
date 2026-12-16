# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mathematical components for prompt-conditioned audio flow generation."""
from pathlib import Path
import torch


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        output = self.model(input_ids=input_ids.to(torch.int64),
            attention_mask=torch.ones_like(input_ids, dtype=torch.int64), output_hidden_states=True)
        last = torch.nn.functional.layer_norm(output.last_hidden_state, (768,), eps=1e-6)
        first = torch.nn.functional.layer_norm(output.hidden_states[0], (768,), eps=1e-6)
        return last + first


class AudioBlockGraph(torch.nn.Module):
    """Fixed feature-axis normalization for the published global-AdaLN block."""
    def __init__(self, source):
        super().__init__()
        if source.adaln_type != "global" or not source.use_cross_attn:
            raise NotImplementedError("longcat_audio_dit implements global adaptive normalization")
        self.source = source

    def forward(self, hidden_states, timestep_embed, cond, mask, cond_mask, rope, cond_rope,
                adaln_global_out):
        block = self.source
        adaptive = adaln_global_out + block.adaln_scale_shift.unsqueeze(0)
        gate_sa, scale_sa, shift_sa, gate_ffn, scale_ffn, shift_ffn = adaptive.chunk(6, dim=-1)
        normalized = torch.nn.functional.layer_norm(hidden_states.float(), (1536,), eps=1e-6)
        normalized = normalized * (1 + scale_sa[:, None]) + shift_sa[:, None]
        attended = block.self_attn(normalized, attention_mask=mask, audio_rotary_emb=rope)
        hidden_states = hidden_states + gate_sa.unsqueeze(1) * attended
        cross = block.cross_attn(hidden_states=block.cross_attn_norm(hidden_states),
            encoder_hidden_states=block.cross_attn_norm_c(cond), post_attention_mask=mask,
            attention_mask=cond_mask, audio_rotary_emb=rope, prompt_rotary_emb=cond_rope)
        hidden_states = hidden_states + cross
        normalized = torch.nn.functional.layer_norm(hidden_states.float(), (1536,), eps=1e-6)
        normalized = normalized * (1 + scale_ffn[:, None]) + shift_ffn[:, None]
        return hidden_states + gate_ffn.unsqueeze(1) * block.ffn(normalized)


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.blocks = torch.nn.ModuleList(AudioBlockGraph(block) for block in self.model.blocks)

    def forward(self, sample, timestep, conditioning):
        text_mask = torch.ones(conditioning.shape[:2], dtype=torch.bool, device=conditioning.device)
        audio_mask = torch.ones(sample.shape[:2], dtype=torch.bool, device=sample.device)
        return self.model(hidden_states=sample, encoder_hidden_states=conditioning,
            encoder_attention_mask=text_mask, timestep=timestep, attention_mask=audio_mask,
            latent_cond=torch.zeros_like(sample), return_dict=False)[0]


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents):
        return self.model.decode(latents.permute(0, 2, 1)).sample


def export_plan(module, inputs, names, output, directory: Path, *, dynamic_text=None, verbose=False):
    import tensorrt as trt
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = None
    if dynamic_text is not None:
        axes = {dynamic_text: {1: "text_length"}}
        if output == "conditioning":
            axes[output] = {1: "text_length"}
    with torch.inference_mode():
        torch.onnx.export(module.cpu().eval(), inputs, str(path), input_names=list(names),
            output_names=[output], dynamic_axes=axes, opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("longcat_audio_dit graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    if [network.get_input(index).name for index in range(network.num_inputs)] != list(names):
        raise ValueError("longcat_audio_dit graph inputs disagree with the native component contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if dynamic_text is not None:
        profile = builder.create_optimization_profile()
        suffix = () if dynamic_text == "input_ids" else (768,)
        profile.set_shape(dynamic_text, (1, 1, *suffix), (1, 32, *suffix), (1, 512, *suffix))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("longcat_audio_dit TensorRT component build failed")
    return bytes(plan)
