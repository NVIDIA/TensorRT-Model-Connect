# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transformers oracle for the encoder and decoder hidden states."""

from importlib.metadata import version
from types import MethodType


def dispatch_experts(experts, hidden, _top_one, probabilities):
    """Restore dispatch by nonzero router weight, as in Transformers 4.57.6.

    Transformers 5.2 treats the binary top-one mask as a matrix of expert
    indices. Its indices are consequently limited to experts zero and one.
    Keep the Transformers router, expert modules and model forward intact.
    """
    import torch

    result = torch.zeros_like(hidden)
    for i in range(experts.num_experts):
        indices = probabilities[:, i].nonzero(as_tuple=True)[0]
        if indices.numel():
            values = experts[f"expert_{i}"](hidden[indices])
            weights = probabilities[indices, i, None] * (1.0 - experts.moe_token_dropout)
            result[indices] += values * weights
    return result


def load_reference(checkpoint):
    if version("transformers") != "5.2.0":
        raise RuntimeError("NLLB-MoE reference dispatch is qualified with Transformers 5.2.0")
    from transformers import NllbMoeModel
    from transformers.models.nllb_moe.modeling_nllb_moe import NllbMoeExperts

    model = NllbMoeModel.from_pretrained(
        checkpoint,
        local_files_only=True,
        use_safetensors=False,
        dtype="float32",
        attn_implementation="eager",
    ).eval()
    for module in model.modules():
        if isinstance(module, NllbMoeExperts):
            module.forward = MethodType(dispatch_experts, module)
    return model


def reference_states(checkpoint, inputs):
    """Read both final states from the exact supplied token sequences."""
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        model = load_reference(checkpoint)
        source, decoder = inputs["source"], inputs["decoder"]
        with torch.inference_mode():
            output = model(
                input_ids=torch.tensor([source["token_ids"]]),
                attention_mask=torch.tensor([source["attention_mask"]]),
                decoder_input_ids=torch.tensor([decoder["token_ids"]]),
                decoder_attention_mask=torch.tensor([decoder["attention_mask"]]),
                use_cache=False,
            )
        return {
            "encoder": output.encoder_last_hidden_state.numpy()[0],
            "decoder": output.last_hidden_state.numpy()[0],
        }, model.config.d_model
    finally:
        torch.set_num_threads(previous_threads)
