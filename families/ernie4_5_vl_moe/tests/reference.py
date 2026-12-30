# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent Transformers generation from the original Baidu checkpoint."""

import json


def reference_config(checkpoint):
    from transformers import Ernie4_5_VL_MoeConfig

    raw = json.loads((checkpoint / "config.json").read_text())
    # The published layout predates the Transformers class. The class's model
    # type selects the upstream weight conversions for this layout.
    del raw["model_type"]
    text_experts, vision_experts = raw["moe_num_experts"]
    if text_experts != vision_experts:
        raise ValueError(
            "The Transformers oracle requires equal numbers of text and vision experts"
        )
    raw["moe_num_experts"] = text_experts
    return Ernie4_5_VL_MoeConfig.from_dict(raw)


def prepare(checkpoint, frames, prompt, *, video):
    import torch
    from sentencepiece import SentencePieceProcessor
    from transformers import Ernie4_5_VL_MoeImageProcessor
    from transformers.utils.chat_template_utils import render_jinja_template

    image_config = json.loads((checkpoint / "preprocessor_config.json").read_text())
    processor = Ernie4_5_VL_MoeImageProcessor(
        image_mean=image_config["image_mean"],
        image_std=image_config["image_std"],
        size={"shortest_edge": (299 if video else 4) * 28**2, "longest_edge": 4096 * 14**2},
    )
    vision = [processor.preprocess(image, return_tensors="pt") for image in frames]
    pixel_values = torch.cat([item["pixel_values"] for item in vision])
    grid = vision[0]["image_grid_thw"].clone()
    grid[:, 0] = len(frames)
    assert all(torch.equal(item["image_grid_thw"], vision[0]["image_grid_thw"]) for item in vision)

    modality = "video" if video else "image"
    messages = [{"role": "user", "content": [{"type": modality}, {"type": "text", "text": prompt}]}]
    tokenizer_config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    rendered, _ = render_jinja_template(
        [messages],
        chat_template=tokenizer_config["chat_template"],
        add_generation_prompt=True,
        options={"thinking_mode": False},
    )
    label = modality.upper()
    start = f"<|{label}_START|>"
    end = f"<|{label}_END|>"
    head, tail = rendered[0].split(f"{start}<|{modality}@placeholder|>{end}")
    tokenizer = SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    added = json.loads((checkpoint / "added_tokens.json").read_text())
    cls = tokenizer_config["cls_token"]
    assert head.startswith(cls)
    prefix = [tokenizer.piece_to_id(cls), *tokenizer.encode(head.removeprefix(cls))]
    suffix = tokenizer.encode(tail)
    time, height, width = map(int, grid[0])
    visual_tokens = (time // 2 if video else 1) * (height // 2) * (width // 2)
    patch_id = 103367 if video else 100295
    ids = prefix + [added[start]] + [patch_id] * visual_tokens + [added[end]] + suffix
    modality_id = 2 if video else 1
    rope_types = [0] * (len(prefix) + 1) + [modality_id] * visual_tokens + [0] * (len(suffix) + 1)
    moe_types = [0] * len(prefix) + [modality_id] * (visual_tokens + 2) + [0] * len(suffix)

    inputs = {
        "input_ids": torch.tensor([ids]),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.int64),
        "mm_token_type_ids": torch.tensor([rope_types], dtype=torch.int32),
        "moe_mm_token_type_ids": torch.tensor([moe_types], dtype=torch.int32),
    }
    if video:
        inputs.update(pixel_values_videos=pixel_values, video_grid_thw=grid)
    else:
        inputs.update(pixel_values=pixel_values, image_grid_thw=grid)
    return tokenizer, added, inputs


def load_model(checkpoint, device):
    import torch
    from transformers import Ernie4_5_VL_MoeForConditionalGeneration

    model, loading = Ernie4_5_VL_MoeForConditionalGeneration.from_pretrained(
        checkpoint,
        config=reference_config(checkpoint),
        dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not loading["missing_keys"], loading
    assert not loading["unexpected_keys"], loading
    return model.to(device).eval()


def generate(checkpoint, frames, prompt, *, video, tokens, model):
    import torch

    tokenizer, added, inputs = prepare(checkpoint, frames, prompt, video=video)
    inputs = {name: value.to(model.device) for name, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=tokens, eos_token_id=2, pad_token_id=0
        )
    ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    special = {0, 1, 2, 100272, 100273, *added.values()}
    return {
        "reference_ids": ids,
        "reference_text": tokenizer.decode([i for i in ids if i not in special]),
    }


def prepare_text(checkpoint, prompt):
    """Inputs of a text-only user turn (no media), in the same chat template as ``prepare``."""
    import torch
    from sentencepiece import SentencePieceProcessor
    from transformers.utils.chat_template_utils import render_jinja_template

    tokenizer_config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    rendered, _ = render_jinja_template(
        [[{"role": "user", "content": [{"type": "text", "text": prompt}]}]],
        chat_template=tokenizer_config["chat_template"],
        add_generation_prompt=True,
        options={"thinking_mode": False},
    )
    tokenizer = SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    cls = tokenizer_config["cls_token"]
    assert rendered[0].startswith(cls)
    ids = [tokenizer.piece_to_id(cls), *tokenizer.encode(rendered[0].removeprefix(cls))]
    types = torch.zeros((1, len(ids)), dtype=torch.int32)
    return {
        "input_ids": torch.tensor([ids]),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.int64),
        "mm_token_type_ids": types,
        "moe_mm_token_type_ids": types.clone(),
    }


def teacher_forced_reference(checkpoint, model, frames, prompt, *, tokens):
    """Greedy Transformers tokens with the logits that chose them and the decoder inputs.

    Returns the token IDs, the index of the first generated token, the BF16 logits of every
    generated position, and per token the language-model input embedding, its three rotary
    positions and its expert bank (``0`` text, otherwise media).
    """
    import torch

    if frames:
        _, _, inputs = prepare(checkpoint, frames, prompt, video=False)
    else:
        inputs = prepare_text(checkpoint, prompt)
    inputs = {name: value.to(model.device) for name, value in inputs.items()}
    start = inputs["input_ids"].shape[1]
    captured = {}

    def capture(_module, _args, kwargs):
        captured["embeddings"] = kwargs["inputs_embeds"]
        captured["positions"] = kwargs["position_ids"]

    hook = model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=tokens, eos_token_id=2, pad_token_id=0
            )
            length = output.shape[1]
            full = dict(inputs, input_ids=output)
            full["attention_mask"] = torch.ones_like(output)
            for name in ("mm_token_type_ids", "moe_mm_token_type_ids"):
                padding = torch.zeros(
                    (1, length - start), dtype=inputs[name].dtype, device=model.device
                )
                full[name] = torch.cat([inputs[name], padding], 1)
            captured.clear()
            logits = model(**full).logits[0, start - 1 : length - 1]
    finally:
        hook.remove()
    positions = captured["positions"].reshape(3, length)
    return {
        "ids": output[0].tolist(),
        "start": start,
        "logits": logits.float().cpu(),
        "embeddings": captured["embeddings"][0].to(torch.bfloat16).cpu(),
        "positions": positions.T.tolist(),
        "banks": full["moe_mm_token_type_ids"][0].tolist(),
    }
