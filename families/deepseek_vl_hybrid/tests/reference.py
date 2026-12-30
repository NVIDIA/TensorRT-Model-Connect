# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent, original Transformers processor and model."""

from contextlib import contextmanager

from PIL import Image


def prepare(checkpoint, image, question):
    """Use Transformers to prepare both pixel resolutions and frame the chat prompt."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    with Image.open(image) as source:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": source.convert("RGB")},
                    {"type": "text", "text": question},
                ],
            }
        ]
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    return processor, batch


@contextmanager
def without_tf32():
    import torch

    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)


def generate(checkpoint, processor, batch, maximum, device):
    """Generate a continuation with the unmodified checkpoint, with TF32 disabled."""
    import torch
    import transformers

    from transformers import DeepseekVLHybridForConditionalGeneration

    with without_tf32():
        model, loading = DeepseekVLHybridForConditionalGeneration.from_pretrained(
            checkpoint,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
            output_loading_info=True,
        )
        assert not loading["missing_keys"] and not loading["unexpected_keys"]
        assert not loading["mismatched_keys"]
        model = model.to(device).eval()
        batch = batch.to(device)
        with torch.inference_mode():
            output = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=maximum,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
    ids = output[0, batch.input_ids.shape[1] :].cpu().tolist()
    return {
        "token_ids": ids,
        "text": processor.decode(ids, skip_special_tokens=True),
        "transformers_version": transformers.__version__,
        "precision": "fp32",
    }


def teacher_forced(checkpoint, processor, batch, tokens, device):
    """The FP32 greedy continuation of ``tokens`` tokens and its log-probabilities.

    The continuation never stops early, so every case scores the same number
    of positions. Returns the prompt ids, both pixel resolutions, the tokens
    and their log-probabilities (``[tokens, vocab]``, CPU).
    """
    import torch

    from transformers import DeepseekVLHybridForConditionalGeneration

    with without_tf32():
        model = DeepseekVLHybridForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        )
        model = model.to(device).eval()
        batch = batch.to(device)
        with torch.inference_mode():
            output = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=tokens,
                min_new_tokens=tokens,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
            start = batch.input_ids.shape[1]
            continuation = output[0, start:].tolist()
            sequence = output[:, : start + len(continuation)]
            logits = model(
                input_ids=sequence,
                pixel_values=batch.pixel_values,
                high_res_pixel_values=batch.high_res_pixel_values,
                attention_mask=torch.ones_like(sequence),
            ).logits[0]
    return {
        "prompt_ids": batch.input_ids[0].tolist(),
        "pixel_values": batch.pixel_values.float().cpu(),
        "high_res_pixel_values": batch.high_res_pixel_values.float().cpu(),
        "tokens": continuation,
        "log_probs": torch.log_softmax(
            logits[start - 1 : start - 1 + len(continuation)].float(), -1
        ).cpu(),
    }
