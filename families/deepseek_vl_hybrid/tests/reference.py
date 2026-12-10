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
