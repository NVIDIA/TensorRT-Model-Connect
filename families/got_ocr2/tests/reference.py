# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent, original Transformers processor and model."""

from contextlib import contextmanager

from PIL import Image


def prepare(checkpoint, image):
    """Use Transformers to decode the page and form the plain OCR prompt."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    with Image.open(image) as source:
        batch = processor(images=source.convert("RGB"), return_tensors="pt")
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

    from transformers import GotOcr2ForConditionalGeneration

    with without_tf32():
        model, loading = GotOcr2ForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True,
        )
        assert not loading["missing_keys"] and not loading["unexpected_keys"]
        assert not loading["mismatched_keys"]
        model = model.to(device).eval()
        batch = batch.to(device)
        with torch.inference_mode():
            output = model.generate(
                **batch, do_sample=False, max_new_tokens=maximum,
                tokenizer=processor.tokenizer, stop_strings="<|im_end|>",
            )
    ids = output[0, batch.input_ids.shape[1]:].cpu().tolist()
    return {"token_ids": ids, "text": processor.decode(ids, skip_special_tokens=True),
            "transformers_version": transformers.__version__, "precision": "fp32"}
