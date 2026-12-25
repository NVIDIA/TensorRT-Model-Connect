# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent, original Transformers processor and model."""

import json
from contextlib import contextmanager

from PIL import Image


def prepare(checkpoint, image, *, chart=False):
    """Use Transformers to decode the page and form the plain OCR prompt."""
    from transformers import AutoProcessor, AutoTokenizer, BatchFeature, GotOcr2ImageProcessor

    if chart:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}]}],
            chat_template=(checkpoint / "chat_template.jinja").read_text(encoding="utf-8"),
            add_generation_prompt=True, tokenize=False,
        )
        image_processor = GotOcr2ImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        with Image.open(image) as source:
            pixels = image_processor(images=source.convert("RGB"), return_tensors="pt").pixel_values
        tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        return tokenizer, BatchFeature({**tokens, "pixel_values": pixels})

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


def _model(checkpoint, device, chart):
    import torch

    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration

    config = {}
    if chart:
        # The pinned Transformers release already has the underlying GOT-OCR graph.
        metadata = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        metadata.pop("model_type")
        config["config"] = GotOcr2Config(**metadata)
    model, loading = GotOcr2ForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True, **config,
    )
    assert not loading["missing_keys"] and not loading["unexpected_keys"]
    assert not loading["mismatched_keys"]
    return model.to(device).eval()


def generate(checkpoint, processor, batch, maximum, device, *, chart=False):
    """Generate a continuation with the unmodified checkpoint, with TF32 disabled."""
    import torch
    import transformers

    generation = {"tokenizer": processor.tokenizer, "stop_strings": "<|im_end|>"} if not chart else {}
    with without_tf32():
        model = _model(checkpoint, device, chart)
        batch = batch.to(device)
        with torch.inference_mode():
            output = model.generate(
                **batch, do_sample=False, max_new_tokens=maximum,
                **generation,
            )
    ids = output[0, batch.input_ids.shape[1]:].cpu().tolist()
    decode_options = {"clean_up_tokenization_spaces": False} if chart else {}
    return {"token_ids": ids, "text": processor.decode(ids, skip_special_tokens=True, **decode_options),
            "transformers_version": transformers.__version__, "precision": "fp32"}


def forced_log_probs(checkpoint, batch, token_ids, device, *, chart=False):
    """FP32 log-probabilities at every step of a given continuation (teacher forcing), with TF32 disabled."""
    import torch

    with without_tf32():
        model = _model(checkpoint, device, chart)
        prompt = batch.input_ids.shape[1]
        ids = torch.cat([batch.input_ids.cpu(), torch.tensor([token_ids[:-1]], dtype=batch.input_ids.dtype)], 1).to(device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           pixel_values=batch.pixel_values.to(device)).logits[0, prompt - 1:]
            log_probs = torch.log_softmax(logits.float(), -1).cpu()
    del model
    return log_probs
