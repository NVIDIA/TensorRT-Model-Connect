# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import the complete affine checkpoint and export its FP16 inference profile."""

import json
from pathlib import Path
import tempfile

from .support import is_published_checkpoint


def build(request, writer):
    if request.task != "images_text_to_text":
        raise ValueError("pixtral_mlx supports images_text_to_text")
    if request.backend != "trt" or request.precision != "fp16":
        raise NotImplementedError("pixtral_mlx builds backend=trt with precision=fp16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pixtral_mlx does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pixtral_mlx does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("pixtral_mlx builds one request on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError(
            "pixtral_mlx decodes fixed affine checkpoint weights into FP16 engines"
        )
    if request.mtp_seq_len is not None or request.video_num_frames is not None:
        raise NotImplementedError("pixtral_mlx accepts one image and text")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise NotImplementedError("pixtral_mlx builds the 512x512 image profile")
    if request.max_sequence_length not in (None, 2048):
        raise NotImplementedError("pixtral_mlx builds the 2048-token sequence profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    text, vision = config.get("text_config", {}), config.get("vision_config", {})
    if not is_published_checkpoint(config):
        raise ValueError("pixtral_mlx requires the published affine uint4 checkpoint")
    if any(
        text.get(key, default) != default
        for key, default in {
            "hidden_size": 5120,
            "head_dim": 128,
            "num_hidden_layers": 40,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1e9,
            "vocab_size": 131072,
        }.items()
    ) or any(
        vision.get(key, default) != default
        for key, default in {
            "hidden_size": 1024,
            "head_dim": 64,
            "num_hidden_layers": 24,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "patch_size": 16,
            "image_size": 1024,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
        }.items()
    ):
        raise NotImplementedError("pixtral_mlx requires the published text and vision geometry")
    import numpy as np
    import torch
    from transformers import AutoTokenizer, PixtralImageProcessor
    from . import graph

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    # The publisher stores the template as a separate processor asset.
    tokenizer.chat_template = json.loads((directory / "chat_template.json").read_text())[
        "chat_template"
    ]
    if [
        tokenizer.convert_tokens_to_ids(value) for value in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")
    ] != [10, 12, 13] or tokenizer.eos_token_id != 2:
        raise ValueError("pixtral_mlx tokenizer control IDs do not match the checkpoint")
    marker = "PROMPT_PLACEHOLDER"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True
    )
    if template.count(marker) != 1:
        raise ValueError("pixtral_mlx prompt template is malformed")
    prefix, suffix = template.split(marker)
    processor = PixtralImageProcessor.from_pretrained(directory, local_files_only=True)
    pixels = np.tile(np.arange(256, dtype=np.uint8), (512, 2))
    pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    normalized = np.asarray(
        processor(images=pixels, do_resize=False, return_tensors="np").pixel_values
    )[0]
    lookup = normalized[:, 0, :256].tolist()
    weights = graph.Weights(directory)
    image_model, language_model = graph.VisionGraph(weights), graph.LanguageGraph(weights)
    weights.finish()
    writer.set_header(family="pixtral_mlx", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="pixtral-mlx-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "vision.plan",
            graph.export_plan(
                image_model,
                (torch.zeros(1, 3, 512, 512),),
                ("pixel_values",),
                "image_features",
                root / "vision",
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "language.plan",
            graph.export_plan(
                language_model,
                (
                    torch.ones(1, 1088, dtype=torch.int32),
                    torch.zeros(1, 1024, 5120, dtype=torch.float16),
                    torch.zeros(1, 1088, dtype=torch.int32),
                ),
                ("input_ids", "image_features", "image_indices"),
                "logits",
                root / "language",
                language=True,
                verbose=bool(request.verbose),
            ),
        )
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    special = [entry for entry in backend["added_tokens"] if entry["special"]]
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 512,
            "width": 512,
            "image_tokens": 1024,
            "hidden_size": 5120,
            "vocab_size": 131072,
            "max_sequence_length": 2048,
            "prompt_prefix": prefix,
            "prompt_suffix": suffix,
            "normalization": lookup,
            "control_strings": [entry["content"] for entry in special],
        },
    )
