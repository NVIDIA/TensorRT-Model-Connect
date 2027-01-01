# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the fixed Intel TVP grounding profile."""

FRAMES = 48
IMAGE_SIZE = 448
TEXT_LENGTH = 100


def export(root, path, precision="fp32"):
    """Export the grounding network; fp16 runs every layer in fp16 with FP32 engine I/O."""
    import torch
    from transformers import TvpForVideoGrounding

    dtype = {"fp32": torch.float32, "fp16": torch.float16}[precision]

    class Grounding(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, token_ids, token_mask, frames):
            return self.model(
                input_ids=token_ids, attention_mask=token_mask, pixel_values=frames.to(dtype)
            ).logits.float()

    model, info = TvpForVideoGrounding.from_pretrained(
        root, local_files_only=True, attn_implementation="eager", output_loading_info=True,
        weights_only=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"TVP checkpoint does not match the grounding head: {info}")
    cfg = model.config
    if (cfg.num_frames, cfg.max_img_size, cfg.max_text_length) != (FRAMES, IMAGE_SIZE, TEXT_LENGTH):
        raise ValueError("Unsupported TVP checkpoint dimensions")
    tokens = torch.zeros((1, TEXT_LENGTH), dtype=torch.int32)
    mask = torch.ones_like(tokens)
    pixels = torch.zeros((1, FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            Grounding(model.eval().to(dtype)), (tokens, mask, pixels), str(path),
            opset_version=18, dynamo=False,
            input_names=["token_ids", "token_mask", "frames"],
            output_names=["normalized_span"],
        )
