# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent original MLX CUDA inference; no production family imports."""

import importlib.metadata
import json
from pathlib import Path
import sys


def main():
    if (
        importlib.metadata.version("mlx") != "0.32.4"
        or importlib.metadata.version("mlx-vlm") != "0.7.12"
    ):
        raise RuntimeError("the Pixtral oracle requires mlx 0.32.4 and mlx-vlm 0.7.12")
    import mlx.core as mx
    from mlx_vlm import load, stream_generate

    mx.set_default_device(mx.gpu)
    checkpoint, image, prompt, output, limit, image_first = sys.argv[1:]
    model, processor = load(checkpoint, lazy=False)
    content = "[IMG]" + prompt if image_first == "1" else prompt + "[IMG]"
    formatted = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    text, tokens = "", None
    for response in stream_generate(
        model, processor, prompt=formatted, image=[image], max_tokens=int(limit), temperature=0.0
    ):
        text += response.text
        # The final event carries the complete token history and also repeats
        # its last token in the scalar metadata field.
        if response.token_ids is not None:
            tokens = response.token_ids
    if tokens is None:
        raise RuntimeError("the original MLX generator did not finish")
    Path(output).write_text(json.dumps({"text": text, "token_ids": tokens}))


if __name__ == "__main__":
    main()
