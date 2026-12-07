# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the unmodified transformers 4.54.1 Mllama processor and model in FP32.

transformers 4.54.1 is the last release whose vision encoder feeds the
projector the input of each listed intermediate layer, as Meta's reference
implementation does. From 4.55 on (checked through 5.27) it passes each
layer's output instead, so the E2E runs this script in the isolated
environment of ``tests/requirements.txt``.

The job file lists the request images (raw RGB files), each request's
messages and token budget, and the native tokens to force. The output holds
the FP32 greedy result per request, the FP32 gap below the argmax of each
forced native token, the reference decoding of the native tokens and the
processor's image inputs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

TRANSFORMERS_VERSION = "4.54.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import (AutoProcessor, LogitsProcessor, LogitsProcessorList,
                              MllamaForConditionalGeneration)

    assert transformers.__version__ == TRANSFORMERS_VERSION, (
        "use tests/requirements.txt in an isolated reference environment")

    class Force(LogitsProcessor):
        def __init__(self, tokens):
            self.tokens, self.step = tokens, 0

        def __call__(self, input_ids, scores):
            forced = torch.full_like(scores, float("-inf"))
            forced[:, self.tokens[self.step]] = 0
            self.step += 1
            return forced

    job = json.loads(args.job.read_text())
    images = {name: np.fromfile(spec["path"], np.uint8).reshape(spec["height"], spec["width"], 3)
              for name, spec in job["images"].items()}
    # The slow processor resamples with Pillow, which the native preprocessing reproduces.
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True, use_fast=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model, info = MllamaForConditionalGeneration.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys",
                                         "error_msgs")), info
    model = model.to("cuda").eval()
    results, processed = [], {}
    for request in job["requests"]:
        name = request["image"]
        text = processor.apply_chat_template(request["messages"], add_generation_prompt=True)
        inputs = processor(images=[Image.fromarray(images[name])], text=text,
                           add_special_tokens=False, return_tensors="pt")
        if name not in processed:
            path = args.output / f"{name}.pixel_values.f32"
            inputs["pixel_values"][0, 0].numpy().astype("<f4").tofile(path)
            processed[name] = {"pixel_values": str(path),
                               "aspect_ratio_id": int(inputs["aspect_ratio_ids"][0, 0]),
                               "aspect_ratio_mask": inputs["aspect_ratio_mask"][0, 0].tolist()}
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False,
                                    max_new_tokens=request["max_new_tokens"])
        prompt = inputs["input_ids"][0].tolist()
        tokens = output[0, len(prompt):].cpu().tolist()
        result = {"input_ids": prompt, "token_ids": tokens,
                  "text": processor.decode(tokens, skip_special_tokens=True)}
        forced = request["forced"]
        if forced:
            # generate() forced through the native tokens, so the cross-attention
            # mask, positions and caches follow transformers' own decoding.
            with torch.inference_mode():
                scored = model.generate(**inputs, do_sample=False, max_new_tokens=len(forced),
                                        logits_processor=LogitsProcessorList([Force(forced)]),
                                        output_logits=True, return_dict_in_generate=True)
            logits = torch.stack(scored.logits)[:, 0].float()
            chosen = logits.gather(1, torch.tensor(forced, device=logits.device)[:, None])[:, 0]
            result["native_gaps"] = (logits.max(dim=1).values - chosen).tolist()
            result["native_decoded"] = processor.decode(forced, skip_special_tokens=True)
        results.append(result)
    (args.output / "reference.json").write_text(json.dumps({
        "transformers_version": transformers.__version__,
        "results": results,
        "processed": processed,
    }))


if __name__ == "__main__":
    main()
