# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent FP32 Transformers reference for the pinned checkpoint.

With a fourth argument the FP32 logits that chose each greedy token are saved there too
(``torch.save`` of one ``[new tokens, vocab]`` tensor per request) for teacher-forced checks.
"""

import json
from pathlib import Path
import sys


def generate(model_dir, requests, logits_path=None):
    import torch
    from transformers import AutoTokenizer, FlexOlmoForCausalLM, GenerationConfig

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.get_float32_matmul_precision() == "highest"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, loading = FlexOlmoForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        local_files_only=True,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not loading.get(field), loading
    model = model.cuda().eval()

    results, logits = [], []
    with torch.inference_mode():
        for request in requests:
            inputs = tokenizer(request["prompt"], return_tensors="pt").to("cuda")
            prefix = inputs.input_ids.size(1)
            output = model.generate(
                **inputs,
                generation_config=GenerationConfig(
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=request["max_new_tokens"],
                    eos_token_id=model.config.eos_token_id,
                    pad_token_id=model.config.pad_token_id,
                ),
            )
            ids = output[0, prefix:].tolist()
            if logits_path is not None:
                forced = torch.cat((inputs.input_ids[0], output[0, prefix:-1]))[None]
                logits.append(model(input_ids=forced).logits[0, prefix - 1 :].float().cpu())
            results.append({
                "source_ids": inputs.input_ids[0].tolist(),
                "token_ids": ids,
                "text": tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            })
    if logits_path is not None:
        torch.save(logits, logits_path)
    return results


if __name__ == "__main__":
    model_dir, input_path, output_path, *logits_path = map(Path, sys.argv[1:])
    requests = json.loads(input_path.read_text(encoding="utf-8"))
    results = generate(model_dir, requests, *logits_path)
    output_path.write_text(json.dumps(results), encoding="utf-8")
