# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of ``quantization.py``.

Runs the original checkpoint in Transformers (FP32, eager attention, PrefixLM ``token_type_ids``) over GSM8K questions
with their reference answers (``synth,cot`` condition) and CNN/DailyMail article openings with their continuation
(``noisy`` condition), each at most 128 tokens, and records max(|input|) of every projection with forward pre-hooks
(the statistic of ModelOpt's FP8 max calibration). The scale is that maximum divided by 448. The first 32 shuffled rows
of each source are held out for evaluation and skipped here. Needs ``pyarrow`` and the model's Transformers version.

    python -m families.hrm_text.calibrate_scales --model-dir <HRM-Text-1B snapshot>
"""

import argparse
import json
import random
import re
from pathlib import Path

GSM8K = (
    "openai/gsm8k",
    "740312add88f781978c0658806c59bc2815b9866",
    "main/test-00000-of-00001.parquet",
)
CNN = (
    "abisee/cnn_dailymail",
    "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
    "3.0.0/test-00000-of-00001.parquet",
)
HELD_OUT = 32
CAPACITY = 128
CONDITIONS = {"cot": "<|quad_end|><|object_ref_end|>", "noisy": "<|quad_start|>"}
_PROJECTION = re.compile(r"model\.(L_module|H_module)\.layers\.\d+\.(self_attn|mlp)\.\w+_proj$")


def projection_name(module_name):
    """The quantization name of a Transformers module, or None for modules that stay unquantized."""
    return module_name if _PROJECTION.fullmatch(module_name) else None


def render(tokenizer, condition, prompt, continuation_ids, prompt_tokens):
    """Prompt ids in the PrefixLM envelope, then the continuation, cut to the default engine capacity."""
    body = tokenizer.encode(prompt, add_special_tokens=False)[:prompt_tokens]
    source = (
        tokenizer.encode("<|im_start|>" + CONDITIONS[condition], add_special_tokens=False)
        + body
        + tokenizer.encode("<|im_end|>", add_special_tokens=False)
    )
    return source, (source + list(continuation_ids))[:CAPACITY]


def _rows(source, seed):
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    repo, revision, filename = source
    rows = parquet.read_table(
        hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    ).to_pylist()
    random.Random(seed).shuffle(rows)
    return rows[HELD_OUT:]


def samples(tokenizer, count):
    """Calibration sequences: (ids, prefix length)."""
    result = []
    for row in _rows(GSM8K, 0)[:count]:
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        source, ids = render(tokenizer, "cot", row["question"], answer, 64)
        result.append((ids, len(source)))
    for row in _rows(CNN, 1)[:count]:
        article = tokenizer.encode(row["article"][:3000], add_special_tokens=False)
        source, ids = render(tokenizer, "noisy", tokenizer.decode(article[:48]), article[48:], 48)
        result.append((ids, len(source)))
    return result


def calibrate(model_dir, count):
    import torch
    from transformers import AutoTokenizer, HrmTextForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = (
        HrmTextForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    maxima, hooks = {}, []
    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):

            def record(_, inputs, name=name):
                maxima[name] = max(maxima.get(name, 0.0), inputs[0].detach().abs().amax().item())

            hooks.append(module.register_forward_pre_hook(record))
    with torch.inference_mode():
        for ids, prefix in samples(tokenizer, count):
            tensor = torch.tensor([ids], device="cuda")
            types = torch.tensor([[1] * prefix + [0] * (len(ids) - prefix)], device="cuda")
            model(
                input_ids=tensor,
                attention_mask=torch.ones_like(tensor),
                token_type_ids=types,
                use_cache=False,
            )
    for hook in hooks:
        hook.remove()
    return maxima


def main(argv=None):
    import numpy as np

    from .model import geometry, load_weights
    from .quantization import FP8_MAX, SCALES_PATH, fingerprint, identity, projection_names

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128, help="sequences per source")
    parser.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)
    config = json.loads((args.model_dir / "config.json").read_text())
    layers = geometry(config)
    maxima = calibrate(args.model_dir, args.samples)
    names = projection_names(config, layers)
    if sorted(maxima) != sorted(names) or not all(
        np.isfinite(value) and value > 0 for value in maxima.values()
    ):
        raise RuntimeError("calibration did not record a positive maximum for every projection")
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[fingerprint(config, layers)] = {
        "identity": identity(load_weights(args.model_dir, config)),
        "calibration": {"samples_per_source": args.samples, "sources": [list(GSM8K), list(CNN)]},
        "scales": {name: maxima[name] / FP8_MAX for name in names},
    }
    args.output.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
