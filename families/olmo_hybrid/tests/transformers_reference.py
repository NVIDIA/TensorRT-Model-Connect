# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Transformers reference, launched in a separate interpreter by the E2E test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, OlmoHybridForCausalLM, __version__


def _greedy(model, tokenizer, input_ids, max_new: int) -> list[int]:
    tokens = []
    cache = None
    with torch.inference_mode():
        for _ in range(max_new):
            output = model(
                input_ids=input_ids, use_cache=True, past_key_values=cache, logits_to_keep=1
            )
            cache = output.past_key_values
            input_ids = output.logits.argmax(dim=-1)
            token = input_ids.item()
            tokens.append(token)
            if token == tokenizer.eos_token_id:
                break
    return tokens


def _forced_logits(model, prompt_ids: list[int], tokens: list[int], device: str):
    """BF16 logits that predict each of ``tokens``, the model forced through the preceding ones."""
    sequence = torch.tensor([prompt_ids + tokens], device=device)
    with torch.inference_mode():
        logits = model(input_ids=sequence).logits[0]
    return logits[len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(tokens)].float()


def run(
    model_dir: Path,
    prompt: str,
    max_new: int,
    device: str,
    forced: list[int] | None = None,
    teacher_prompt: str | None = None,
    teacher_tokens: int = 0,
    teacher_out: Path | None = None,
) -> dict:
    if __version__ != "5.8.1":
        raise RuntimeError(f"Expected Transformers 5.8.1, got {__version__}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        OlmoHybridForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    if model.model.rotary_emb is not None:
        raise RuntimeError("Expected the NoPE reference checkpoint")

    def encode(text: str) -> list[int]:
        encoded = tokenizer(
            text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
        )
        return encoded.input_ids[0].tolist()

    prompt_ids = encode(prompt)
    tokens = _greedy(model, tokenizer, torch.tensor([prompt_ids], device=device), max_new)
    result = {
        "text": tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
        "token_ids": tokens,
    }
    if forced:
        # Top BF16 logit minus the logit of each forced (native) token.
        logits = _forced_logits(model, prompt_ids, forced, device)
        chosen = logits.gather(1, torch.tensor(forced, device=device)[:, None])[:, 0]
        result["gaps"] = (logits.max(-1).values - chosen).tolist()
    if teacher_tokens:
        # A greedy continuation of the teacher prompt and the BF16 log-probabilities along it.
        teacher_ids = encode(teacher_prompt)
        continuation = []
        cache = None
        step = torch.tensor([teacher_ids], device=device)
        with torch.inference_mode():
            for _ in range(teacher_tokens):
                output = model(
                    input_ids=step, use_cache=True, past_key_values=cache, logits_to_keep=1
                )
                cache = output.past_key_values
                step = output.logits.argmax(dim=-1)
                continuation.append(step.item())
        log_probs = torch.log_softmax(_forced_logits(model, teacher_ids, continuation, device), -1)
        np.save(teacher_out, log_probs.cpu().numpy())
        result["teacher_forced"] = {"prompt_ids": teacher_ids, "tokens": continuation}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("max_new_tokens", type=int)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--forced", default="", help="comma-separated native token IDs")
    parser.add_argument("--teacher-prompt-file", type=Path)
    parser.add_argument("--teacher-tokens", type=int, default=0)
    parser.add_argument(
        "--teacher-out", type=Path, help="where to save the teacher-forced log-probabilities"
    )
    args = parser.parse_args()
    forced_ids = [int(value) for value in args.forced.split(",") if value]
    teacher = (
        args.teacher_prompt_file.read_bytes().decode("utf-8") if args.teacher_prompt_file else None
    )
    print(
        json.dumps(
            run(
                args.model_dir,
                args.prompt_file.read_bytes().decode("utf-8"),
                args.max_new_tokens,
                args.device,
                forced_ids,
                teacher,
                args.teacher_tokens,
                args.teacher_out,
            )
        )
    )
