# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the unchanged upstream oracle in its separately provisioned environment.

Without ``native`` in the case, write the FP32 model's greedy generations. With ``native``
(the bundle's generations), write per generated token the FP32 model's largest logit minus
that token's logit, given the prompt and the bundle's own earlier tokens, and for every
``teacher_forced_texts`` entry its token IDs and the FP32 model's next-token log-probabilities
(saved with ``torch.save`` next to the output, suffix ``.pt``).
"""

import json
from pathlib import Path
import sys


def main():
    import torch
    import transformers

    if transformers.__version__ != "4.57.6":
        raise RuntimeError(
            "Prepare the isolated reference environment from tests/requirements.txt "
            "and set TRTMC_BAILING_HYBRID_REFERENCE_PYTHON to its absolute Python interpreter"
        )
    directory = Path(sys.argv[1])
    case = json.loads(Path(sys.argv[2]).read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    reference = AutoModelForCausalLM.from_pretrained(
        directory,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        attn_implementation="eager",
    ).eval()
    if "native" in case:
        gaps = []
        for prompt, native in zip(case["prompts"], case["native"], strict=True):
            prefix = tokenizer(prompt, return_token_type_ids=False).input_ids
            generated = native["token_ids"]
            # The last generated token is never fed back.
            ids = torch.tensor([prefix + generated[:-1]], device="cuda")
            with torch.no_grad():
                logits = reference(input_ids=ids, use_cache=False).logits[0].float()
            logits = logits[len(prefix) - 1 :]
            chosen = logits.gather(1, torch.tensor(generated, device="cuda")[:, None])[:, 0]
            gaps.append(
                {
                    "logit_gaps": (logits.max(dim=1).values - chosen).tolist(),
                    "text": tokenizer.decode(generated, skip_special_tokens=True),
                }
            )
        forced = []
        for text in case.get("teacher_forced_texts", []):
            ids = tokenizer(text, return_token_type_ids=False).input_ids[: case["forced_tokens"]]
            with torch.no_grad():
                logits = reference(
                    input_ids=torch.tensor([ids], device="cuda"), use_cache=False
                ).logits[0, :-1]
            forced.append({"ids": ids, "log_probs": torch.log_softmax(logits.float(), -1).cpu()})
        torch.save(forced, sys.argv[3] + ".pt")
        Path(sys.argv[3]).write_text(json.dumps(gaps, ensure_ascii=False) + "\n")
        return
    expected = []
    for prompt in case["prompts"]:
        inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to("cuda")
        with torch.no_grad():
            generated = reference.generate(
                **inputs, do_sample=False, use_cache=False, max_new_tokens=case["max_new_tokens"]
            )
        ids = generated[0, inputs["input_ids"].shape[1] :].tolist()
        expected.append({"token_ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True)})
    Path(sys.argv[3]).write_text(json.dumps(expected, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
