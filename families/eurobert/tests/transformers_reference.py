# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score a text fixture with EuroBERT from the separately staged Transformers source."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    source = (args.source / "src").resolve()
    if not (source / "transformers" / "models" / "eurobert" / "modeling_eurobert.py").is_file():
        raise ValueError("expected EuroBERT in the staged Transformers source")
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, EuroBertForTokenClassification

    if not Path(transformers.__file__).resolve().is_relative_to(source):
        raise RuntimeError("reference imported Transformers outside the staged source")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    text = args.input.read_bytes().decode("utf-8")
    encoding = tokenizer.encode(text)
    official_tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    official_ids = official_tokenizer(text, truncation=False, padding=False)["input_ids"]
    if official_ids != encoding.ids or (
        official_tokenizer.decode(official_ids, clean_up_tokenization_spaces=False)
        != tokenizer.decode(encoding.ids, skip_special_tokens=False)
    ):
        raise ValueError("Transformers tokenizer and tokenizer.json differ on the submitted input")
    torch.set_float32_matmul_precision("highest")
    model, info = EuroBertForTokenClassification.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info[key]:
            raise RuntimeError(f"independent reference reported {key}: {info[key]}")
    model.to(args.device).eval()
    ids = torch.tensor([official_ids], dtype=torch.long, device=args.device)
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0].cpu().numpy()
    np.save(args.output, logits, allow_pickle=False)


if __name__ == "__main__":
    main()
