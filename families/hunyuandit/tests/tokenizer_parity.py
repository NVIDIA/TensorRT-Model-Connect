# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native tokenizers with the tokenizer backends used by Diffusers."""

import json
import subprocess


def check_tokenizers(executable, model_dir, tmp_path, prompts):
    from transformers import AutoTokenizer

    from families.hunyuandit.tokenizer_asset import tokenizer_assets

    assets = tokenizer_assets(model_dir)
    paths = [tmp_path / (name + "_tokenizer.json") for name in ("bert", "t5")]
    for path, asset in zip(paths, assets, strict=True):
        path.write_bytes(asset)
    result = subprocess.run(
        [str(executable), *(str(path) for path in paths)],
        input="".join(json.dumps(prompt) + "\n" for prompt in prompts),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    native = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(native) == len(prompts)
    bert, t5 = (
        AutoTokenizer.from_pretrained(model_dir / folder, local_files_only=True)
        for folder in ("tokenizer", "tokenizer_2")
    )
    for prompt, actual in zip(prompts, native, strict=True):
        reference = {}
        for name, tokenizer, length in (("bert", bert, 77), ("t5", t5, 256)):
            encoded = tokenizer(prompt, max_length=length, truncation=True, padding="max_length")
            reference[name] = {"ids": encoded["input_ids"], "mask": encoded["attention_mask"]}
        assert actual == reference, f"Tokenizer mismatch for {prompt!r}"

    for option in ("--invalid-utf8", "--oversize"):
        subprocess.run(
            [str(executable), *(str(path) for path in paths), option],
            capture_output=True,
            check=True,
            timeout=60,
        )

    for index in range(len(paths)):
        original = paths[index].read_bytes()
        malformed = json.loads(original)
        if index == 0:
            malformed["model"]["vocab"]["[UNK]"] = 100.0
        else:
            malformed["added_tokens"][0]["id"] = 250112
        paths[index].write_text(json.dumps(malformed, ensure_ascii=False), encoding="utf-8")
        rejected = subprocess.run(
            [str(executable), *(str(path) for path in paths)],
            input='""\n',
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        paths[index].write_bytes(original)
        assert rejected.returncode == 1
        assert "HunyuanDiT" in rejected.stderr
