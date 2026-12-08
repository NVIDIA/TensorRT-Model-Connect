# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct C/C++ consumers for this family's single-device checkpoint cases."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess

from tools.e2e_evidence import record_evidence


def _token_mode_reference_ids(model_dir: Path, ids: list[int], case: dict) -> list[int]:
    """Generate reference continuation token IDs directly from exact input IDs."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    try:
        input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        generate_options: dict = {
            "max_new_tokens": int(case["max_new_tokens"]),
            "do_sample": False,
        }
        if "repetition_penalty" in case:
            generate_options["repetition_penalty"] = float(case["repetition_penalty"])
        with torch.no_grad():
            generated = model.generate(input_ids=input_ids, **generate_options)
        return generated[0, len(ids) :].tolist()
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def check_consumers(bundle: Path, runtime_root: Path, prompt: str, case: dict,
                    native: dict, model_dir: Path, tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    controls = {"max_new_tokens": case["max_new_tokens"]}
    for name in ("temperature", "top_k", "top_p", "min_p", "seed", "repetition_penalty",
                 "use_chat_template", "enable_thinking"):
        if name in case:
            controls[name] = case[name]
    arguments = [f"{name}={str(value).lower()}" for name, value in controls.items()]
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), environment.get("LD_LIBRARY_PATH", "")) if value
    )
    # Token input is an independent public input representation. Do not decode
    # and re-tokenize it in the family or require tokenizer implementations to
    # produce bitwise-identical input IDs across frameworks.
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ids = tokenizer.encode(prompt)
    token_file = tmp_path / "sdk-prefix.i32"
    token_file.write_bytes(struct.pack(f"<{len(ids)}i", *ids))

    for mode, source in (("text", prompt), ("tokens", str(token_file))):
        outputs = []
        for language in ("c", "cpp"):
            executable = build / f"test_bloom_sdk_{language}"
            assert executable.is_file(), f"missing family SDK consumer: {executable}"
            completed = subprocess.run(
                [str(executable), str(bundle), str(runtime_root), mode, source, *arguments],
                capture_output=True, text=True, check=True, env=environment, timeout=600,
            )
            output = json.loads(completed.stdout)
            record_evidence(f"sdk_{language}_{mode}", output)
            assert isinstance(output["text"], str)
            assert output["token_ids"] and len(output["token_ids"]) <= int(case["max_new_tokens"])
            assert all(type(value) is int for value in output["token_ids"])
            for name in ("setup_ms", "prefill_ms", "decode_ms"):
                assert math.isfinite(output[name]) and output[name] >= 0
            outputs.append(output)
        assert outputs[0]["token_ids"] == outputs[1]["token_ids"]
        assert outputs[0]["text"] == outputs[1]["text"]
        if mode == "text":
            assert outputs[0]["token_ids"] == native["token_ids"]
            assert outputs[0]["text"] == native["text"]
        else:
            ref_ids = _token_mode_reference_ids(model_dir, ids, case)
            assert outputs[0]["token_ids"] == ref_ids

    for language in ("c", "cpp"):
        completed = subprocess.run(
            [str(build / f"test_bloom_sdk_{language}"), str(bundle), str(runtime_root),
             "text", prompt, "max_new_tokens=0"],
            capture_output=True, text=True, check=True, env=environment, timeout=600,
        )
        empty = json.loads(completed.stdout)
        record_evidence(f"sdk_{language}_zero_tokens", empty)
        assert empty["text"] == "" and empty["token_ids"] == []
