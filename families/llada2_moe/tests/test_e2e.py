# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned modular image pipeline through native TensorRT and command-line PNG."""

import gc
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/llada2.1-mini.json").read_text())
# Every manifest pins the same checkpoint and reference; they differ in the build precision.
CASES = {
    case["name"]: (manifest, case)
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    for manifest in [json.loads(path.read_text())]
    for case in manifest["testcases"]
}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"llada2_moe", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select LLaDA2 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_LLADA2_MOE_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def check_tokenizer(root, native_build, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    texts = [
        "Hello",
        "",
        "Café café 中文 한국어 K",
        "  hello   world  ",
        "a\n\tb!",
        "1234567890?!",
        "I'm we're he'll I'M",
        "emoji 🐕🎵",
        "<|startoftext|>hello<|endoftext|>",
        "<|mask|>",
        "[gMASK] [CLS]",
        "a\u00a0b\u2003c",
        "▁ hello",
        "hello\u0000world",
    ]
    for text in ("Hi.", "Café"):
        messages = [dict(role="user", content=text)]
        texts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        assert (
            texts[-1]
            == "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>"
            + text
            + "<|role_end|><role>ASSISTANT</role>"
        )
    path, inputs = tmp_path / "tokenizer.json", tmp_path / "texts.json"
    path.write_text(tokenizer.backend_tokenizer.to_str())
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "llada2_moe_tokenizer"), str(path), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    expected = []
    for text in texts:
        ids = tokenizer.encode(text)
        expected.append(dict(ids=ids, decoded=tokenizer.decode(ids, skip_special_tokens=True)))
    assert json.loads(result.stdout) == expected


def reference(root, case):
    import torch
    import transformers
    from transformers import AutoTokenizer
    from families.llada2_moe.tests.reference import upstream

    assert transformers.__version__ == MANIFEST["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = upstream(root)
    config = source.LLaDA2MoeConfig.from_dict(json.loads((root / "config.json").read_text()))
    config._attn_implementation = "eager"
    model, info = source.LLaDA2MoeModelLM.from_pretrained(
        root, config=config, dtype=torch.float32, local_files_only=True, output_loading_info=True
    )
    assert all(
        not info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    assert all(p.dtype == torch.float32 for p in model.parameters())
    model = model.eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    results = []
    with torch.inference_mode():
        for i, prompt in enumerate(case["prompts"]):
            if case["chat_templates"][i]:
                messages = []
                if case["system_prompts"][i]:
                    messages.append(dict(role="system", content=case["system_prompts"][i]))
                messages.append(dict(role="user", content=prompt))
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).input_ids
            else:
                ids = tokenizer(prompt, return_tensors="pt").input_ids
            assert 1 <= ids.shape[1] <= 32
            tokens = (
                model.generate(
                    ids.cuda(),
                    temperature=0.0,
                    block_length=8,
                    steps=8,
                    gen_length=case["token_budgets"][i],
                    threshold=case["thresholds"][i],
                    editing_threshold=0.0 if case["modes"][i] == "speed" else 0.5,
                    max_post_steps=16,
                    eos_early_stop=True,
                )[0]
                .cpu()
                .tolist()
            )
            results.append(
                dict(tokens=tokens, text=tokenizer.decode(tokens, skip_special_tokens=True))
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_small_math(root):
    from families.llada2_moe.tests.math_check import check_math

    check_math(root)


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "llada2_moe"
    assert (runtime / "libtrtmc_model_llada2_moe.so").is_file()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    targets = ["llada2_moe_tokenizer", "llada2_moe_e2e", "test_llada2_moe_sdk"]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit)
    elif (runtime / "trtmc").is_file():
        binary = runtime / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    with evidence_stage("native_helpers"):
        if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
            command = ["cmake", "--build", str(native_build), "--target", *targets]
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
        for executable in (binary, *(native_build / target for target in targets)):
            assert executable.is_file() and os.access(executable, os.X_OK), executable
    with evidence_stage("reference_math"):
        check_small_math(root)
    with evidence_stage("tokenizer"):
        check_tokenizer(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, case)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    requests = [
        dict(
            prompt=prompt,
            max_new_tokens=case["token_budgets"][i],
            use_chat_template=case["chat_templates"][i],
            system_prompt=case["system_prompts"][i],
            mode=case["modes"][i],
            threshold=case["thresholds"][i],
        )
        for i, prompt in enumerate(case["prompts"])
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "llada2_moe_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert actual == expected
    with evidence_stage("sdk"):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            root, trust_remote_code=False, local_files_only=True
        )
        rows = []
        for req, reference_output in zip(requests, expected, strict=True):
            if req["use_chat_template"]:
                messages = (
                    [{"role": "system", "content": req["system_prompt"]}]
                    if req["system_prompt"]
                    else []
                )
                messages.append({"role": "user", "content": req["prompt"]})
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True
                )["input_ids"]
            else:
                ids = tokenizer(req["prompt"])["input_ids"]
            controls = {
                "max_new_tokens": req["max_new_tokens"],
                "generation_mode": req["mode"],
                "threshold": req["threshold"],
                "block_length": 8,
                "temperature": 0.0,
                "use_chat_template": req["use_chat_template"],
                "system_prompt": req["system_prompt"],
            }
            rows.append(
                {
                    "prompt": req["prompt"],
                    "source_ids": ids,
                    "config": controls,
                    "target_ids": reference_output["tokens"],
                    "text": reference_output["text"],
                }
            )
        fixture = tmp_path / "sdk-cases.json"
        fixture.write_text(json.dumps(rows))
        for language in ("c", "cpp"):
            subprocess.run(
                [
                    str(native_build / "test_llada2_moe_sdk"),
                    str(bundle),
                    str(runtime),
                    str(fixture),
                    language,
                ],
                check=True,
                timeout=900,
            )
    with evidence_stage("cli"):
        command = [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["token_budgets"][0]),
            "--temperature",
            "0",
            "--use-chat-template",
            "false",
            "--generation-mode",
            case["modes"][0],
            "--block-length",
            "8",
            "--threshold",
            str(case["thresholds"][0]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["tokens"]
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
