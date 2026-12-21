# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned BF16 Hunyuan generation through the public build, Task and CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/hunyuan-a13b.json").read_text())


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
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"hunyuan_moe", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Hunyuan A13B E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_HUNYUAN_MOE_MODEL_DIR"):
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
        "I 'm sure , we 're ready !",
        "<|extra_4|><|extra_0|><|eos|><|eot|>",
    ]
    for system, text in (("", "Hi."), ("Be concise.", "Café")):
        messages = ([dict(role="system", content=system)] if system else []) + [
            dict(role="user", content=text)
        ]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        expected = (
            "<|startoftext|>" + (system + "<|extra_4|>" if system else "") + text + "<|extra_0|>"
        )
        assert rendered == expected
        texts.append(rendered)
    path, inputs = tmp_path / "tokenizer.json", tmp_path / "texts.json"
    path.write_text(tokenizer.backend_tokenizer.to_str())
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "hunyuan_moe_tokenizer"), str(path), str(inputs)],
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
    from transformers import AutoTokenizer, HunYuanMoEV1ForCausalLM

    assert transformers.__version__ == MANIFEST["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = HunYuanMoEV1ForCausalLM.from_pretrained(
        root,
        dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
        experts_implementation="batched_mm",
        device_map="auto",
        max_memory={0: "140GiB", "cpu": "90GiB"},
        offload_buffers=True,
    )
    assert all(
        not info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    assert all(
        p.dtype == (torch.float32 if name.endswith(".mlp.gate.wg.weight") else torch.bfloat16)
        for name, p in model.named_parameters()
    )
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    assert model.config.get_text_config()._experts_implementation == "batched_mm"
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    results = []
    with torch.inference_mode():
        for i, prompt in enumerate(case["prompts"]):
            if case["use_chat_template"][i]:
                messages = (
                    [dict(role="system", content=case["system_prompts"][i])]
                    if case["system_prompts"][i]
                    else []
                ) + [dict(role="user", content=prompt)]
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).input_ids
            else:
                ids = tokenizer(prompt, return_tensors="pt").input_ids
            assert 1 <= ids.shape[1] <= 64
            output = model.generate(
                ids.to(model.device),
                max_new_tokens=case["max_new_tokens"][i],
                repetition_penalty=1.0,
                do_sample=False,
                use_cache=False,
                eos_token_id=[127960, 127967],
                pad_token_id=127961,
            )
            tokens = output[0, ids.shape[1] :].cpu().tolist()
            results.append(
                dict(token_ids=tokens, text=tokenizer.decode(tokens, skip_special_tokens=True))
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_small_math():
    from families.hunyuan_moe.tests.math_check import check_math

    check_math()


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "hunyuan_moe"
    assert (runtime / "libtrtmc_model_hunyuan_moe.so").is_file()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime))).resolve()
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "hunyuan_moe_tokenizer", "hunyuan_moe_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math()
    with evidence_stage("tokenizer"):
        check_tokenizer(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=MANIFEST, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, case)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
            )
        )
    requests = [
        dict(
            prompt=prompt,
            max_new_tokens=case["max_new_tokens"][i],
            use_chat_template=case["use_chat_template"][i],
            system_prompt=case["system_prompts"][i],
            expected_token_ids=expected[i]["token_ids"],
            expected_text=expected[i]["text"],
        )
        for i, prompt in enumerate(case["prompts"])
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "hunyuan_moe_e2e"), str(bundle), str(runtime), str(inputs)]
        # Prefix replay reads the full checkpoint-scale plan set for every token.
        record_evidence("commands", dict(argv=command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        assert result.returncode == 0, (
            f"Hunyuan native consumer exited with {result.returncode}:\n{result.stderr}"
        )
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    assert actual == expected
    with evidence_stage("cli"):
        command = [
            os.environ["TRTMC_BINARY"],
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"][0]),
            "--temperature",
            "0",
            "--use-chat-template",
            "false",
        ]
        record_evidence("commands", dict(argv=command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=1200)
        assert result.returncode == 0, (
            f"Hunyuan CLI exited with {result.returncode}:\n{result.stderr}"
        )
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
    record_evidence("native", actual)
