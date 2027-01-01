# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned multilingual translation through native Task and CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)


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
    for name, (manifest, case) in CASES.items():
        if models and not models.intersection({"seamless_m4t", manifest["name"], name}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select SeamlessM4T E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(manifest):
    if path := os.environ.get("TRTMC_SEAMLESS_M4T_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def check_inputs(root, native_build, tmp_path):
    from transformers import AutoTokenizer
    from families.seamless_m4t.model import tokenizer_model

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tokenizer.src_lang = "eng"
    prompts = [
        "Hello, world.",
        "",
        "a",
        " a",
        "  a",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "▁hello",
        "▁▁",
        "a▁b",
        "__eng__hello",
        "__eng__ hello",
        "  __eng__ hello",
        "<s> hi </s> <unk>",
        "<pad> test",
        "0123456789?!",
        "a\u00a0\u2003",
        "🦄🙂 ℌ",
    ]
    decoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    model = tmp_path / "tokenizer.model"
    model.write_bytes(tokenizer_model(root))
    description = tmp_path / "tokenizer.json"
    description.write_text(tokenizer.backend_tokenizer.to_str())
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(
        json.dumps(
            dict(prompts=prompts, source_ids=[256047] * len(prompts), decode=decoded),
            ensure_ascii=False,
        )
    )
    result = subprocess.run(
        [str(native_build / "seamless_m4t_tokenizer"), str(model), str(description), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        assert actual["ids"][i] == tokenizer.encode(prompt)
        assert actual["decoded"][i] == tokenizer.decode(decoded[i], skip_special_tokens=True)


def reference(root, manifest, case):
    import torch
    from transformers import SeamlessM4TForTextToText, AutoTokenizer
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.seamless_m4t.model import _open_torch_checkpoint

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = SeamlessM4TForTextToText.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=manifest["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    assert all(
        k.startswith(("speech_encoder.", "t2u_model.", "vocoder.")) for k in info["unexpected_keys"]
    )
    raw = _open_torch_checkpoint(root)
    state = model.state_dict()
    assert raw.keys() == state.keys()
    for name, value in raw.items():
        np.testing.assert_array_equal(value, state[name].detach().numpy())
    del raw, state
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = model.cuda().eval()
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for request in case["requests"]:
            tokenizer.src_lang = request["source_language"]
            inputs = tokenizer(request["prompt"], return_tensors="pt").to("cuda")
            assert inputs.input_ids.shape[1] <= manifest["max_sequence_length"]
            output = model.generate(
                **inputs,
                tgt_lang=request["target_language"],
                do_sample=False,
                use_cache=False,
                max_new_tokens=case["max_new_tokens"],
            )
            target = model.generation_config.text_decoder_lang_to_code_id[
                request["target_language"]
            ]
            assert output[0, :2].tolist() == [3, target]
            ids = output[0, 2:].tolist()
            results.append(
                dict(token_ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True))
            )
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from transformers import AutoTokenizer
    from families.seamless_m4t.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32" and case["exact_tokens"]
    check_stages()
    root = checkpoint(manifest)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "seamless_m4t"
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "seamless_m4t_tokenizer", "seamless_m4t_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    check_inputs(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    checkpoint_evidence = {"model_dir": str(root), "source": "local_override"}
    if not os.environ.get("TRTMC_SEAMLESS_M4T_MODEL_DIR"):
        checkpoint_evidence.update(
            source="hub_snapshot", hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint_evidence)
    with evidence_stage("reference"):
        expected = reference(root, manifest, case)
    assert expected[0] == expected[-1] and expected[0] != expected[1]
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
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    targets = json.loads((root / "generation_config.json").read_text())[
        "text_decoder_lang_to_code_id"
    ]
    requests = [
        dict(
            prompt=r["prompt"],
            max_new_tokens=case["max_new_tokens"],
            source_language_token_id=tokenizer.convert_tokens_to_ids(
                "__" + r["source_language"] + "__"
            ),
            target_language_token_id=targets[r["target_language"]],
        )
        for r in case["requests"]
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "seamless_m4t_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert actual == expected
    with evidence_stage("cli"):
        for i in (0, 2):
            command = [
                os.environ["TRTMC_BINARY"],
                "run",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--prompt",
                requests[i]["prompt"],
                "--max-new-tokens",
                str(case["max_new_tokens"]),
            ]
            if i:
                command.extend(
                    [
                        "--source-language-token-id",
                        str(requests[i]["source_language_token_id"]),
                        "--forced-bos-token-id",
                        str(requests[i]["target_language_token_id"]),
                    ]
                )
            result = subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=300
            )
            cli = json.loads(result.stdout.strip().splitlines()[-1])
            assert (
                cli["text"] == expected[i]["text"] and cli["token_ids"] == expected[i]["token_ids"]
            )
            record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
