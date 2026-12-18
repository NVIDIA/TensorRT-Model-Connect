# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Block FP8 MiMo generation through the public build, Task and CLI."""

from functools import partial
import gc
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/mimo-v2-flash.json").read_text())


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
        if models and not models.intersection({"mimo_v2_flash", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select MiMo V2 Flash E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_MIMO_V2_FLASH_MODEL_DIR"):
        return Path(path), {
            "source": "local_override",
            "requested_revision": MANIFEST["hf_revision"],
            "artifact_revision": None,
        }
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    return snapshot, {"source": "hub_snapshot", "hf_revision": snapshot.name}


def check_tokenizer(root, native_build, tmp_path, thinking_limit_prompt):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    limit_messages = [{"role": "user", "content": thinking_limit_prompt}]
    lengths = []
    for thinking in (True, False):
        rendered = tokenizer.apply_chat_template(
            limit_messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        lengths.append(len(tokenizer.encode(rendered)))
    assert lengths[0] == 64 and lengths[1] > 64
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
    for system, text, thinking in (
        ("", "Hi.", False),
        ("Be concise.", "Café", True),
        ("", "中文", True),
    ):
        messages = ([dict(role="system", content=system)] if system else []) + [
            dict(role="user", content=text)
        ]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        instruction = system or "You are MiMo, a helpful AI assistant engineered by Xiaomi."
        expected = (
            "<|im_start|>system\n"
            + instruction
            + "<|im_end|><|im_start|>user\n"
            + text
            + "<|im_end|><|im_start|>assistant\n"
            + ("" if thinking else "<think></think>")
        )
        assert rendered == expected
        texts.append(rendered)
    path, inputs = tmp_path / "tokenizer.json", tmp_path / "texts.json"
    path.write_text(tokenizer.backend_tokenizer.to_str())
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "mimo_v2_flash_tokenizer"), str(path), str(inputs)],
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


def reference_key_projection(projection, head_dim, hidden):
    import torch
    from transformers.integrations.finegrained_fp8 import fp8_linear

    block_rows, block_cols = projection.block_size
    blocks_per_head = (head_dim + block_rows - 1) // block_rows
    weights = projection.weight.split(head_dim, dim=0)
    scales = projection.weight_scale_inv.split(blocks_per_head, dim=0)
    return torch.cat(
        [
            fp8_linear(
                hidden,
                weight,
                scale,
                block_size=(block_rows, block_cols),
                allow_deepgemm=not projection._deepgemm_disabled,
            )
            for weight, scale in zip(weights, scales, strict=True)
        ],
        dim=-1,
    )


def adapt_reference_key_projections(model):
    # The checkpoint quantizes global keys in separate 192-row KV heads.
    # Evaluate each head with the upstream FP8 operator and its own scale grid.
    for layer in model.model.layers:
        attention = layer.self_attn
        if attention.layer_type == "sliding_attention":
            continue
        projection = attention.k_proj
        rows, columns = projection.weight.shape
        block_rows, block_cols = projection.block_size
        if projection.weight_scale_inv.shape == (rows // block_rows, columns // block_cols):
            continue
        head_dim = attention.head_dim
        blocks_per_head = (head_dim + block_rows - 1) // block_rows
        assert rows % head_dim == columns % block_cols == 0
        assert projection.weight_scale_inv.shape == (
            rows // head_dim * blocks_per_head,
            columns // block_cols,
        )
        assert projection.bias is None and projection.activation_scale is None
        forward = partial(reference_key_projection, projection, head_dim)
        # Accelerate materializes any offloaded parameters before this call.
        if hasattr(projection, "_old_forward"):
            projection._old_forward = forward
        else:
            projection.forward = forward


def reference(root, case):
    import torch
    import transformers
    from transformers import AutoTokenizer

    from families.mimo_v2_flash.tests.reference import load_reference_checkpoint

    assert transformers.__version__ == MANIFEST["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = load_reference_checkpoint(
        root,
        device_map="auto",
        max_memory={0: "140GiB", "cpu": "170GiB"},
        offload_buffers=True,
    )
    assert all(
        not info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float8_e4m3fn
    assert model.model.layers[1].mlp.experts.gate_up_proj.dtype == torch.float8_e4m3fn
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert model.model.layers[1].mlp.gate.weight.dtype == torch.float32
    assert model.model.layers[1].mlp.gate.e_score_correction_bias.dtype == torch.float32
    adapt_reference_key_projections(model)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    results = []
    score_evidence = []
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
                    enable_thinking=case["enable_thinking"][i],
                ).input_ids
            else:
                ids = tokenizer(prompt, return_tensors="pt").input_ids
            assert 1 <= ids.shape[1] <= 64
            output = model.generate(
                ids.to(model.device),
                max_new_tokens=case["max_new_tokens"][i],
                do_sample=False,
                use_cache=False,
                eos_token_id=[151645],
                pad_token_id=151643,
                return_dict_in_generate=True,
                output_scores=True,
            )
            tokens = output.sequences[0, ids.shape[1] :].cpu().tolist()
            steps = []
            for token, scores in zip(tokens, output.scores, strict=True):
                values, indices = scores[0].topk(2)
                steps.append(
                    dict(
                        token_id=token,
                        score=scores[0, token].item(),
                        top_ids=indices.tolist(),
                        top_scores=values.tolist(),
                    )
                )
            score_evidence.append(dict(prompt_ids=ids[0].tolist(), steps=steps))
            results.append(
                dict(token_ids=tokens, text=tokenizer.decode(tokens, skip_special_tokens=True))
            )
    record_evidence("reference_scores", score_evidence)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_small_math():
    from huggingface_hub import snapshot_download
    from kernels import get_local_kernel
    from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING

    from families.mimo_v2_flash.tests.math_check import check_math

    (dependency,) = MANIFEST["hf_dependencies"]
    snapshot = snapshot_download(**dependency, local_files_only=True)
    # Transformers 5.19 checks this cache before looking up a Hub kernel.
    _KERNEL_MODULE_MAPPING["finegrained-fp8"] = get_local_kernel(Path(snapshot))
    check_math()


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16"
    root, identity = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "mimo_v2_flash"
    assert (runtime / "libtrtmc_model_mimo_v2_flash.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "mimo_v2_flash_tokenizer",
        "mimo_v2_flash_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math()
    with evidence_stage("tokenizer"):
        check_tokenizer(
            root, native_build, tmp_path, case["prompts"][case["thinking_limit_prompt_index"]]
        )
    record_evidence("inputs", dict(manifest=MANIFEST, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], **identity),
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
            enable_thinking=case["enable_thinking"][i],
            reject_without_thinking=i == case["thinking_limit_prompt_index"],
            expected_token_ids=expected[i]["token_ids"],
            expected_text=expected[i]["text"],
        )
        for i, prompt in enumerate(case["prompts"])
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "mimo_v2_flash_e2e"), str(bundle), str(runtime), str(inputs)]
        # Prefix replay reads the full checkpoint-scale plan set for every token.
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=7200)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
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
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=1200)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
