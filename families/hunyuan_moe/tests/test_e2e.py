# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned BF16 Hunyuan generation through the public build, Task and CLI."""

from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

MANIFEST = json.loads((Path(__file__).parent / "manifests/hunyuan-a13b.json").read_text())
FP8_MANIFEST = json.loads((Path(__file__).parent / "manifests/hunyuan-a13b-fp8.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    manifest = FP8_MANIFEST if metafunc.function.__name__.endswith("_fp8_e2e") else MANIFEST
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
    for case in manifest["testcases"]:
        if models and not models.intersection({"hunyuan_moe", manifest["name"], case["name"]}):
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


def reference(root, case, log_probs=False):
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
            if log_probs:
                logits = model(output[:, :-1].to(model.device)).logits[0].float()
                results[-1]["sequence"] = output[0, :-1].cpu().tolist()
                results[-1]["log_probs"] = torch.log_softmax(logits, -1).cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def reference_in_child(root, case, log_probs=False):
    """Run ``reference`` in a child process.

    The reference model stays allocated on the GPU in the calling process after it is
    deleted (about 138 GiB for A13B). A child process returns all of it when it exits, so
    the next case, the build and the native run start with the GPU memory free.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(reference, root, case, log_probs).result()


def check_small_math():
    from families.hunyuan_moe.tests.math_check import check_math

    check_math()


@covers_variant(precision="bf16")
def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "hunyuan_moe"
    assert (runtime / "libtrtmc_model_hunyuan_moe.so").is_file()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime))).resolve()
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "hunyuan_moe_tokenizer",
        "hunyuan_moe_e2e",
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
        expected = reference_in_child(root, case)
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


@covers_variant(precision="bf16", quantization="fp8")
def test_official_checkpoint_fp8_e2e(case_name, tmp_path):
    """FP8 bundle: native generation, then teacher-forced scores against Transformers BF16.

    The native Task answers the case prompts. The BF16 greedy tokens of the case prompts
    and of the teacher-forced chat prompts are fed through the bundle's plans; every
    position is scored by top-1 agreement and KL(Transformers || engine).
    """
    from families.hunyuan_moe.tests.teacher_forced import log_probs, scores

    manifest = FP8_MANIFEST
    case = next(c for c in manifest["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16" and case["oracle"] == "teacher_forced"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "hunyuan_moe"
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime))).resolve()
    helper_build = ["cmake", "--build", str(native_build), "--target", "hunyuan_moe_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]),
    )
    extra = case["teacher_forced_prompts"]
    scored = dict(
        prompts=case["prompts"] + extra,
        use_chat_template=case["use_chat_template"] + [True] * len(extra),
        system_prompts=case["system_prompts"] + [""] * len(extra),
        max_new_tokens=case["max_new_tokens"] + [case["teacher_forced_tokens"]] * len(extra),
    )
    with evidence_stage("reference"):
        references = reference_in_child(root, scored, log_probs=True)
    expected = references[: len(case["prompts"])]
    record_evidence(
        "reference", [dict(token_ids=r["token_ids"], text=r["text"]) for r in references]
    )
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
                quantization=manifest["quantization"],
            )
        )
    requests = [
        dict(
            prompt=prompt,
            max_new_tokens=case["max_new_tokens"][i],
            use_chat_template=case["use_chat_template"][i],
            system_prompt=case["system_prompts"][i],
        )
        for i, prompt in enumerate(case["prompts"])
    ]
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "hunyuan_moe_e2e"), str(bundle), str(runtime), str(inputs)]
        record_evidence("commands", dict(argv=command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        assert result.returncode == 0, (
            f"Hunyuan native consumer exited with {result.returncode}:\n{result.stderr}"
        )
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    first = sum(a["token_ids"][0] == e["token_ids"][0] for a, e in zip(actual, expected))
    with evidence_stage("teacher_forced"):
        engine = log_probs(bundle, [r["sequence"] for r in references])
        kl, agree, finite = [], [], True
        for r, value in zip(references, engine):
            step_kl, step_agree, step_finite = scores(r["log_probs"], value)
            kl += step_kl
            agree += step_agree
            finite = finite and step_finite
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    record_evidence(
        "teacher_forced", dict(positions=len(kl), top1=top1, kl_mean=kl_mean, finite=finite)
    )
    print(
        f"hunyuan_moe fp8 teacher-forced over {len(kl)} positions: top-1 {top1:.4f}, "
        f"KL {kl_mean:.5f}, first tokens {first}/{len(actual)}"
    )
    print("native:", [a["text"] for a in actual], "reference:", [e["text"] for e in expected])
    assert first >= case["first_token_matches_min"], (first, actual, expected)
    assert finite, "the FP8 engine produced non-finite logits"
    assert top1 >= case["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= case["teacher_forced_kl_mean"], f"KL mean {kl_mean:.5f}"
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
            "true" if case["use_chat_template"][0] else "false",
        ]
        record_evidence("commands", dict(argv=command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=1200)
        assert result.returncode == 0, (
            f"Hunyuan CLI exited with {result.returncode}:\n{result.stderr}"
        )
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["token_ids"] == actual[0]["token_ids"] and cli["text"] == actual[0]["text"]
