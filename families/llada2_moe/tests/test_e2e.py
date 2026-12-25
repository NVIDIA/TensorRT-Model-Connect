# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned modular image pipeline through native TensorRT and command-line PNG."""

import gc
import json
import os
from pathlib import Path
import struct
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


MASK_ID = 156895
BLOCK = 8


def kl_windows(tokenizer, texts):
    """Prefixes of each text ending in a masked block: fully masked, and every other position.

    The last four block ends of the first 128 tokens of each text, as block diffusion decoding
    sees them before and during the denoising of a block.
    """
    windows = []
    for text in texts:
        ids = tokenizer(text).input_ids
        length = min(len(ids), 128) // BLOCK * BLOCK
        assert length >= 6 * BLOCK, text
        for end in range(length, length - 4 * BLOCK, -BLOCK):
            block = ids[end - BLOCK : end]
            windows.append(ids[: end - BLOCK] + [MASK_ID] * BLOCK)
            windows.append(
                ids[: end - BLOCK] + [MASK_ID if i % 2 == 0 else t for i, t in enumerate(block)]
            )
    return windows


def block_mask(length, device, dtype):
    import torch

    blocks = torch.tril(torch.ones(length // BLOCK, length // BLOCK, device=device))
    mask = blocks.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return mask[None, None].to(dtype)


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
        # FP32 logits of the last (masked) block of each KL window, as generate() calls forward.
        logits = []
        for window in kl_windows(tokenizer, case.get("kl_texts", [])):
            length = len(window)
            output = model(
                torch.tensor([window], device="cuda"),
                attention_mask=block_mask(length, "cuda", torch.bfloat16),
                position_ids=torch.arange(length, device="cuda")[None],
            )
            logits.append(output.logits[0, -BLOCK:].float().cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results, logits


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def bundle_logits(bundle, windows):
    """Logits of the last block of each window through the bundle's embedding, decoder and head."""
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for name in ("embedding", "decoder", "head"):
        engine = runtime.deserialize_cuda_engine(read_section(bundle, name + ".plan"))
        engines[name] = engine, engine.create_execution_context()
    stream = torch.cuda.Stream()

    def run(name, **inputs):
        engine, context = engines[name]
        for key, value in inputs.items():
            assert context.set_input_shape(key, tuple(value.shape))
            assert context.set_tensor_address(key, value.data_ptr())
        outputs = {}
        for i in range(engine.num_io_tensors):
            key = engine.get_tensor_name(i)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                dtype = torch.int32 if engine.get_tensor_dtype(key) == trt.int32 else torch.float32
                shape = tuple(context.get_tensor_shape(key))
                outputs[key] = torch.empty(shape, dtype=dtype, device="cuda")
                assert context.set_tensor_address(key, outputs[key].data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs

    result = []
    for window in windows:
        length = len(window)
        index = torch.arange(length, device="cuda")
        hidden = run("embedding", input_ids=torch.tensor([window], dtype=torch.int32).cuda())
        hidden = run(
            "decoder",
            hidden=hidden["hidden"],
            positions=index.to(torch.int32)[None],
            attention_bias=block_mask(length, "cuda", torch.float32).contiguous(),
        )["next_hidden"]
        block = index[-BLOCK:].to(torch.int32).contiguous()
        result.append(run("head", hidden=hidden, block_indices=block)["logits"][0].cpu())
    engines.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def check_logits(root, case, bundle, reference_logits):
    """KL(FP32 PyTorch || bundle) and top-1 agreement over the masked-block logits."""
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    actual = bundle_logits(bundle, kl_windows(tokenizer, case["kl_texts"]))
    kl, agree = [], []
    for expected, value in zip(reference_logits, actual, strict=True):
        target = torch.log_softmax(expected.double(), -1)
        logits = torch.log_softmax(value.double(), -1)
        assert torch.isfinite(logits).all()
        kl += (target.exp() * (target - logits)).sum(-1).tolist()
        agree += (target.argmax(-1) == logits.argmax(-1)).tolist()
    kl_mean, top1 = sum(kl) / len(kl), sum(agree) / len(agree)
    print(
        f"LLaDA2 {case['name']} masked-block logits over {len(kl)} positions: "
        f"KL mean {kl_mean:.4f} max {max(kl):.4f}, top-1 {top1:.4f}"
    )
    record_evidence("metrics", {"kl_mean": kl_mean, "kl_max": max(kl), "top1_agreement": top1})
    assert top1 >= case["top1_min"], f"top-1 {top1:.4f}"
    assert kl_mean <= case["kl_mean_max"], f"KL mean {kl_mean:.4f}"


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
        expected, reference_logits = reference(root, case)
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
                quantization=manifest.get("quantization"),
            )
        )
    if case.get("kl_texts"):
        with evidence_stage("logits"):
            check_logits(root, case, bundle, reference_logits)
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
    if "token_agreement_min" in case:
        # Quantized builds: the masked-block logit check bounds the quality; the native tokens
        # must mostly agree with FP32, and the SDK and CLI must reproduce the native output.
        assert actual[0] == actual[-1]
        same = total = 0
        for native, reference_output in zip(actual, expected, strict=True):
            same += sum(a == b for a, b in zip(native["tokens"], reference_output["tokens"]))
            total += max(len(native["tokens"]), len(reference_output["tokens"]))
        print(f"LLaDA2 {case['name']} native tokens equal to FP32: {same}/{total}")
        record_evidence("metrics", {"native_token_agreement": same / total})
        assert same / total >= case["token_agreement_min"], f"token agreement {same}/{total}"
        expected = actual
    else:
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
