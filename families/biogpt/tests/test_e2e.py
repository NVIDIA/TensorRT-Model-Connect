# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned BioGPT checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/biogpt.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for case in MANIFEST["testcases"]:
        if model_filters and not model_filters.intersection(
            {"biogpt", MANIFEST["name"], case["name"]}
        ):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select BioGPT E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_BIOGPT_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, BioGptForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = (
        BioGptForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    stop_ids = {model.config.eos_token_id}
    results = []
    for prompt in prompts:
        sequence = tokenizer.encode(prompt) or [model.config.bos_token_id]
        source = list(sequence)
        generated = []
        for _ in range(max_new_tokens):
            ids = torch.tensor([sequence], device="cuda")
            with torch.inference_mode():
                logits = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[0, -1]
            token = int(logits.argmax())
            generated.append(token)
            if token in stop_ids:
                break
            sequence.append(token)
        results.append(
            {
                "source_ids": source,
                "token_ids": generated,
                "text": tokenizer.decode(
                    generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
            }
        )
    del model, logits, ids
    torch.cuda.empty_cache()
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer
    from families.biogpt.model import tokenizer_spec

    texts = [
        "The patient was diagnosed with diabetes.",
        "Dr. Smith prescribed 5,300 mg of aspirin.",
        "Anti-inflammatory agents inhibit TNF-α.",
        "Café e\u0301 中文かな 한국어",
        '"The Jones\' house," she said...',
        " A\tB\n\nC / 42! 😀",
        "No. 12 vs. Nos. 4 and 5.",
        "<s>Hello</s><unk><pad>",
        "<s><s><pad></s><unk>",
        "Three...dots and text....here",
        "Finish with many dots" + "." * 128,
        "1980's isn't ordinary.",
        "",
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    encoded = tmp_path / "initialized-tokenizer.json"
    spec = tokenizer_spec(model_dir)
    encoded.write_text(json.dumps(spec))
    result = subprocess.run(
        [str(native_build / "biogpt_tokenizer"), str(encoded), str(path)],
        check=True,
        text=True,
        capture_output=True,
        timeout=60,
    )
    expected = [
        {
            "ids": tokenizer.encode(text),
            "text": tokenizer.decode(
                tokenizer.encode(text), skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        }
        for text in texts
    ]
    assert json.loads(result.stdout) == expected

    # Use explicit word boundaries so the spacing isolates Moses's CJK predicate.
    endpoint, _ = spec["cjk_ranges"][1]
    boundary, first, second = map(chr, range(endpoint, endpoint + 3))
    spec["vocab"] = {
        "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
        boundary + "</w>": 4, first + "</w>": 5, second + "</w>": 6,
    }
    encoded.write_text(json.dumps(spec))
    path.write_text(json.dumps([[4, 5], [5, 6]]))
    result = subprocess.run(
        [str(native_build / "biogpt_tokenizer"), str(encoded), str(path)],
        check=True, text=True, capture_output=True, timeout=60,
    )
    assert [item["text"] for item in json.loads(result.stdout)] == [
        f"{boundary} {first}", first + second,
    ]
    malformed_ranges = list(spec["cjk_ranges"])
    malformed_ranges[1] = [endpoint]
    spec["cjk_ranges"] = malformed_ranges
    encoded.write_text(json.dumps(spec))
    result = subprocess.run(
        [str(native_build / "biogpt_tokenizer"), str(encoded), str(path)],
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 1 and "CJK range requires two integer endpoints" in result.stderr


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    prompts = [case["prompt"], *case["additional_prompts"], case["prompt"]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case, "prompt": prompts[0], "prompts": prompts})
    assert case["reference_precision"] == "fp32"
    from families.biogpt.tests.decoder_check import check_cached_decoder

    check_cached_decoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "biogpt"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        command = ["cmake", "--build", str(native_build), "--target", "biogpt_e2e"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    for name in ("biogpt_e2e", "biogpt_tokenizer", "test_biogpt_sdk"):
        executable = native_build / name
        assert executable.is_file() and os.access(executable, os.X_OK), executable
    with evidence_stage("tokenizer"):
        _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ["TRTMC_BINARY"]).resolve()
    assert (runtime / "libtrtmc_model_biogpt.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "biogpt_e2e"
    assert consumer.is_file()
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], (
        "reference must respond to its source"
    )
    record_evidence("reference", {"text": expected[0]["text"], "requests": expected})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    inspected = subprocess.run([str(binary), "inspect", str(bundle)], check=True,
                                 capture_output=True, text=True, timeout=30)
    assert json.loads(inspected.stdout)["task"] == MANIFEST["task"]
    requests = tmp_path / "requests.json"
    requests.write_text(
        json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]} for text in prompts])
    )
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        native_env = os.environ.copy()
        native_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(runtime), native_env.get("LD_LIBRARY_PATH")) if part
        )
        for helper, libraries in (
            (consumer, ("libtrtmc_runtime.so", "libtrtmc_core.so")),
            (native_build / "test_biogpt_sdk", ("libtrtmc_c.so.1", "libtrtmc_runtime.so", "libtrtmc_core.so")),
        ):
            linkage = subprocess.run(["ldd", str(helper)], check=True, capture_output=True,
                                     text=True, env=native_env, timeout=30).stdout
            loaded = {}
            for line in linkage.splitlines():
                name, separator, target = line.strip().partition(" => ")
                if separator and name in libraries:
                    loaded[name] = Path(target.rsplit(" (", 1)[0]).resolve()
            for name in libraries:
                expected_library = runtime / name
                assert expected_library.is_file() and loaded.get(name) == expected_library.resolve(), (
                    name, loaded.get(name), expected_library
                )
            record_evidence("native_libraries", {name: str(path) for name, path in loaded.items()})
        result = subprocess.run(
            command, check=True, text=True, capture_output=True, env=native_env, timeout=600
        )
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    with evidence_stage("sdk"):
        public_requests = tmp_path / "sdk-requests.json"
        public_requests.write_text(json.dumps([
            {**row, "prompt": prompt, "max_new_tokens": case["max_new_tokens"]}
            for prompt, row in zip(prompts, expected, strict=True)
        ]))
        command = [str(native_build / "test_biogpt_sdk"), str(bundle), str(runtime), str(public_requests)]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=600, env=native_env)
    record_evidence("native", {"text": actual[0]["text"] if actual else "", "requests": actual})
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native.keys() == reference.keys()
            assert native["source_ids"] == reference["source_ids"]
            assert native["token_ids"] == reference["token_ids"]
            assert native["text"] == reference["text"]
        assert actual[0] == actual[-1]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--prompt",
        prompts[0],
        "--max-new-tokens",
        str(case["max_new_tokens"]),
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert (
        json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]
    )
