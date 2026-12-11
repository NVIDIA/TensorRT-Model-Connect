# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned BitNet checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/bitnet-2b-4t.json").read_text())


def pytest_generate_tests(metafunc):
    import pytest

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
        if model_filters and not model_filters.intersection({"bitnet", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select BitNet E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_BITNET_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, BitNetForCausalLM

    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = BitNetForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        prompt_length = inputs.input_ids.shape[1]
        with torch.inference_mode():
            # Native prefill uses the same one-token decoder as generation.
            # Bulk prefill changes FP32 reductions before BitNet's activation rounding.
            cache = None
            for position in range(prompt_length - 1):
                cache = model(input_ids=inputs.input_ids[:, position:position + 1],
                              attention_mask=inputs.attention_mask[:, :position + 1],
                              past_key_values=cache, use_cache=True, logits_to_keep=1).past_key_values
            output = model.generate(**inputs, past_key_values=cache,
                                    do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.generation_config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id or model.config.eos_token_id)
        ids = output[0, prompt_length:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "ektedir", "NASA'S isn't an ordinary contraction.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [str(native_build / "bitnet_tokenizer"), str(model_dir / "tokenizer.json"), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def _run_reference(model_dir, native_build, work, case_name):
    from tools.ci.environment import prepared_python
    from tools.e2e_evidence import record_evidence

    repository = Path(__file__).resolve().parents[3]
    python = prepared_python(repository, "bitnet", dict(os.environ))
    work.mkdir()
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (repository / "core/builder", repository)
    )
    command = [str(python), "-m", "families.bitnet.tests.test_e2e",
               str(model_dir.resolve()), str(native_build.resolve()), str(work), case_name]
    record_evidence("commands", {"argv": command})
    subprocess.run(command, check=True, env=environment, cwd=repository, timeout=1800)
    record_evidence("reference_environment", json.loads((work / "environment.json").read_text()))
    return json.loads((work / "reference.json").read_text())


def test_official_checkpoint_e2e(case_name, tmp_path):
    from tools.e2e_evidence import evidence_stage, record_evidence

    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "bitnet"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "bitnet_tokenizer", "test_bitnet_sdk_c", "test_bitnet_sdk_cpp"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_bitnet.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "test_bitnet_sdk_cpp"
    assert consumer.is_file()
    prompts = [case["test_prompt"], *case["additional_prompts"], case["test_prompt"]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_BITNET_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _run_reference(model_dir, native_build, tmp_path / "reference", case_name)
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    assert expected[2]["token_ids"][-1] == 128009, "chat case must exercise the second EOS label"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    # Verify the actual bundled tokenizer's source IDs before both SDK input forms.
    with bundle.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
        section = header["sections"]["tokenizer.json"]
        stream.seek(section["offset"], 1)
        tokenizer = tmp_path / "bundled-tokenizer.json"
        tokenizer.write_bytes(stream.read(section["length"]))
        assert tokenizer.stat().st_size == section["length"]
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps(prompts, ensure_ascii=False))
    tokenized = subprocess.run([str(native_build / "bitnet_tokenizer"), str(tokenizer), str(texts)],
                               capture_output=True, text=True, check=True, timeout=120)
    source_ids = json.loads(tokenized.stdout)
    assert source_ids == [item["source_ids"] for item in expected]
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "source_ids": ids, "max_new_tokens": case["max_new_tokens"]}
                                   for text, ids in zip(prompts, source_ids, strict=True)]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native == reference
        assert actual[0] == actual[-1]
    with evidence_stage("sdk_c"):
        for index in (0, 2):
            command = [str(native_build / "test_bitnet_sdk_c"), str(bundle), str(runtime),
                       prompts[index], str(case["max_new_tokens"])]
            result = subprocess.run(command, check=True, capture_output=True, timeout=180)
            ids, text = result.stdout.split(b"\n", 1)
            assert [int(token) for token in ids.split()] == expected[index]["token_ids"]
            assert text.decode("utf-8") == expected[index]["text"]
            record_evidence("commands", {"argv": command})
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]



if __name__ == "__main__":
    import transformers

    model_dir, native_build, work = map(Path, sys.argv[1:4])
    case = next(item for item in MANIFEST["testcases"] if item["name"] == sys.argv[4])
    from families.bitnet.tests.decoder_check import check_cached_decoder

    from importlib.metadata import distribution

    direct_url = json.loads(distribution("transformers").read_text("direct_url.json") or "{}")
    assert direct_url.get("url") == (
        "https://codeload.github.com/huggingface/transformers/tar.gz/096f25ae1f501a084d8ff2dcaf25fbc2bd60eba4"
    )

    check_cached_decoder()
    _check_native_tokenizer(model_dir, native_build, work)
    prompts = [case["test_prompt"], *case["additional_prompts"], case["test_prompt"]]
    expected = _reference(model_dir, prompts, case["max_new_tokens"])
    (work / "reference.json").write_text(json.dumps(expected))
    (work / "environment.json").write_text(
        json.dumps({"python": sys.executable, "transformers": transformers.__version__})
    )
