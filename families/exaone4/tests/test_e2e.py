# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned EXAONE checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["name"] == "exaone4-32b")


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
    for manifest, case in (
        (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]
    ):
        if model_filters and not model_filters.intersection(
            {"exaone4", manifest["name"], case["name"]}
        ):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select EXAONE E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_EXAONE4_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _reference(model_dir, prompts, max_new_tokens, scored=None):
    """Greedy FP32 Transformers tokens; optionally score other continuations per step.

    For each continuation in ``scored`` the result holds, per generated token, how far
    its FP32 log-probability is below the best token at that step (0 for the argmax).
    """
    import torch
    from transformers import AutoTokenizer, Exaone4ForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = Exaone4ForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        trust_remote_code=False,
        attn_implementation="eager",
        device_map="cuda",
    ).eval()

    def next_logits(sequence):
        ids = torch.tensor([sequence], device="cuda")
        with torch.inference_mode():
            return model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, -1]

    stop_ids = {model.config.eos_token_id}
    results = []
    for prompt in prompts:
        sequence = tokenizer.encode(prompt) or [model.config.bos_token_id]
        source = list(sequence)
        generated = []
        for _ in range(max_new_tokens):
            token = int(next_logits(sequence).argmax())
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
    for result, continuation in zip(results, scored or []):
        sequence, gaps = list(result["source_ids"]), []
        for token in continuation:
            log_probs = torch.log_softmax(next_logits(sequence).double(), -1)
            gaps.append(float(log_probs.max() - log_probs[token]))
            sequence.append(token)
        result["native_log_prob_gaps"] = gaps
    model = None
    torch.cuda.empty_cache()
    return results


def _check_native_tokenizer(model_dir, runtime, tmp_path):
    from transformers import AutoTokenizer
    from tokenizers import AddedToken, Tokenizer
    from families.exaone4.model import tokenizer_bytes

    texts = [
        "The capital of France is",
        "NASA'S isn't an ordinary contraction.",
        "Café e\u0301 1234567890 中文かな 한국어",
        " A\tB\n\nC / 42! 😀",
        "<|begin_of_text|>Hello<|end_of_text|>",
        "",
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    encoded = tmp_path / "initialized-tokenizer.json"
    encoded.write_bytes(tokenizer_bytes(model_dir))
    command = [str(runtime / "exaone4_tokenizer"), str(encoded), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]

    reference = Tokenizer.from_file(str(encoded))
    assert reference.add_tokens([AddedToken("scatword", single_word=True)]) == 1
    lead = reference.token_to_id("Ã")
    tail = reference.token_to_id("©")
    assert lead is not None and tail is not None
    boundary_cases = ["scatword", "xscatword", "scatwordé", "（scatword）"]
    byte_cases = [[lead], [lead, tail]]
    reference.save(str(encoded))
    path.write_text(json.dumps([*boundary_cases, *byte_cases], ensure_ascii=False))
    output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(output.stdout) == [
        *(reference.encode(text).ids for text in boundary_cases),
        *(reference.decode(ids) for ids in byte_cases),
    ]


def _thresholds(case_name):
    path = ROOT / "thresholds" / f"{case_name}.json"
    return json.loads(path.read_text())["threshold_overrides"] if path.is_file() else {}


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = next(
        (manifest, case)
        for manifest in MANIFESTS
        for case in manifest["testcases"]
        if case["name"] == case_name
    )
    assert case["reference_precision"] == "fp32"
    exact = manifest["precision"] == "fp32"
    from families.exaone4.tests.decoder_check import check_cached_decoder

    check_cached_decoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "exaone4"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime)))
    command = [
        "cmake", "--build", str(native_build), "--target",
        "exaone4_plan_storage", "exaone4_tokenizer", "exaone4_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    import zstandard

    # Python and native storage implementations must preserve arbitrary binary plan bytes.
    raw = bytes(range(256)) * 4096 + b"\x00EXAONE\xff\x00"
    raw_path = tmp_path / "plan-storage.raw"
    encoded_path = tmp_path / "plan-storage.zst"
    raw_path.write_bytes(raw)
    encoded_path.write_bytes(zstandard.ZstdCompressor(write_checksum=True).compress(raw))
    subprocess.run(
        [str(native_build / "exaone4_plan_storage"), str(encoded_path), str(raw_path)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ.get("TRTMC_BINARY", str(native_build / "trtmc")))
    assert (runtime / "libtrtmc_model_exaone4.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "exaone4_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_EXAONE4_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    if exact:
        with evidence_stage("reference"):
            expected = _reference(model_dir, prompts, case["max_new_tokens"])
        assert expected[0]["token_ids"] != expected[1]["token_ids"], (
            "reference must respond to its source"
        )
        record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = tmp_path / "requests.json"
    requests.write_text(
        json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]} for text in prompts])
    )
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    if not exact:
        # 16-bit and FP8 GEMMs may flip near-tied greedy steps, so score every native token
        # under the FP32 reference instead of requiring the FP32 greedy path.
        with evidence_stage("reference"):
            expected = _reference(
                model_dir,
                prompts,
                case["max_new_tokens"],
                [native["token_ids"] for native in actual],
            )
        record_evidence("reference", expected)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        limits = _thresholds(case_name)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            if exact:
                assert native == reference
                continue
            assert native["source_ids"] == reference["source_ids"]
            assert native["token_ids"][0] == reference["token_ids"][0]
            gaps = reference["native_log_prob_gaps"]
            print("exaone4 native log-prob gaps", case_name, [round(gap, 4) for gap in gaps])
            assert max(gaps) <= limits["max_log_prob_gap"], gaps
            assert sum(gaps) / len(gaps) <= limits["mean_log_prob_gap"], gaps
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
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == actual[0]["token_ids"]
