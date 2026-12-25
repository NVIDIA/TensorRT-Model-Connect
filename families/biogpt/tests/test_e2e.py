# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned BioGPT checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

The FP32 bundle must generate exactly the greedy token IDs and text of the FP32 Transformers
model. A case with ``logit_margin`` (fp16 and quantized bundles, whose rounding can flip a
near tie) instead requires every generated token to be within that margin of the FP32
model's largest logit given the same prefix, and, with ``min_token_agreement``, at least that
share of all generated tokens to equal the FP32 greedy token at the same position. With
``max_engine_kl`` the bundle's decoder is also teacher-forced along every FP32 reference
sequence and its mean KL divergence from the FP32 model must stay within that bound: the
generated tokens alone cannot tell a slightly worse build from a good one.
"""

import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["name"] == "biogpt")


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
    for manifest, case in [(item, case) for item in MANIFESTS for case in item["testcases"]]:
        if model_filters and not model_filters.intersection(
            {"biogpt", manifest["name"], case["name"]}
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


def _model(model_dir):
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
    return tokenizer, model


def _margins(model, source_ids, token_ids):
    """Per generated token: the FP32 model's largest logit minus the logit of that token."""
    import torch

    ids = torch.tensor([source_ids + token_ids], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
    logits = logits[len(source_ids) - 1 : -1].float()
    chosen = logits.gather(1, torch.tensor(token_ids, device="cuda")[:, None])[:, 0]
    return (logits.max(-1).values - chosen).tolist()


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, model, sequences):
    """Mean KL(FP32 Transformers || bundle decoder), teacher-forced along ``sequences``."""
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "decoder.plan")
    )
    context = engine.create_execution_context()
    shape = (config["max_sequence_length"], config["kv_width"])
    divergences = []
    for sequence in sequences:
        past = {
            f"past_{kind}_{layer}": torch.zeros(shape, device="cuda")
            for layer in range(config["num_layers"])
            for kind in ("k", "v")
        }
        present = {name.replace("past_", "present_"): torch.zeros_like(t) for name, t in past.items()}
        logits = torch.empty(1, config["vocab_size"], device="cuda")
        rows = []
        for position, token in enumerate(sequence):
            tensors = {
                "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                "position": torch.tensor([position], dtype=torch.int32, device="cuda"),
                "logits": logits,
                **past,
                **present,
            }
            for name, tensor in tensors.items():
                assert context.set_tensor_address(name, tensor.data_ptr())
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            rows.append(torch.log_softmax(logits[0].float(), -1))
            past, present = (
                {name.replace("present_", "past_"): t for name, t in present.items()},
                {name.replace("past_", "present_"): t for name, t in past.items()},
            )
        actual = torch.stack(rows)
        assert torch.isfinite(actual).all()
        ids = torch.tensor([sequence], device="cuda")
        with torch.inference_mode():
            expected = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
        expected = torch.log_softmax(expected.float(), -1)
        divergences.append((expected.exp() * (expected - actual)).sum(-1))
    return float(torch.cat(divergences).mean())


def _reference(tokenizer, model, prompts, max_new_tokens):
    import torch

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
    manifest, case = next(
        (item, case) for item in MANIFESTS for case in item["testcases"] if case["name"] == case_name
    )
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case, "prompt": prompts[0], "prompts": prompts})
    assert case["reference_precision"] == "fp32"
    from families.biogpt.tests.decoder_check import check_cached_decoder

    check_cached_decoder(manifest["precision"])
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "biogpt"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    command = ["cmake", "--build", str(native_build), "--target", "biogpt_tokenizer", "biogpt_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    with evidence_stage("tokenizer"):
        _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_biogpt.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "biogpt_e2e"
    assert consumer.is_file()
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    tokenizer, model = _model(model_dir)
    with evidence_stage("reference"):
        expected = _reference(tokenizer, model, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], (
        "reference must respond to its source"
    )
    record_evidence("reference", {"text": expected[0]["text"], "requests": expected})
    margin = case.get("logit_margin")
    model.cpu()  # the GPU holds the engine during the build and the native run
    import torch

    torch.cuda.empty_cache()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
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
        native_env = os.environ.copy()
        native_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(runtime), native_env.get("LD_LIBRARY_PATH")) if part
        )
        libraries = ("libtrtmc_runtime.so", "libtrtmc_core.so")
        linkage = subprocess.run(
            ["ldd", command[0]], check=True, capture_output=True, text=True, env=native_env, timeout=30
        ).stdout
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
    record_evidence("native", {"text": actual[0]["text"] if actual else "", "requests": actual})
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        model.cuda()
        equal = total = 0
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native.keys() == reference.keys()
            assert native["source_ids"] == reference["source_ids"]
            if margin is None:
                assert native["token_ids"] == reference["token_ids"]
                assert native["text"] == reference["text"]
                continue
            assert native["token_ids"]
            gaps = _margins(model, native["source_ids"], native["token_ids"])
            same = sum(a == b for a, b in zip(native["token_ids"], reference["token_ids"]))
            equal, total = equal + same, total + len(reference["token_ids"])
            print(
                f"BioGPT logit margin: largest gap {max(gaps):.4g} (bound {margin}), "
                f"{same}/{len(reference['token_ids'])} tokens equal to the FP32 greedy tokens"
            )
            assert max(gaps) <= margin, gaps
        if margin is not None and "min_token_agreement" in case:
            print(f"BioGPT token agreement {equal}/{total} (bound {case['min_token_agreement']})")
            assert equal >= case["min_token_agreement"] * total, (equal, total)
        if "max_engine_kl" in case:
            sequences = [item["source_ids"] + item["token_ids"] for item in expected]
            divergence = _engine_kl(bundle, model, sequences)
            print(f"BioGPT teacher-forced KL {divergence:.3g} (bound {case['max_engine_kl']})")
            record_evidence("compare", {"engine_kl": divergence})
            assert divergence <= case["max_engine_kl"], divergence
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
