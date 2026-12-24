# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native CLI and C++ SDK translation with the pinned Transformers checkpoint."""

import json
import os
import struct
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant


ROOT = Path(__file__).parent
FAMILY = "fsmt"
MANIFESTS = {
    path.name: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# All manifests share one checkpoint and one sequence capacity.
_SOURCES = {
    (manifest["hf_id"], manifest["hf_revision"], manifest["max_sequence_length"])
    for manifest in MANIFESTS.values()
}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION, MAX_SEQUENCE_LENGTH),) = _SOURCES
NAMES = {manifest["name"] for manifest in MANIFESTS.values()}


def _variant(source):
    manifest = MANIFESTS[source]
    return manifest["precision"], manifest.get("quantization") or "none"


def _selector_set(items):
    return {name.strip() for item in items or () for name in str(item).split(",") if name.strip()}


def _selection(config):
    models = _selector_set(config.getoption("--e2e-model"))
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line.strip()
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, _selector_set(config.getoption("--e2e-testcase"))


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selection(metafunc.config)
    variant = getattr(metafunc.function, "trtmc_variant", None)
    owned = [name for name, (source, _) in CASES.items() if _variant(source) == variant]
    if not models and not cases:
        metafunc.parametrize(
            "case_name",
            [pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selector required"))
             for name in owned],
        )
        return
    model_names = {FAMILY, *NAMES, *CASES}
    if models and not models & model_names and not any(name.startswith("fsmt-") for name in models):
        metafunc.parametrize("case_name", [])
        return
    unknown = {name for name in (models | cases) - model_names if name.startswith("fsmt-")}
    if unknown:
        raise pytest.UsageError(f"Unknown FSMT E2E selectors: {sorted(unknown)}")
    allowed = [name for name in CASES if not models or models.intersection(
        {FAMILY, MANIFESTS[CASES[name][0]]["name"], name}
    )]
    selected = [name for name in allowed if not cases or name in cases]
    excluded = (cases & CASES.keys()) - set(allowed)
    if excluded or (not selected and models & model_names):
        raise pytest.UsageError("The E2E selectors did not select the requested FSMT cases")
    metafunc.parametrize("case_name", [name for name in selected if name in owned])


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"selected FSMT E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"selected FSMT E2E requires an existing {name}"
    return path


def _run_json(args, runtime, stdin=None):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH", "")))
    )
    result = subprocess.run(
        args, input=stdin,
        text=True, capture_output=True, timeout=180, env=env,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    payload = [line for line in result.stdout.splitlines() if line.startswith(("{", "["))]
    assert len(payload) == 1, result.stdout[-4000:]
    return json.loads(payload[0])


def _prompt(case):
    path = ROOT / "data" / case["source_file"]
    return path, path.read_bytes().decode("utf-8")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    import torch
    from sacremoses import MosesDetokenizer
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC

    from families.fsmt.config import Config
    from families.fsmt.tokenizer import tokenizer_config

    directory = Path(snapshot_download(
        repo_id=HF_ID, revision=HF_REVISION, local_files_only=True,
    ))
    assert directory.name == HF_REVISION
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    binary = _required_path("TRTMC_BINARY")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime / "libtrtmc_model_fsmt.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    assert torch.cuda.is_available(), "selected FSMT E2E requires a CUDA GPU"
    output = tmp_path_factory.mktemp("fsmt")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    prompts = sorted({_prompt(case)[1] for _, case in CASES.values()})
    prompts.extend(["I can’t believe it! Mr. Müller paid $5,300.", "<s>Berlin.</s>", "你好，world!", "<pad>"])
    cfg = Config.from_directory(directory, MAX_SEQUENCE_LENGTH)
    tokenizer_path = output / "tokenizer.json"
    tokenizer_path.write_text(json.dumps(tokenizer_config(directory, cfg)), encoding="utf-8")
    native = _run_json([native_dir / "test_fsmt_tokenizer", tokenizer_path], runtime, json.dumps({
        "vocab": cfg.target_vocab, "prompts": prompts, "tokens": [],
    }))
    expected = [tokenizer(prompt) for prompt in prompts]
    assert native["ids"] == [source.input_ids for source in expected]
    assert native["masks"] == [source.attention_mask for source in expected]

    quotes = ["„„", "Hallo", "“", "weiter"]
    special = ["<s>", "<pad>", "</s>", "<unk>"]
    quote_vocabulary = special + [word + "</w>" for word in quotes]
    quote_payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    quote_payload.update(source=quote_vocabulary, target=quote_vocabulary)
    quote_path = output / "quote-tokenizer.json"
    quote_path.write_text(json.dumps(quote_payload), encoding="utf-8")
    decoded = _run_json([native_dir / "test_fsmt_tokenizer", quote_path], runtime, json.dumps({
        "vocab": len(quote_vocabulary), "prompts": [], "tokens": [[4, 5, 6, 7]],
    }))
    assert decoded["text"] == [MosesDetokenizer(lang="de").detokenize(quotes)]
    bundles = {}

    def bundle(source):
        if source in bundles:
            return bundles[source]
        manifest = MANIFESTS[source]
        path = output / manifest["bundle"]
        build(BuildRequest(
            model_dir=directory, output_path=path, family=FAMILY, task=manifest["task"],
            backend="trt", precision=manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        ))
        notice = _run_json([binary, "inspect", path], runtime)["sections"]["notices/sacremoses.txt"]
        with path.open("rb") as stream:
            assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
            header_size = int.from_bytes(stream.read(8), "little")
            stream.seek(header_size + notice["offset"], 1)
            assert stream.read(notice["length"]) == (ROOT.parent / "NOTICE").read_bytes()
        bundles[source] = path
        return path
    prior_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model, info = AutoModelForSeq2SeqLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.float32, output_loading_info=True,
        )
        assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
        reference = model.cuda().eval()
        yield binary, native_dir, runtime, bundle, reference, tokenizer
    finally:
        torch.set_float32_matmul_precision(prior_precision)


def _bundle_sections(bundle):
    data = Path(bundle).read_bytes()
    (header_length,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16 : 16 + header_length])
    base = 16 + header_length
    return {
        name: data[base + item["offset"] : base + item["offset"] + item["length"]]
        for name, item in header["sections"].items()
    }


def _positions(ids):
    """FSMT position IDs: padding keeps 1, the other tokens count up from 2 (as the runtime)."""
    result, count = [], 1
    for token in ids:
        count += token != 1
        result.append(1 if token == 1 else count)
    return result


def teacher_forced_kl(bundle, reference, source_ids, reference_ids):
    """Mean KL(Transformers || engine) of the next-token distributions along ``reference_ids``.

    The bundle's encoder and decoder plans run from Python. The decoder reruns the whole
    output prefix for every step, as the runtime does. Transformers scores the same tokens in
    one teacher-forced pass. Returns the mean KL and the share of steps with the same top token.
    """
    import tensorrt as trt
    import torch

    tokens = [reference.generation_config.decoder_start_token_id, *reference_ids[:-1]]
    with torch.inference_mode():
        expected = reference(
            input_ids=torch.tensor([source_ids], device="cuda"),
            decoder_input_ids=torch.tensor([tokens], device="cuda"),
            use_cache=False,
        ).logits[0].float()
    sections = _bundle_sections(bundle)
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engines = {name: runtime.deserialize_cuda_engine(sections[name])
               for name in ("encoder.plan", "engine.plan")}
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}
    stream = torch.cuda.current_stream()

    def run(name, feeds, output, shape):
        context = contexts[name]
        for key, value in feeds.items():
            context.set_input_shape(key, tuple(value.shape))
            context.set_tensor_address(key, value.data_ptr())
        result = torch.empty(shape, device="cuda")
        context.set_tensor_address(output, result.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        return result

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    mask = ints([1] * len(source_ids))
    memory = run("encoder.plan", {"ids": ints(source_ids), "positions": ints(_positions(source_ids)),
                                  "source_mask": mask}, "encoder_hidden", (len(source_ids), reference.config.d_model))
    actual = []
    for step in range(1, len(tokens) + 1):
        prefix = tokens[:step]
        causal = torch.tril(torch.ones(step, step, dtype=torch.int32, device="cuda"))[None]
        logits = run("engine.plan", {
            "ids": ints(prefix), "positions": ints(_positions(prefix)), "source_mask": mask,
            "encoder_hidden": memory, "causal": causal, "last_row": ints([step - 1]),
        }, "logits", (1, reference.config.tgt_vocab_size))
        actual.append(logits[0])
    stream.synchronize()
    actual = torch.stack(actual)
    assert torch.isfinite(actual).all()
    reference_log = torch.log_softmax(expected, -1)
    kl = (reference_log.exp() * (reference_log - torch.log_softmax(actual, -1))).sum(-1)
    agreement = (expected.argmax(-1) == actual.argmax(-1)).float().mean()
    return float(kl.mean()), float(agreement)


def _check_translation(tmp_path, label, native, reference):
    native_path = tmp_path / f"{label}-native.json"
    reference_path = tmp_path / f"{label}-reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    native_tokens, reference_tokens = native["token_ids"], reference["token_ids"]
    token_mismatches = abs(len(native_tokens) - len(reference_tokens)) + sum(
        actual != expected for actual, expected in zip(native_tokens, reference_tokens)
    )
    text_mismatches = int(native["text"] != reference["text"])
    record_evidence("reference_comparison", {
        "label": label,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": name, "label": name.replace("_", " "), "scope": "independent_reference",
             "actual": count, "operator": "==", "expected": 0, "passed": count == 0}
            for name, count in (("token_mismatches", token_mismatches),
                                ("text_mismatches", text_mismatches))
        ],
    })
    assert native_tokens == reference_tokens
    assert native["text"] == reference["text"]


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_fsmt_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fsmt_fp16_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_fsmt_fp8_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


def _check_case(case_name, request, tmp_path):
    import torch
    binary, native_dir, runtime, build_bundle, reference, tokenizer = request.getfixturevalue(
        "checkpoint"
    )
    source_name, case = CASES[case_name]
    manifest = MANIFESTS[source_name]
    bundle = build_bundle(source_name)
    path, prompt = _prompt(case)
    count = case["max_new_tokens"]
    record_evidence("inputs", {"prompt": prompt, "source_file": path, "max_new_tokens": count})
    record_evidence("checkpoint", {key: manifest[key] for key in ("hf_id", "hf_revision", "precision")})

    with evidence_stage("reference"), torch.inference_mode():
        source = tokenizer(prompt, return_tensors="pt").to("cuda")
        input_ids = source.input_ids[0].tolist()
        generated = reference.generate(**source, max_new_tokens=count)[0]
        assert generated[0].item() == reference.generation_config.decoder_start_token_id
        reference_ids = generated[1:].tolist()
        reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)
        assert reference_text.strip() and reference_ids[-1] == 2
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    with evidence_stage("native"):
        native = _run_json([
            binary, "run", bundle, "--runtime-root", runtime, "--prompt", prompt,
            "--max-new-tokens", str(count),
        ], runtime)
    native_ids, native_text = native["token_ids"], native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    if "max_teacher_forced_kl" in case:
        # One translation cannot tell a coarser FP8 build from a good one, so a quantized case
        # also bounds the per-token KL of the engines against Transformers.
        kl, agreement = teacher_forced_kl(bundle, reference, input_ids, reference_ids)
        record_evidence("teacher_forced", {"kl": kl, "top_token_agreement": agreement})
        assert kl <= case["max_teacher_forced_kl"], f"teacher-forced KL {kl:.4g}"
    _check_translation(tmp_path, "cli", {"token_ids": native_ids, "text": native_text},
                       {"token_ids": reference_ids, "text": reference_text})

    # Reuse one loaded C++ Task, including a changed source profile and mask.
    padded = [1, *input_ids, 1]
    if case["source_file"] == "berlin-train.txt":
        padded.extend([1] * (manifest["max_sequence_length"] - len(padded)))
    sdk_inputs = tmp_path / "sdk-inputs.json"
    sdk_inputs.write_text(json.dumps([
        {"text": prompt, "max_new_tokens": count},
        {"tokens": padded, "max_new_tokens": count},
        {"tokens": input_ids, "max_new_tokens": 1},
    ], ensure_ascii=False), encoding="utf-8")
    record_evidence("sdk_inputs", sdk_inputs)
    sdk = _run_json([native_dir / "test_fsmt_sdk", bundle, runtime], runtime,
                    sdk_inputs.read_text(encoding="utf-8"))
    assert len(sdk) == 3

    with torch.inference_mode():
        padded_ids = torch.tensor([padded], device="cuda")
        padded_reference = reference.generate(
            input_ids=padded_ids, attention_mask=padded_ids.ne(1), max_new_tokens=count,
        )[0, 1:].tolist()
        forced_reference = reference.generate(**source, max_new_tokens=1)[0, 1:].tolist()
    assert padded_reference == reference_ids and forced_reference == [2]
    for label, actual, expected_ids in zip(
        ("sdk-text", "sdk-padded-ids", "sdk-forced-eos"),
        sdk,
        (reference_ids, padded_reference, forced_reference),
        strict=True,
    ):
        _check_translation(tmp_path, label, actual, {
            "text": tokenizer.decode(expected_ids, skip_special_tokens=True),
            "token_ids": expected_ids,
        })
