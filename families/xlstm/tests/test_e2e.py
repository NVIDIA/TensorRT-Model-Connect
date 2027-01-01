# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare TextContinuation with the FP32 Transformers native recurrence.

FP32 manifests must reproduce the reference greedy tokens and text exactly. A manifest
with ``thresholds`` (bf16 and FP8 builds) instead bounds (1) the FP32 model's logit gap
between its own best token and each native token, teacher-forced along the native tokens
(``max_logit_margin``), and (2) the mean KL from FP32 Transformers to the bundle's engine,
teacher-forced along the prefix and the reference tokens (``max_engine_kl``).
"""

import json
import os
from pathlib import Path
import re
import struct
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint; every manifest uses the same one.
_MANIFEST = _MANIFESTS["nx-ai-xlstm-7b"]
_CASES = {
    case["name"]: (manifest, case)
    for manifest in _MANIFESTS.values()
    for case in manifest["testcases"]
}


def _csv(values):
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _require_selected(case_name, request):
    models = _csv(request.config.getoption("--e2e-model") or [])
    models_file = request.config.getoption("--e2e-models-file")
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models.update(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _csv(request.config.getoption("--e2e-testcase") or [])
    if not (models or testcases or os.environ.get("TRTMC_E2E") == "1"):
        pytest.skip("select an xLSTM E2E case or set TRTMC_E2E=1")
    if not models or "xlstm" in models:
        applicable = set(_CASES)
    else:
        applicable = {
            name for name, (manifest, _) in _CASES.items() if {name, manifest["name"]} & models
        }
    if models and not applicable:
        pytest.skip("xLSTM was not selected")
    if testcases:
        if models and not applicable & testcases:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no selected xLSTM case")
        if not models:
            collected = {
                item.callspec.params.get("case_name")
                for item in request.session.items
                if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
                and hasattr(item, "callspec")
            }
            if not testcases & collected:
                pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no collected E2E case")
        applicable &= testcases
    if case_name not in applicable:
        pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="session")
def _checkpoint():
    from huggingface_hub import snapshot_download

    assert all(
        (manifest["hf_id"], manifest["hf_revision"])
        == (_MANIFEST["hf_id"], _MANIFEST["hf_revision"])
        for manifest in _MANIFESTS.values()
    )
    return Path(
        snapshot_download(
            _MANIFEST["hf_id"],
            revision=_MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def _bundles(_checkpoint, tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            path = tmp_path_factory.mktemp("xlstm-bundle") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=_checkpoint,
                    output_path=path,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            assert path.is_file()
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return get


def _native(bundle, prompt_file, count, *, token_ids=False):
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and (runtime / "libtrtmc_model_xlstm.so").is_file()
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--token-ids" if token_ids else "--prompt",
        prompt_file.read_text(encoding="utf-8"),
        "--set",
        f"max_new_tokens={count}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-6000:]
    return json.loads(result.stdout)


def _reference_model(checkpoint):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        checkpoint,
        local_files_only=True,
        chunkwise_kernel="chunkwise--native_autograd",
        sequence_kernel="native_sequence__native",
        step_kernel="native",
        autocast_kernel_dtype="float32",
        inference_state_dtype="float32",
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            config=config,
            dtype=torch.float32,
            local_files_only=True,
        )
        .eval()
        .to("cuda")
    )
    return model, config


def _reference(model, config, prompt_ids, count):
    import torch

    continuation = []
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            # The first reference call processes the whole prefix. Later calls
            # exercise the upstream one-token cache contract independently.
            token = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
            cache = None
            for _ in range(count):
                result = model(input_ids=token, cache_params=cache, use_cache=True)
                cache = result.cache_params
                logits = result.logits[0, -1]
                assert logits.shape == (config.vocab_size,) and torch.isfinite(logits).all()
                chosen = logits.argmax().item()
                continuation.append(chosen)
                if chosen == config.eos_token_id:
                    break
                token = torch.tensor([[chosen]], dtype=torch.long, device="cuda")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return continuation


def _forced_logits(model, ids):
    """FP32 Transformers logits at every position of ``ids`` (one full-sequence pass)."""
    import torch

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            token = torch.tensor([ids], dtype=torch.long, device="cuda")
            return model(input_ids=token).logits[0].float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, ids):
    """The bundle engine's logits after each token of ``ids``, from a zero state."""
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    token = torch.zeros((1,), dtype=torch.int32, device="cuda")
    logits = torch.empty((1, config["vocab"]), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("token_id", token.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    heads, query, value = config["heads"], config["query_head"], config["value_head"]
    shapes = {"c": (heads, query, value), "n": (heads, query, 1), "m": (heads, 1, 1)}
    banks = [
        (
            f"{kind}_{layer}",
            f"present_{kind}_{layer}",
            [torch.zeros(shape, device="cuda") for _ in range(2)],
        )
        for layer in range(config["layers"])
        for kind, shape in shapes.items()
    ]
    rows = []
    for step, value_id in enumerate(ids):
        token.fill_(value_id)
        for name, present, pair in banks:
            assert context.set_tensor_address(name, pair[step % 2].data_ptr())
            assert context.set_tensor_address(present, pair[1 - step % 2].data_ptr())
        torch.cuda.synchronize()
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        rows.append(logits[0].clone())
    return torch.stack(rows)


def _bounds(model, bundle, prompt_ids, native, reference, thresholds):
    """Logit gap of the native tokens and engine KL, against FP32 Transformers."""
    import torch

    native_ids, reference_ids = native["token_ids"], reference["token_ids"]
    start = len(prompt_ids) - 1
    logits = _forced_logits(model, prompt_ids + native_ids[:-1])[start:]
    chosen = torch.tensor(native_ids, device=logits.device)
    gaps = logits.max(-1).values - logits.gather(1, chosen[:, None])[:, 0]
    sequence = prompt_ids + reference_ids[:-1]
    expected = torch.log_softmax(_forced_logits(model, sequence)[start:], -1)
    actual = _engine_logits(bundle, sequence)[start:]
    finite = bool(torch.isfinite(actual).all())
    actual = torch.log_softmax(actual.float(), -1)
    divergence = float((expected.exp() * (expected - actual)).sum(-1).mean())
    largest_gap = float(gaps.max())
    print(f"xLSTM gap {largest_gap:.4g}, engine KL {divergence:.4g}")
    return [
        ("finite", "Engine logits are finite", int(finite), "==", 1, finite),
        (
            "logit_gap",
            "FP32 logit gap of the native tokens",
            largest_gap,
            "<=",
            thresholds["max_logit_margin"],
            largest_gap <= thresholds["max_logit_margin"],
        ),
        (
            "engine_kl",
            "Mean KL from FP32 Transformers to the engine",
            divergence,
            "<=",
            thresholds["max_engine_kl"],
            divergence <= thresholds["max_engine_kl"],
        ),
    ]


def _record_comparison(tmp_path, case_name, native, reference, raw, bounds=None):
    artifacts = []
    for label, payload in (("native", native), ("reference", reference)):
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps({"text": payload["text"], "token_ids": payload["token_ids"]}),
            encoding="utf-8",
        )
        artifacts.append(path)
    prefix_check = (
        "token_prefix",
        "Explicit prefix IDs match text-prefix continuation",
        (raw["token_ids"], raw["text"]) == (native["token_ids"], native["text"]),
    )
    if bounds is None:
        checks = [
            (
                "tokens",
                "Greedy token IDs match Transformers",
                native["token_ids"] == reference["token_ids"],
            ),
            (
                "text",
                "Continuation text matches Transformers",
                native["text"] == reference["text"],
            ),
            prefix_check,
        ]
        bounds = [(key, label, int(passed), "==", 1, passed) for key, label, passed in checks]
    else:
        key, label, passed = prefix_check
        bounds = [(key, label, int(passed), "==", 1, passed), *bounds]
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            "native": artifacts[0],
            "reference": artifacts[1],
            "checks": [
                {
                    "name": key,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": operator,
                    "expected": expected,
                    "passed": passed,
                }
                for key, label, actual, operator, expected, passed in bounds
            ],
        },
    )
    for _, label, actual, _, expected, passed in bounds:
        assert passed, f"{label}: {actual} vs {expected}"


@pytest.fixture(scope="session")
def _reference_pair(_checkpoint):
    return _reference_model(_checkpoint)


@covers_variant(precision="fp32")
@covers_variant(precision="bf16")
@covers_variant(precision="bf16", quantization="fp8")
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    from transformers import AutoTokenizer

    manifest, case = _CASES[case_name]
    checkpoint = request.getfixturevalue("_checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if config["force_bos_token_insert"]:
        prompt_ids.insert(0, config["bos_token_id"])
    prefix_file = tmp_path / "prefix.json"
    prefix_file.write_text(json.dumps(prompt_ids), encoding="utf-8")
    count = case["max_new_tokens"]
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "source_file": prompt_file,
            "token_ids": prompt_ids,
            "token_prefix_file": prefix_file,
            "max_new_tokens": count,
        },
    )
    record_evidence(
        "checkpoint", {"hf_id": _MANIFEST["hf_id"], "hf_revision": _MANIFEST["hf_revision"]}
    )
    with evidence_stage("build"):
        bundle = request.getfixturevalue("_bundles")(manifest)
    with evidence_stage("native"):
        native = _native(bundle, prompt_file, count)
        record_evidence("native", native)
        raw = _native(bundle, prefix_file, count, token_ids=True)
    with evidence_stage("reference"):
        model, model_config = request.getfixturevalue("_reference_pair")
        ids = _reference(model, model_config, prompt_ids, count)
        reference = {
            "token_ids": ids,
            "text": tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        }
        record_evidence("reference", reference)
    with evidence_stage("compare"):
        thresholds = manifest.get("thresholds")
        bounds = None
        if thresholds is not None:
            # A bf16 or FP8 build may pick another token where the FP32 model is nearly
            # tied; bound how far each native token is from the FP32 best one instead.
            bounds = _bounds(model, bundle, prompt_ids, native, reference, thresholds)
        _record_comparison(tmp_path, case_name, native, reference, raw, bounds)
