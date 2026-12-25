# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline parity through the public text continuation task.

The BF16 bundle must reproduce the Transformers BF16 greedy tokens exactly. A quantized
bundle (``quantization`` in its manifest) must give the expected answer; Transformers BF16,
forced through the native tokens, must rank each of them within
``near_tie_logit_tolerance`` of its top logit; and the bundle's engine, teacher-forced along
a Transformers greedy continuation, must stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``).
"""

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence


_DIR = Path(__file__).resolve().parent
_MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((_DIR / "manifests").glob("*.json"))
]
_CASES = {
    case["name"]: (manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]
}
_FAMILY = "olmo_hybrid"


@pytest.fixture(scope="module")
def _bundles(tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect.build import BuildRequest, build

    built = {}

    def bundle(manifest: dict) -> tuple[Path, Path]:
        if manifest["name"] not in built:
            assert manifest["tensor_parallel_size"] == 1
            model_dir = Path(
                snapshot_download(
                    repo_id=manifest["hf_id"],
                    revision=manifest["hf_revision"],
                    local_files_only=True,
                )
            )
            path = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=model_dir,
                    output_path=path,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                )
            )
            assert path.is_file() and path.stat().st_size
            built[manifest["name"]] = path, model_dir
        return built[manifest["name"]]

    return bundle


def _reference_interpreter(manifest: dict) -> Path:
    if manifest["reference_environment"] != "isolated":
        raise ValueError("Olmo Hybrid E2E requires an isolated reference environment")
    return prepared_python(_DIR.parents[2], manifest["family"], dict(os.environ))


def _reference(interpreter: Path, model_dir: Path, prompt: Path, maximum: int, extra=()) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return _run_json(
        [
            str(interpreter),
            str(_DIR / "transformers_reference.py"),
            str(model_dir),
            str(prompt),
            str(maximum),
            *extra,
        ],
        env=env,
    )


def _run_json(command, *, env=None):
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _selected(config, manifest: dict, case_name: str) -> bool:
    def values(option):
        return {
            name.strip()
            for group in config.getoption(option, default=[]) or []
            for name in group.split(",")
        }

    cases = values("--e2e-testcase")
    models = values("--e2e-model")
    path = config.getoption("--e2e-models-file", default=None)
    if path:
        models |= {
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    if cases and case_name not in cases:
        return False
    if models:
        return bool({manifest["family"], manifest["name"], case_name} & models)
    return bool(cases) or os.environ.get("TRTMC_E2E") == "1"


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle: Path, teacher: dict, expected_log_probs: np.ndarray) -> float:
    """Mean KL(Transformers BF16 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: profile 0 prefills the prompt in
    chunks, profile 1 decodes one row; the KV cache is updated in place and the convolution
    and recurrent states are copied back after each step.
    """
    import tensorrt as trt
    import torch

    from families.olmo_hybrid.native_kernels import ensure_gdn_kernels

    ensure_gdn_kernels()
    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    assert engine is not None
    stream = torch.cuda.Stream()
    contexts = []
    for profile in (0, 1):
        context = engine.create_execution_context()
        context.set_optimization_profile_async(profile, stream.cuda_stream)
        contexts.append(context)
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}
    buffers, copies = {}, []
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    for name in names:
        state = name.startswith("cache_") and name != "cache_write_idx"
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT and state:
            buffers[name] = torch.zeros(
                tuple(engine.get_tensor_shape(name)),
                dtype=dtypes[engine.get_tensor_dtype(name)],
                device="cuda",
            )
    for name in names:
        if name.startswith("cache_") and "_out_" in name:
            buffers[name] = buffers[name.replace("_out_", "_")]  # the KV cache is updated in place
        elif name.startswith("present_"):
            buffers[name] = torch.zeros_like(buffers[name.replace("present_", "cache_")])
            copies.append((buffers[name.replace("present_", "cache_")], buffers[name]))
    logits = torch.empty((1, config["vocab_size"]), dtype=torch.float32, device="cuda")
    position = 0

    def step(ids: list[int]):
        nonlocal position
        context = contexts[0 if len(ids) > 1 else 1]
        tensors = {
            **buffers,
            "token_id": torch.tensor(ids, dtype=torch.int32, device="cuda"),
            "cache_write_idx": torch.tensor([position], dtype=torch.int32, device="cuda"),
            "kv_len": torch.tensor([position + len(ids)], dtype=torch.int32, device="cuda"),
            "logits": logits,
        }
        context.set_input_shape("token_id", (len(ids),))
        for name, tensor in tensors.items():
            context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        with torch.cuda.stream(stream):
            for history, present in copies:
                history.copy_(present)
        stream.synchronize()
        position += len(ids)
        return torch.log_softmax(logits.reshape(-1), -1)

    prompt, tokens = teacher["prompt_ids"], teacher["tokens"]
    chunk = config["max_prefill_chunk"]
    for start in range(0, len(prompt), chunk):
        log_probs = [step(prompt[start : start + chunk])]
    for token in tokens[:-1]:
        log_probs.append(step([token]))
    actual = torch.stack(log_probs)
    expected = torch.from_numpy(expected_log_probs).cuda()[:, : actual.shape[1]]
    expected = torch.log_softmax(expected, -1)  # the engine covers the tokenizer's IDs only
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _record_comparison(tmp_path, native, reference, checks):
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "transformers.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    record_evidence(
        "reference_comparison",
        {
            "label": "Olmo Hybrid greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": actual,
                    "operator": operator,
                    "expected": expected,
                    "passed": actual == expected if operator == "==" else actual <= expected,
                }
                for name, label, scope, actual, operator, expected in checks
            ],
        },
    )


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    manifest, case = _CASES[case_name]
    if not _selected(request.config, manifest, case_name):
        pytest.skip("Olmo Hybrid real-checkpoint E2E case was not selected")
    quantized = manifest.get("quantization") not in (None, "none")
    reference_python = _reference_interpreter(manifest)
    maximum = case["max_new_tokens"]
    feed = tmp_path / case["prompt_file"]
    feed.write_bytes((_DIR / "data" / case["prompt_file"]).read_bytes().removesuffix(b"\n"))
    prompt = feed.read_bytes().decode("utf-8")
    record_evidence("inputs", {"prompt": prompt, "prompt_file": feed, "max_new_tokens": maximum})
    with evidence_stage("build"):
        bundle, model_dir = request.getfixturevalue("_bundles")(manifest)
    with evidence_stage("native"):
        native = _run_json(
            [
                os.environ["TRTMC_BINARY"],
                "run",
                str(bundle),
                "--runtime-root",
                os.environ["TRTMC_RUNTIME_ROOT"],
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(maximum),
                "--temperature",
                "0",
            ]
        )
    native_ids, native_text = native["token_ids"], native["text"]
    extra = []
    if quantized:
        teacher_prompt = tmp_path / "teacher_prompt.txt"
        teacher_prompt.write_bytes(case["teacher_forced_prompt"].encode("utf-8"))
        extra = [
            "--forced",
            ",".join(map(str, native_ids)),
            "--teacher-prompt-file",
            str(teacher_prompt),
            "--teacher-tokens",
            str(case["teacher_forced_tokens"]),
            "--teacher-out",
            str(tmp_path / "teacher_log_probs.npy"),
        ]
    with evidence_stage("reference"):
        reference = _reference(reference_python, model_dir, feed, maximum, extra)
    reference_ids, reference_text = reference["token_ids"], reference["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    answer = int(native_text.strip() == case["expected"])
    scope = "independent_reference"
    if quantized:
        thresholds = json.loads((_DIR / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        gaps = reference["gaps"]
        largest_gap = max(gaps) if gaps else float("inf")
        with evidence_stage("compare"):
            kl = _engine_kl(
                bundle, reference["teacher_forced"], np.load(tmp_path / "teacher_log_probs.npy")
            )
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        checks = (
            ("expected_answer", "Continuation answers the prompt", "contract", answer, "==", 1),
            (
                "largest_gap",
                "Largest BF16 logit gap of a native token",
                scope,
                largest_gap,
                "<=",
                thresholds["near_tie_logit_tolerance"],
            ),
            (
                "teacher_forced_kl",
                "Engine KL to BF16 on a teacher-forced continuation",
                scope,
                kl,
                "<=",
                thresholds["teacher_forced_kl_mean"],
            ),
        )
    else:
        checks = (
            (
                "token_ids",
                "Greedy token IDs equal Transformers",
                scope,
                int(native_ids == reference_ids),
                "==",
                1,
            ),
            (
                "decoded_text",
                "Decoded text equals Transformers",
                scope,
                int(native_text == reference_text),
                "==",
                1,
            ),
            ("expected_answer", "Continuation answers the prompt", "contract", answer, "==", 1),
        )
    _record_comparison(
        tmp_path,
        {"text": native_text, "token_ids": native_ids},
        {"text": reference_text, "token_ids": reference_ids},
        checks,
    )
    if quantized:
        assert gaps and largest_gap <= thresholds["near_tie_logit_tolerance"], {"gaps": gaps}
        assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
    else:
        assert native_ids == reference_ids
        assert native_text == reference_text
    assert answer, {"native": native_text, "expected": case["expected"]}
