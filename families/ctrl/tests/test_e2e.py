# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native CTRL continuation against Transformers offline.

An fp32 bundle must generate exactly the greedy token IDs and text of the FP32 Transformers
model. A case with ``logit_margin`` (16-bit and quantized bundles, whose rounding can flip a
near tie) instead requires every generated token to be within that margin of the FP32
model's largest logit given the same prefix, and, with ``min_equal_tokens``, at least that
many generated tokens equal to the FP32 greedy tokens at the same position.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = "ctrl"
_TASK = "text_continuation"
_MANIFESTS = [
    json.loads(path.read_bytes()) for path in sorted((_TEST_DIR / "manifests").glob("*.json"))
]
_CASES = {
    case["name"]: (manifest, case) for manifest in _MANIFESTS for case in manifest["testcases"]
}


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and testcases by --e2e-testcase."""
    models = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    return models, _csv_values(config.getoption("--e2e-testcase", default=[]) or [])


def _collected_cases(items) -> set[str]:
    """The ``case_name`` parameter of every ``test_*e2e`` item collected in this session."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and (
            "case_name" in parameters
        ):
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        # Testcases narrow the selection. A selection that shares no case with what
        # --e2e-model selects in this family, or, without --e2e-model, with the E2E cases
        # collected in this session, is wrong and must not pass by running none.
        selected = {
            name for name, (other, _) in _CASES.items() if {_FAMILY, other["name"], name} & models
        }
        if models and not selected & testcases:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {_FAMILY} "
                f"cases: {sorted(selected)}"
            )
        if not models and not testcases & collected:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session"
            )
        pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="session")
def _torch():
    import torch

    assert torch.cuda.is_available(), "selected E2E requires CUDA"
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    # The float32 reference must be true float32 (NGC images default matmuls to TF32).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield torch
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def _environment() -> tuple[Path, Path, Path]:
    binary = Path(os.environ.get("TRTMC_BINARY", ""))
    runtime_root = Path(os.environ.get("TRTMC_RUNTIME_ROOT", ""))
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", ""))
    assert binary.is_file() and os.access(binary, os.X_OK), "selected E2E requires TRTMC_BINARY"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), "requires TRTMC_RUNTIME_ROOT"
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), runtime_root
    assert build_dir.is_dir(), "the SDK callers require TRTMC_NATIVE_BUILD_DIR"
    return binary, runtime_root, build_dir


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The pre-merge runs offline with a cache holding just the snapshot's files; a lookup
    # that may reach the Hub (for example to list the revision's files) fails there.
    hf_id, revision = manifest["hf_id"], manifest["hf_revision"]
    try:
        path = Path(snapshot_download(repo_id=hf_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError as error:
        raise AssertionError(
            f"{hf_id} at {revision} is not in the Hugging Face cache; download it first "
            f"(hf download {hf_id} --revision {revision})"
        ) from error
    assert (path / "config.json").is_file(), path
    return path


@pytest.fixture(scope="session")
def _bundles(tmp_path_factory):
    """One bundle per manifest and session: the cases of a manifest share its build inputs."""
    return {"root": tmp_path_factory.mktemp("bundles")}


def _bundle(bundles: dict, manifest: dict, model_dir: Path) -> Path:
    if manifest["name"] in bundles:
        return bundles[manifest["name"]]
    bundle = bundles["root"] / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=_FAMILY,
            task=_TASK,
            precision=manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0, bundle
    bundles[manifest["name"]] = bundle
    return bundle


def _cli(binary: Path, runtime_root: Path, bundle: Path, inputs: list[str], controls: dict):
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime_root), *inputs]
    for name, value in controls.items():
        command += [f"--{name.replace('_', '-')}", str(value)]
    record_evidence(
        "commands", {"argv": [arg if len(arg) < 400 else arg[:400] + "..." for arg in command]}
    )
    return subprocess.run(command, capture_output=True, text=True, timeout=1800)


def _run_native(binary: Path, runtime_root: Path, bundle: Path, inputs: list[str], controls: dict):
    completed = _cli(binary, runtime_root, bundle, inputs, controls)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout)
    return payload


def _sdk(build_dir: Path, runtime_root: Path, bundle: Path, mode: str, source: str, controls: dict):
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), environment.get("LD_LIBRARY_PATH", "")) if value
    )
    outputs = []
    for language in ("c", "cpp"):
        executable = build_dir / f"test_{_FAMILY}_sdk_{language}"
        assert executable.is_file(), f"missing family SDK caller: {executable}"
        completed = subprocess.run(
            [str(executable), str(bundle), str(runtime_root), mode, source]
            + [f"{name}={value}" for name, value in controls.items()],
            capture_output=True,
            text=True,
            timeout=1800,
            env=environment,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        output = json.loads(completed.stdout)
        record_evidence(f"sdk_{language}_{mode}", output)
        outputs.append((f"{language}_{mode}", output))
    return outputs


def _reference(model, prompt_ids, count, torch):
    # Full-prefix forwards independently check the native cache's prefill/decode boundary.
    sequence = list(prompt_ids)
    continuation = []
    with torch.inference_mode():
        for _ in range(count):
            logits = model(
                torch.tensor([sequence], device="cuda"),
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, -1]
            assert logits.shape == (model.config.vocab_size,) and torch.isfinite(logits).all()
            token = logits.argmax().item()
            sequence.append(token)
            continuation.append(token)
    return continuation


def _margins(model, prompt_ids, token_ids, torch):
    """Per generated token: the FP32 model's largest logit minus the logit of that token."""
    with torch.inference_mode():
        logits = model(
            torch.tensor([list(prompt_ids) + list(token_ids)], device="cuda"), use_cache=False
        ).logits[0, len(prompt_ids) - 1 : -1]
    chosen = logits.gather(1, torch.tensor(token_ids, device="cuda")[:, None])[:, 0]
    return (logits.max(-1).values - chosen).tolist()


@pytest.fixture(scope="session")
def _reference_models():
    return {}


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name, request, tmp_path, _bundles, _reference_models):
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    torch = request.getfixturevalue("_torch")
    from transformers import CTRLLMHeadModel, CTRLTokenizer

    binary, runtime_root, build_dir = _environment()
    model_dir = _checkpoint(manifest)
    tokenizer = CTRLTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    assert prompt_ids[0] == tokenizer.control_codes[prompt.split()[0]]
    controls = {"temperature": 0, "max_new_tokens": case["max_new_tokens"]}

    if case["input"] == "text":
        native_inputs = ["--prompt", prompt]
        display_prompt, source_file = prompt, prompt_file
    else:
        count = manifest["max_sequence_length"] - case["max_new_tokens"] + 1
        assert len(prompt_ids) >= count
        prompt_ids = prompt_ids[:count]
        token_json = tmp_path / "prompt-token-ids.json"
        token_json.write_text(json.dumps(prompt_ids), encoding="utf-8")
        native_inputs = ["--token-ids", token_json.read_text(encoding="utf-8")]
        display_prompt, source_file = tokenizer.decode(prompt_ids), token_json

    token_file = tmp_path / "prefix.i32"
    token_file.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
    record_evidence(
        "inputs",
        {
            "prompt": display_prompt,
            "prompt_token_ids": prompt_ids,
            "source_file": source_file,
            "sdk_token_file": token_file,
            **controls,
        },
    )

    with evidence_stage("build"):
        bundle = _bundle(_bundles, manifest, model_dir)
    with evidence_stage("native"):
        native = _run_native(binary, runtime_root, bundle, native_inputs, controls)
        record_evidence("native", native)
        outputs = _sdk(build_dir, runtime_root, bundle, "tokens", str(token_file), controls)
        if case["input"] == "text":
            outputs += _sdk(build_dir, runtime_root, bundle, "text", prompt, controls)

    with evidence_stage("reference"):
        if model_dir not in _reference_models:
            _reference_models[model_dir] = (
                CTRLLMHeadModel.from_pretrained(
                    model_dir, local_files_only=True, use_safetensors=False, dtype=torch.float32
                )
                .to("cuda")
                .eval()
            )
        reference_ids = _reference(
            _reference_models[model_dir], prompt_ids, case["max_new_tokens"], torch
        )
        reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )

    native_ids = native["token_ids"]
    native_text = native["text"]
    native_file = tmp_path / "native.json"
    reference_file = tmp_path / "reference.json"
    native_file.write_text(
        json.dumps({"token_ids": native_ids, "text": native_text}), encoding="utf-8"
    )
    reference_file.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}), encoding="utf-8"
    )
    margin = case.get("logit_margin")
    if margin is None:
        checks = [
            ("token_ids", "Greedy token IDs match Transformers", native_ids == reference_ids),
            ("decoded_text", "Decoded text matches Transformers", native_text == reference_text),
        ]
        expected_ids, expected_text = reference_ids, reference_text
    else:
        gaps = _margins(_reference_models[model_dir], prompt_ids, native_ids, torch)
        same = sum(a == b for a, b in zip(native_ids, reference_ids))
        print(
            f"CTRL logit margin: largest gap {max(gaps):.4g} (bound {margin}), "
            f"{same}/{len(gaps)} tokens equal to the FP32 greedy tokens"
        )
        record_evidence("logit_margin", {"gaps": gaps, "bound": margin, "equal_tokens": same})
        checks = [
            ("logit_margin", "Every token is within the logit margin", max(gaps) <= margin),
            (
                "equal_tokens",
                "Enough tokens equal the FP32 greedy tokens",
                same >= case.get("min_equal_tokens", 0),
            ),
            (
                "decoded_text",
                "Decoded text matches the Transformers tokenizer",
                native_text == tokenizer.decode(native_ids, skip_special_tokens=True),
            ),
        ]
        expected_ids, expected_text = native_ids, native_text
    checks.extend(
        (
            f"sdk_{name}",
            f"{name} SDK token IDs and text match the native run",
            out["token_ids"] == expected_ids and out["text"] == expected_text,
        )
        for name, out in outputs
    )
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": int(passed),
                    "operator": "==",
                    "expected": 1,
                    "passed": passed,
                }
                for name, label, passed in checks
            ],
        },
    )
    with evidence_stage("compare"):
        assert len(native_ids) == case["max_new_tokens"]
        assert all(passed for _, _, passed in checks), [name for name, _, ok in checks if not ok]
