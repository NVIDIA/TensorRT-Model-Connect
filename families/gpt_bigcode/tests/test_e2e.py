# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned-checkpoint continuations through the CLI and public C and C++ SDKs.

The float32 bundle must generate exactly the greedy token IDs of the float32
transformers model. A case with ``logit_margin`` (fp16 and quantized bundles, whose
rounding can flip a near tie) instead requires every generated token to be within that
margin of the float32 model's largest logit given the same prefix, and the SDK callers
to return the command line's tokens.
"""

from __future__ import annotations

import gc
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
_FAMILY = _TEST_DIR.parent.name
_TASK = "text_continuation"
_MANIFEST = json.loads(
    (_TEST_DIR / "manifests" / "tiny-starcoder-py.json").read_text(encoding="utf-8")
)
_MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((_TEST_DIR / "manifests").glob("*.json"))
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
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
            quantization=manifest.get("quantization"),
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0, bundle
    bundles[manifest["name"]] = bundle
    return bundle


@pytest.fixture(scope="session")
def _reference_models():
    """transformers float32 models by checkpoint, loaded once per session."""
    models: dict[Path, object] = {}
    yield models
    models.clear()
    gc.collect()


def _reference_model(models: dict, model_dir: Path, torch):
    if model_dir not in models:
        from transformers import AutoModelForCausalLM

        models[model_dir] = (
            AutoModelForCausalLM.from_pretrained(
                model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
            )
            .to("cuda")
            .eval()
        )
    return models[model_dir]


def _sdk(
    build_dir: Path,
    runtime_root: Path,
    bundle: Path,
    mode: str,
    source: str,
    controls: dict,
    followup_file: Path | None = None,
):
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), environment.get("LD_LIBRARY_PATH", "")) if value
    )
    outputs = {}
    for language in ("c", "cpp"):
        executable = build_dir / f"test_{_FAMILY}_sdk_{language}"
        assert executable.is_file(), f"missing family SDK caller: {executable}"
        argv = [str(executable), str(bundle), str(runtime_root), mode, source]
        repeat = language == "cpp" and followup_file is not None
        if repeat:
            argv += ["--second-token-file", str(followup_file)]
        completed = subprocess.run(
            argv + [f"{name}={value}" for name, value in controls.items()],
            capture_output=True,
            text=True,
            timeout=1800,
            env=environment,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        results = [json.loads(line) for line in completed.stdout.rstrip("\n").split("\n")]
        assert len(results) == (2 if repeat else 1)
        output = results[0]
        if repeat:
            outputs["sdk_cpp_followup"] = results[1]
            record_evidence("sdk_cpp_followup", results[1])
        label = f"sdk_{language}_{mode}"
        record_evidence(label, output)
        outputs[label] = output
    return outputs


def _prefix(case, manifest, tokenizer, tmp_path):
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if case["input"] == "text":
        return prompt, ids, ["--prompt", prompt], prompt_path
    # Full-cache requests reach the profile maximum, while the short token case
    # starts one token before the first 32-row decode boundary.
    count = case.get("prefix_tokens", manifest["max_sequence_length"] - case["max_new_tokens"] + 1)
    filler = tokenizer.encode(case["filler"], add_special_tokens=False).ids
    assert filler and 0 < len(ids) < count
    padding = count - len(ids)
    ids = (filler * ((padding + len(filler) - 1) // len(filler)))[:padding] + ids
    return (
        tokenizer.decode(ids, skip_special_tokens=False),
        ids,
        ["--token-ids", json.dumps(ids)],
        None,
    )


def _tokenizer_parity(build_dir, tokenizer_path, tokenizer, prompt, prompt_ids) -> None:
    # FIM markers, apostrophes, non-ASCII digits, and Unicode whitespace all
    # exercise distinct pre-tokenizer boundaries.
    texts = [
        prompt,
        "we're WE'RE\u0085don't\x0b  can't\r\n",
        "def f(x12):\n    return x٣² + Ⅳ",
        "<fim_prefix>def f():\n<fim_suffix>\n<fim_middle>",
        "résumé 你好 😇 𐐷 \U00040000",
    ]
    ids = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    assert ids[0] == prompt_ids
    # An incomplete UTF-8 lead byte and a stray continuation byte test native
    # replacement during decoding. Select IDs on the checkpoint byte alphabet.
    malformed = [tokenizer.token_to_id(unit) for unit in ("Ã", "A", "Ģ")]
    assert all(token_id is not None for token_id in malformed)
    decode_inputs = ids + [malformed]
    requests = [{"encode": text} for text in texts] + [
        {"decode": sequence} for sequence in decode_inputs
    ]
    probe = build_dir / f"test_{_FAMILY}_text_runtime"
    completed = subprocess.run(
        [str(probe), str(tokenizer_path)],
        input="".join(json.dumps(row) + "\n" for row in requests),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    native = [json.loads(row) for row in completed.stdout.rstrip("\n").split("\n")]
    reference = [{"ids": sequence} for sequence in ids] + [
        {"text": tokenizer.decode(sequence, skip_special_tokens=True)} for sequence in decode_inputs
    ]
    assert native == reference


def _record_output(tmp_path, label, actual, reference, reference_file) -> None:
    actual_file = tmp_path / f"{label}.json"
    actual_file.write_text(json.dumps(actual, ensure_ascii=False), encoding="utf-8")
    scope = "independent_reference"
    actual_ids, reference_ids = actual["token_ids"], reference["token_ids"]
    matching = sum(left == right for left, right in zip(actual_ids, reference_ids))
    values = [
        ("token_count", len(actual_ids), len(reference_ids)),
        ("matching_token_ids", matching, len(reference_ids)),
        ("decoded_text_equal", int(actual["text"] == reference["text"]), 1),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": scope,
            "enforced": True,
            "native": actual_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": scope,
                    "actual": value,
                    "operator": "==",
                    "expected": expected,
                    "passed": value == expected,
                }
                for name, value, expected in values
            ],
        },
    )
    assert actual_ids == reference_ids
    assert actual["text"] == reference["text"]


def _greedy_gaps(model, torch, prompt_ids, native_ids) -> list[float]:
    """Per generated token: the float32 reference's largest logit minus that token's logit."""
    # The last generated token is never fed back, so a full-cache case still fits.
    with torch.inference_mode():
        sequence = torch.tensor([prompt_ids + native_ids[:-1]], device="cuda")
        logits = model(sequence).logits[0, len(prompt_ids) - 1 :].float()
    chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
    return (logits.max(dim=1).values - chosen).tolist()


def _check_near_greedy(tmp_path, label, output, gaps, margin) -> None:
    output_file = tmp_path / f"{label}.json"
    output_file.write_text(json.dumps({**output, "logit_gaps": gaps}), encoding="utf-8")
    worst = max(gaps)
    print(f"{label}: largest greedy logit gap {worst:.4g} (bound {margin})")
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": output_file,
            "reference": output_file,
            "checks": [
                {
                    "name": "greedy_logit_gap",
                    "label": "Largest gap between the reference's top logit and the generated token's",
                    "scope": "independent_reference",
                    "actual": worst,
                    "operator": "<=",
                    "expected": margin,
                    "passed": worst <= margin,
                }
            ],
        },
    )
    assert worst <= margin, (label, gaps)


def _transformers_result(model, torch, tokenizer, prompt_ids, max_new_tokens) -> dict:
    with torch.inference_mode():
        prefix = torch.tensor([prompt_ids], device="cuda")
        generated = model.generate(
            prefix,
            attention_mask=torch.ones_like(prefix),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=0,
        )
    ids = generated[0, prefix.size(1) :].tolist()
    return {"token_ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True)}


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path, _bundles, _reference_models) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    torch = request.getfixturevalue("_torch")
    from tokenizers import Tokenizer

    binary, runtime_root, build_dir = _environment()
    model_dir = _checkpoint(manifest)
    tokenizer_path = model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_str(tokenizer_path.read_text(encoding="utf-8"))
    prompt, prompt_ids, argv, prompt_path = _prefix(case, manifest, tokenizer, tmp_path)
    token_file = tmp_path / "prefix.i32"
    token_file.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_token_ids": prompt_ids,
            "input_file": prompt_path or token_file,
            "sdk_token_file": token_file,
        },
    )
    followup = case.get("followup_prompt")
    followup_file = None
    if followup is not None:
        followup_ids = tokenizer.encode(followup, add_special_tokens=False).ids
        followup_file = tmp_path / "followup.i32"
        followup_file.write_bytes(struct.pack(f"<{len(followup_ids)}i", *followup_ids))
        record_evidence(
            "followup_inputs",
            {
                "prompt": followup,
                "prompt_token_ids": followup_ids,
                "input_file": followup_file,
            },
        )
    with evidence_stage("build"):
        bundle = _bundle(_bundles, manifest, model_dir)

    controls = {"max_new_tokens": case["max_new_tokens"]}
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *argv,
        "--max-new-tokens",
        str(controls["max_new_tokens"]),
    ]
    with evidence_stage("native"):
        native_run = subprocess.run(command, capture_output=True, text=True, timeout=300)
        assert native_run.returncode == 0, native_run.stderr
        native = json.loads(native_run.stdout)
        sdk_outputs = _sdk(
            build_dir, runtime_root, bundle, "tokens", str(token_file), controls, followup_file
        )
        if case["input"] == "text":
            sdk_outputs.update(_sdk(build_dir, runtime_root, bundle, "text", prompt, controls))
            _tokenizer_parity(build_dir, tokenizer_path, tokenizer, prompt, prompt_ids)
    native_ids, native_text = native["token_ids"], native["text"]
    record_evidence("native", {"token_ids": native_ids, "text": native_text})

    margin = case.get("logit_margin")
    if margin is not None:
        with evidence_stage("reference"):
            reference_model = _reference_model(_reference_models, model_dir, torch)
            gaps = _greedy_gaps(reference_model, torch, prompt_ids, native_ids)
            if followup_file is not None:
                followup_output = sdk_outputs.pop("sdk_cpp_followup")
                followup_gaps = _greedy_gaps(
                    reference_model, torch, followup_ids, followup_output["token_ids"]
                )
        with evidence_stage("compare"):
            # The bundle is deterministic: every caller returns the command line's tokens.
            for label, output in sdk_outputs.items():
                assert output["token_ids"] == native_ids and output["text"] == native_text, label
            _check_near_greedy(tmp_path, "cli", native, gaps, margin)
            if followup_file is not None:
                _check_near_greedy(
                    tmp_path,
                    "cpp_same_model_second_request",
                    followup_output,
                    followup_gaps,
                    margin,
                )
            assert native_text.strip(), "the case must produce a visible code continuation"
            assert len(native_ids) == controls["max_new_tokens"] or case["input"] == "text"
        return
    with evidence_stage("reference"):
        reference_model = _reference_model(_reference_models, model_dir, torch)
        reference_result = _transformers_result(
            reference_model, torch, tokenizer, prompt_ids, controls["max_new_tokens"]
        )
        if followup_file is not None:
            followup_reference = _transformers_result(
                reference_model, torch, tokenizer, followup_ids, controls["max_new_tokens"]
            )
    record_evidence(
        "reference",
        {
            "reference_ids": reference_result["token_ids"],
            "reference_text": reference_result["text"],
        },
    )

    reference_file = tmp_path / "reference.json"
    reference_file.write_text(json.dumps(reference_result, ensure_ascii=False), encoding="utf-8")
    with evidence_stage("compare"):
        if followup_file is not None:
            followup_reference_file = tmp_path / "followup_reference.json"
            followup_reference_file.write_text(json.dumps(followup_reference), encoding="utf-8")
            _record_output(
                tmp_path,
                "cpp_same_model_second_request",
                sdk_outputs.pop("sdk_cpp_followup"),
                followup_reference,
                followup_reference_file,
            )
        for label, output in {"cli": native, **sdk_outputs}.items():
            _record_output(tmp_path, label, output, reference_result, reference_file)
        assert native_text.strip(), "the case must produce a visible code continuation"
        if case["input"] == "token_ids":
            assert len(native_ids) == controls["max_new_tokens"], (
                "the case must exercise its full decode span"
            )


def test_cases_cover_the_contract() -> None:
    assert _MANIFEST["tensor_parallel_size"] == 1 and _MANIFEST["precision"] == "fp32"
    cases = _MANIFEST["testcases"]
    assert len(cases) == 4
    assert any(case.get("prefix_tokens") == 31 for case in cases)
    assert any(case.get("followup_prompt") for case in cases)
    assert any(case["max_new_tokens"] == 1 for case in cases)
    assert {case["input"] for case in cases} == {"text", "token_ids"}
    assert all(case["premerge"] is True for _, case in _CASES.values())
    # Exact tokens for the float32 bundle; a logit margin for every other precision.
    for manifest, case in _CASES.values():
        assert ("logit_margin" in case) == (manifest["precision"] != "fp32"), case["name"]
