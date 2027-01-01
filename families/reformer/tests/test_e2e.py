# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint -> bundle -> native ``text_continuation`` -> transformers proof.

Oracles (one per case):

* ``token_exact``: the float32 bundle generates exactly the token IDs of greedy decoding
  with the float32 transformers ``ReformerModelWithLMHead`` (TF32 off on both sides), and
  its decoded text equals the byte-level decoding of those IDs.
* ``sampling_support``: seeded sampling repeats for the same seed, differs for another seed,
  and every sampled token is kept by transformers' temperature, top-k, and top-p processors
  on the float32 reference logits of the same prefix.
* ``teacher_forced`` (16-bit builds, whose greedy text may leave the float32 one after a near
  tie): the bundle's engine is fed the float32 transformers greedy tokens one step at a time,
  like the native runtime, and every step is scored against the float32 logits: the share of
  steps where the engine picks the float32 token (``teacher_forced_top1_min``) and the mean
  KL(float32 || engine) (``teacher_forced_kl_mean``). The native greedy tokens must be the
  engine's own argmax along the native continuation.
"""

from __future__ import annotations

import gc
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = _TEST_DIR.parent.name
_TASK = "text_continuation"
_ORACLES = ("token_exact", "sampling_support", "teacher_forced")
_PRECISIONS = ("fp16", "fp32")
_TEACHER_FORCED = ("teacher_forced_top1_min", "teacher_forced_kl_mean")
# The native runtime binds the active KV rows in buckets of this many rows (runtime/kv_cache.cpp).
_ACTIVE_ROW_BUCKET = 32
_INPUTS = ("text", "token_ids")
_SAMPLING = ("temperature", "top_k", "top_p", "seed")


def _encode_bytes(text: str) -> list[int]:
    return [byte + 2 for byte in text.encode("utf-8")]


def _decode_bytes(ids: list[int], eos_ids: set[int]) -> str:
    raw = bytes(token - 2 for token in ids if 2 <= token <= 257 and token not in eos_ids)
    return raw.decode("utf-8", errors="replace")


def _load_cases() -> dict[str, tuple[dict, dict]]:
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted((_TEST_DIR / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == _FAMILY and manifest["task"] == _TASK, path
        assert manifest["precision"] in _PRECISIONS, path
        assert manifest.get("quantization") in (None, "fp8"), path
        assert isinstance(manifest["max_sequence_length"], int), path
        assert manifest["tensor_parallel_size"] == 1, path
        assert manifest["bundle"] == f"{manifest['name']}.bundle", path
        assert isinstance(manifest["hf_id"], str) and isinstance(manifest["hf_revision"], str), path
        for case in manifest["testcases"]:
            assert case["oracle"] in _ORACLES and case["input"] in _INPUTS, case["name"]
            source = "prompt" if case["input"] == "text" else "filler"
            assert source in case and {"prompt", "filler"} - {source} - set(case), case["name"]
            sampling = case["oracle"] == "sampling_support"
            assert all((name in case) == sampling for name in _SAMPLING), case["name"]
            forced = case["oracle"] == "teacher_forced"
            assert all((name in case) == forced for name in _TEACHER_FORCED), case["name"]
            assert forced or manifest["precision"] == "fp32", case["name"]
            assert case["name"] not in cases, case["name"]
            cases[case["name"]] = (manifest, case)
    assert cases, f"{_FAMILY} has no E2E cases"
    return cases


_CASES = _load_cases()


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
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

    hf_id, revision = manifest["hf_id"], manifest["hf_revision"]
    try:
        path = Path(snapshot_download(repo_id=hf_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError as error:
        raise AssertionError(
            f"{hf_id} at {revision} is not in the Hugging Face cache; download it first "
            f"(hf download {hf_id} --revision {revision})"
        ) from error
    assert (path / "config.json").is_file() and (path / "pytorch_model.bin").is_file(), path
    return path


@pytest.fixture(scope="session")
def _bundles(tmp_path_factory):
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
            quantization=manifest.get("quantization"),
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0, bundle
    bundles[manifest["name"]] = bundle
    return bundle


@pytest.fixture(scope="session")
def _reference_models():
    models: dict[Path, object] = {}
    yield models
    models.clear()
    gc.collect()


def _reference_model(models: dict, model_dir: Path, torch):
    if model_dir not in models:
        from transformers import ReformerModelWithLMHead

        models[model_dir] = (
            ReformerModelWithLMHead.from_pretrained(
                model_dir, local_files_only=True, dtype=torch.float32
            )
            .to("cuda")
            .eval()
        )
    return models[model_dir]


def _prefix(case: dict, manifest: dict) -> tuple[list[str], list[int], str]:
    if case["input"] == "text":
        ids = _encode_bytes(case["prompt"])
        return ["--prompt", case["prompt"]], ids, case["prompt"]
    count = manifest["max_sequence_length"] - case["max_new_tokens"] + 1
    filler_ids = _encode_bytes(case["filler"])
    ids: list[int] = []
    while len(ids) < count:
        ids += filler_ids
    ids = ids[:count]
    return ["--token-ids", json.dumps(ids)], ids, _decode_bytes(ids, set())


def _cli(binary: Path, runtime_root: Path, bundle: Path, inputs: list[str], controls: dict):
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime_root), *inputs]
    for name, value in controls.items():
        command += [f"--{name.replace('_', '-')}", str(value)]
    record_evidence(
        "commands", {"argv": [arg if len(arg) < 400 else arg[:400] + "..." for arg in command]}
    )
    return subprocess.run(command, capture_output=True, text=True, timeout=1800)


def _run_native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    inputs: list[str],
    controls: dict,
    *,
    record: bool = True,
):
    completed = _cli(binary, runtime_root, bundle, inputs, controls)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(completed.stdout)
    if record:
        record_evidence("native", {**payload, "stderr": completed.stderr[-4000:]})
    return payload


def _controls(case: dict, **changes) -> dict:
    controls = {"max_new_tokens": case["max_new_tokens"]}
    controls.update({name: case[name] for name in _SAMPLING if name in case})
    controls.update(changes)
    return controls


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
        outputs.append(output)
    return outputs


def _greedy_reference(model, prompt_ids: list[int], max_new_tokens: int, eos_ids: set[int], torch):
    seq = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    generated: list[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits = model(seq, use_cache=False).logits[0, -1]
            token = int(logits.argmax().item())
            generated.append(token)
            if token in eos_ids:
                break
            seq = torch.cat([seq, torch.tensor([[token]], dtype=torch.long, device="cuda")], dim=1)
    return generated


def _sampling_support(model, prompt_ids: list[int], native_ids: list[int], case: dict, torch):
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    processors = LogitsProcessorList(
        [
            TemperatureLogitsWarper(float(case["temperature"])),
            TopKLogitsWarper(int(case["top_k"])),
            TopPLogitsWarper(float(case["top_p"])),
        ]
    )
    allowed = []
    seq = list(prompt_ids)
    with torch.inference_mode():
        for token in native_ids:
            prefix = torch.tensor([seq], dtype=torch.long, device="cuda")
            logits = model(prefix, use_cache=False).logits[:, -1].float()
            scores = processors(prefix, logits.clone())
            allowed.append(bool(torch.isfinite(scores[0, token]).item()))
            seq.append(token)
    return allowed


def _greedy_reference_logits(model, prompt_ids: list[int], count: int, eos_ids: set[int], torch):
    """Float32 transformers greedy tokens and the float32 logits row that chose each of them."""
    seq, tokens, rows = list(prompt_ids), [], []
    with torch.inference_mode():
        for _ in range(count):
            logits = model(torch.tensor([seq], device="cuda"), use_cache=False).logits[0, -1]
            rows.append(logits.double().cpu().numpy())
            tokens.append(int(logits.argmax().item()))
            if tokens[-1] in eos_ids:
                break
            seq.append(tokens[-1])
    return tokens, rows


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        section = json.loads(built.read(header_size))["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_rows(bundle: Path, prompt_ids: list[int], forced: list[int], torch) -> list[np.ndarray]:
    """Logits of the bundle's engine for ``prompt_ids`` then each of ``forced[:-1]``, one token
    per decode step, with the native runtime's KV-row buckets."""
    import tensorrt as trt

    runtime = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "engine.plan")
    )
    assert engine is not None
    stream = torch.cuda.Stream()
    contexts = [engine.create_execution_context() for _ in range(2)]
    for profile, context in enumerate(contexts):
        assert context.set_optimization_profile_async(profile, stream.cuda_stream)
    capacity = runtime["max_cache_length"]
    shape = (1, runtime["num_attention_heads"], capacity, runtime["head_dim"])
    caches = [torch.zeros(shape, device="cuda") for _ in range(2 * runtime["num_hidden_layers"])]
    key_positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    logits = torch.empty((1, runtime["vocab_size"]), device="cuda")

    def launch(context, tokens: list[int], start: int) -> np.ndarray:
        valid = start + len(tokens)
        active = min(capacity, -(-valid // _ACTIVE_ROW_BUCKET) * _ACTIVE_ROW_BUCKET)
        bound = {
            "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(start, valid, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([start], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([valid], dtype=torch.int32, device="cuda"),
        }
        for name in ("token_id", "position_id"):
            assert context.set_input_shape(name, (len(tokens),))
        assert context.set_input_shape("key_positions", (active,))
        for name, tensor in bound.items():
            context.set_tensor_address(name, tensor.data_ptr())
        context.set_tensor_address("key_positions", key_positions.data_ptr())
        context.set_tensor_address("logits", logits.data_ptr())
        for layer in range(runtime["num_hidden_layers"]):
            for index, stem in enumerate(("k", "v")):
                pointer = caches[2 * layer + index].data_ptr()
                context.set_tensor_address(f"cache_{stem}_{layer}", pointer)
                context.set_tensor_address(f"present_{stem}_{layer}", pointer)
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return logits[0].double().cpu().numpy()

    rows = [launch(contexts[0], prompt_ids, 0)]
    for offset, token in enumerate(forced[:-1]):
        rows.append(launch(contexts[1], [token], len(prompt_ids) + offset))
    return rows


def _teacher_forced_scores(reference_rows, engine_rows) -> tuple[list[bool], list[float]]:
    agree, kl = [], []
    for expected, actual in zip(reference_rows, engine_rows):
        target = expected - np.logaddexp.reduce(expected)
        log_q = actual - np.logaddexp.reduce(actual)
        agree.append(bool(np.argmax(actual) == np.argmax(expected)))
        kl.append(float(np.sum(np.exp(target) * (target - log_q))))
    return agree, kl


def _artifact(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _check(name: str, label: str, actual, expected, scope: str = "independent_reference") -> dict:
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": actual,
        "operator": "==",
        "expected": expected,
        "passed": actual == expected,
    }


def _refused(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    inputs: list[str],
    controls: dict,
    expected_stderr: str,
) -> bool:
    completed = _cli(binary, runtime_root, bundle, inputs, controls)
    matched = completed.returncode != 0 and expected_stderr in completed.stderr
    record_evidence(
        "contract",
        {
            "refused": matched,
            "returncode": completed.returncode,
            "expected_stderr": expected_stderr,
            "stderr": completed.stderr[-400:],
        },
    )
    return matched


def _reference_eos_ids(model, model_dir: Path) -> set[int]:
    gen_path = model_dir / "generation_config.json"
    if gen_path.is_file():
        gen_raw = json.loads(gen_path.read_text(encoding="utf-8"))
        value = gen_raw.get("eos_token_id") if "eos_token_id" in gen_raw else None
    else:
        value = model.config.eos_token_id
    if value is None:
        return set()
    return {value} if isinstance(value, int) else set(value)


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path, _bundles, _reference_models) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    torch = request.getfixturevalue("_torch")
    binary, runtime_root, build_dir = _environment()
    model_dir = _checkpoint(manifest)
    record_evidence(
        "checkpoint",
        {"model_dir": str(model_dir), "hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]},
    )
    inputs, prompt_ids, exact_prompt_text = _prefix(case, manifest)
    record_evidence(
        "inputs",
        {
            "manifest": manifest,
            "case": case,
            "prompt": exact_prompt_text,
            "prompt_token_ids": prompt_ids,
        },
    )
    with evidence_stage("build"):
        bundle = _bundle(_bundles, manifest, model_dir)
    controls = _controls(case)
    with evidence_stage("native"):
        native = _run_native(binary, runtime_root, bundle, inputs, controls, record=True)
        rerun = _run_native(binary, runtime_root, bundle, inputs, controls, record=False)
        framed = _run_native(
            binary, runtime_root, bundle, ["--token-ids", json.dumps(prompt_ids)], controls, record=False
        )
        token_file = tmp_path / "prefix.i32"
        token_file.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
        sdk = _sdk(build_dir, runtime_root, bundle, "tokens", str(token_file), controls)
        if case["input"] == "text":
            sdk += _sdk(build_dir, runtime_root, bundle, "text", case["prompt"], controls)
    native_ids = native["token_ids"]

    with evidence_stage("compare"):
        assert 1 <= len(native_ids) <= case["max_new_tokens"], len(native_ids)
        assert rerun["token_ids"] == native_ids and rerun["text"] == native["text"]
        assert framed["token_ids"] == native_ids and framed["text"] == native["text"]
        for output in sdk:
            assert output["token_ids"] == native_ids and output["text"] == native["text"], output
        capacity = manifest["max_sequence_length"]
        refusals = {
            "a prefix one token too long for the cache": _refused(
                binary,
                runtime_root,
                bundle,
                ["--token-ids", json.dumps([prompt_ids[0]] * (capacity - case["max_new_tokens"] + 2))],
                controls,
                "prefix has more than",
            ),
            "a token ID outside the vocabulary": _refused(
                binary,
                runtime_root,
                bundle,
                ["--token-ids", json.dumps([258])],
                controls,
                "outside the vocabulary",
            ),
            "an empty prefix": _refused(
                binary,
                runtime_root,
                bundle,
                ["--prompt", ""],
                controls,
                "non-empty prefix",
            ),
            "zero new tokens": _refused(
                binary,
                runtime_root,
                bundle,
                inputs,
                _controls(case, max_new_tokens=0),
                "max_new_tokens must be in",
            ),
        }
        record_evidence("diagnostics", {"refused": refusals})
        assert all(refusals.values()), refusals

    model = _reference_model(_reference_models, model_dir, torch)
    eos_ids = _reference_eos_ids(model, model_dir)
    native_file = _artifact(
        tmp_path / "native.json", {"token_ids": native_ids, "text": native["text"]}
    )
    if case["oracle"] == "teacher_forced":
        with evidence_stage("reference"):
            reference_ids, reference_rows = _greedy_reference_logits(
                model, prompt_ids, case["max_new_tokens"], eos_ids, torch
            )
            engine_rows = _engine_rows(bundle, prompt_ids, reference_ids, torch)
            native_rows = _engine_rows(bundle, prompt_ids, native_ids, torch)
        agree, kl = _teacher_forced_scores(reference_rows, engine_rows)
        top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
        native_argmax = [int(np.argmax(row)) for row in native_rows]
        print(
            f"{case_name} teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, "
            f"KL mean {kl_mean:.3g} max {max(kl):.3g}"
        )
        reference_text = _decode_bytes(reference_ids, eos_ids)
        record_evidence(
            "reference",
            {
                "reference_ids": reference_ids,
                "reference_text": reference_text,
                "teacher_forced_top1": top1,
                "teacher_forced_kl_mean": kl_mean,
                "teacher_forced_kl_max": max(kl),
                "native_engine_argmax": native_argmax,
            },
        )
        checks = [
            {
                "name": "teacher_forced_top1",
                "label": "Teacher-forced steps where the engine picks the float32 token",
                "scope": "independent_reference",
                "actual": top1,
                "operator": ">=",
                "expected": case["teacher_forced_top1_min"],
                "passed": top1 >= case["teacher_forced_top1_min"],
            },
            {
                "name": "teacher_forced_kl_mean",
                "label": "Mean teacher-forced KL(float32 transformers || engine)",
                "scope": "independent_reference",
                "actual": kl_mean,
                "operator": "<=",
                "expected": case["teacher_forced_kl_mean"],
                "passed": kl_mean <= case["teacher_forced_kl_mean"],
            },
            _check(
                "native_is_engine_argmax",
                "Native greedy tokens equal to the engine argmax along them (1 = equal)",
                int(native_argmax == native_ids),
                1,
                "contract",
            ),
        ]
        reference_file = _artifact(
            tmp_path / "reference.json",
            {"token_ids": reference_ids, "text": reference_text, "kl": kl, "top1": agree},
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Teacher-forced engine vs float32 transformers ReformerModelWithLMHead",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": reference_file,
                "checks": checks,
            },
        )
        with evidence_stage("assert"):
            assert reference_text.strip(), "The reference completion must contain visible text"
            assert all(check["passed"] for check in checks), checks
    elif case["oracle"] == "token_exact":
        with evidence_stage("reference"):
            reference_ids = _greedy_reference(model, prompt_ids, case["max_new_tokens"], eos_ids, torch)
        reference_text = _decode_bytes(reference_ids, eos_ids)
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
        matching = sum(a == b for a, b in zip(native_ids, reference_ids))
        checks = [
            _check("token_count", "Generated tokens", len(native_ids), len(reference_ids)),
            _check(
                "matching_tokens",
                "Token IDs equal to greedy transformers float32",
                matching,
                len(reference_ids),
            ),
            _check(
                "text_match",
                "Text equal to the reference byte decoding (1 = equal)",
                int(native["text"] == reference_text),
                1,
            ),
        ]
        reference_file = _artifact(
            tmp_path / "reference.json", {"token_ids": reference_ids, "text": reference_text}
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Greedy continuation vs transformers ReformerModelWithLMHead",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": reference_file,
                "checks": checks,
            },
        )
        with evidence_stage("assert"):
            assert reference_text.strip(), "The reference completion must contain visible text"
            assert all(check["passed"] for check in checks), checks
            assert native_ids == reference_ids
            assert native["text"] == reference_text
    else:
        with evidence_stage("reference"):
            allowed = _sampling_support(model, prompt_ids, native_ids, case, torch)
        other_seed = _run_native(
            binary, runtime_root, bundle, inputs, _controls(case, seed=case["seed"] + 1), record=False
        )
        expected_text = _decode_bytes(native_ids, eos_ids)
        eos_positions = [idx for idx, token in enumerate(native_ids) if token in eos_ids]
        expected_count = eos_positions[0] + 1 if eos_positions else case["max_new_tokens"]
        record_evidence(
            "reference",
            {
                "allowed_by_transformers": allowed,
                "other_seed_ids": other_seed["token_ids"],
                "reference_text": expected_text,
            },
        )
        checks = [
            _check("token_count", "Generated tokens", len(native_ids), expected_count, "contract"),
            _check(
                "allowed_fraction",
                "Sampled tokens kept by transformers processors",
                sum(allowed) / len(allowed),
                1.0,
            ),
            _check("same_seed_repeats", "Same seed repeats", rerun["token_ids"] == native_ids, True, "contract"),
            _check("other_seed_differs", "Other seed differs", other_seed["token_ids"] != native_ids, True, "contract"),
            _check(
                "text_match",
                "Text equal to the reference byte decoding (1 = equal)",
                int(native["text"] == expected_text),
                1,
            ),
        ]
        reference_file = _artifact(
            tmp_path / "reference.json",
            {"allowed_by_transformers": allowed, "reference_text": expected_text},
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Seeded sampling support vs transformers ReformerModelWithLMHead",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": reference_file,
                "checks": checks,
            },
        )
        with evidence_stage("assert"):
            assert all(check["passed"] for check in checks), checks
            assert all(allowed), f"Sampled tokens outside transformers support: {allowed}"
            assert other_seed["token_ids"] != native_ids
            assert native["text"] == expected_text
