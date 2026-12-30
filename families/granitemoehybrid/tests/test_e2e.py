# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Granite 4.0 Hybrid CLI continuations against the pinned Transformers checkpoint.

Unquantized cases must reproduce the Transformers greedy tokens exactly. A quantized case must
give the expected answer, and the bundle's engine, fed the case's ``kl_text`` one token at a
time like the native pipeline, must stay within ``thresholds/<case>.json``: the mean next-token
KL to Transformers FP32 and the top-1 agreement.
"""

import json
import os
import re
import struct
import subprocess
from pathlib import Path
from functools import cache

import pytest

from tensorrt_model_connect import BuildRequest, build

from families.granitemoehybrid.config import load_config
from families.granitemoehybrid.tokenizer_contract import load_tokenizer
from tools.e2e_evidence import record_evidence


_TEST_DIR = Path(__file__).resolve().parent
_FAMILY = "granitemoehybrid"
_CASES = {}
for _manifest_file in sorted((_TEST_DIR / "manifests").glob("*.json")):
    _manifest = json.loads(_manifest_file.read_text(encoding="utf-8"))
    for _case in _manifest["testcases"]:
        assert _case["name"] not in _CASES
        _CASES[_case["name"]] = (_manifest, _case)


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and testcases selected by --e2e-testcase."""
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
    testcases = _csv_values(config.getoption("--e2e-testcase", default=[]) or [])
    return models, testcases


def _collected_cases(items) -> set[str]:
    """The E2E cases of every family collected in this session: the ``case_name`` parameter of each ``test_*e2e``
    item, which the shared evidence recorder and CI's JUnit check also read."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if (
            re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
            and "case_name" in parameters
        ):
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    matching = {
        name
        for name, (spec, _) in _CASES.items()
        if not models or {_FAMILY, spec["name"], name} & models
    }
    if testcases:
        if models and matching and not matching & testcases:
            pytest.fail(f"no selected {_FAMILY} cases match {sorted(testcases)}")
        if not models and not testcases & collected:
            pytest.fail(f"no collected E2E cases match {sorted(testcases)}")
        matching &= testcases
    if case_name not in matching:
        pytest.skip(f"{case_name} was not selected")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # The pinned snapshot comes from the local Hugging Face cache only. The pre-merge runs offline with a cache that
    # holds just the snapshot's files, and a lookup that may reach the Hub (for example to list the revision's
    # files) fails there.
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
def _bundles(tmp_path_factory) -> dict:
    return {"root": tmp_path_factory.mktemp("granitemoehybrid-bundles")}


def _bundle(bundles: dict, manifest: dict, model_dir: Path) -> Path:
    """Builds each manifest's bundle once per session; cases reuse it."""
    path = bundles["root"] / manifest["bundle"]
    if not path.is_file():
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=path,
                family=_FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization", "none"),
            )
        )
    assert path.is_file() and path.stat().st_size > 0, path
    return path


@cache
def _tokenizer_probe(build_dir):
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            "4",
            "--target",
            "granitemoehybrid_tokenizer_probe",
        ],
        check=True,
        timeout=120,
    )
    path = build_dir / "families" / _FAMILY / "granitemoehybrid_tokenizer_probe"
    assert path.is_file(), path
    return path


@cache
def _sdk_consumers(build_dir):
    names = [f"test_{_FAMILY}_sdk_{language}" for language in ("c", "cpp")]
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "4", "--target", *names],
        check=True,
        timeout=120,
    )
    return [build_dir / name for name in names]


def _check_sdk(
    build_dir, runtime_root, bundle, prompt, prompt_ids, reference_text, reference_ids, tmp_path
):
    from array import array

    assert array("i").itemsize == 4
    prefix_file = tmp_path / "prefix.ids"
    reference_file = tmp_path / "reference.ids"
    prefix_file.write_bytes(array("i", prompt_ids).tobytes())
    reference_file.write_bytes(array("i", reference_ids).tobytes())
    for binary in _sdk_consumers(build_dir):
        result = subprocess.run(
            [
                str(binary),
                str(bundle),
                str(runtime_root),
                prompt,
                str(prefix_file),
                reference_text,
                str(reference_file),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{binary.name}: {result.stderr}"


def _native_prompt_ids(model_dir, prompt, tmp_path):
    from tokenizers import Tokenizer

    root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    tokenizer_path = model_dir / "tokenizer.json"
    cfg = load_config(model_dir)
    tables = tmp_path / "tokenizer.tables.json"
    tables.write_bytes(load_tokenizer(tokenizer_path, cfg))
    prompts = [
        prompt,
        "Numbers 123456 and ١٢٣٤, We're WE'RE\n你好",
        "before\U00040000after",
        "emoji 👩‍🔬\t<|end_of_text|> adjacent<|unused_82|>",
        " leading \u00a0  trailing  \n\n",
    ]
    probe = subprocess.run(
        [str(_tokenizer_probe(root)), str(tables), str(cfg.vocab_size)],
        input=json.dumps(prompts),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    reference = Tokenizer.from_file(str(tokenizer_path))
    rows = json.loads(probe.stdout)
    assert len(rows) == len(prompts)
    for text, row in zip(prompts, rows, strict=True):
        expected_ids = reference.encode(text, add_special_tokens=False).ids
        assert row["ids"] == expected_ids
        assert row["decoded"] == reference.decode(expected_ids)
    return rows[0]["ids"]


def _reference(model_dir, prompt, max_new_tokens, precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected Granite 4.0 Hybrid E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype={"fp32": torch.float32}[precision],
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode():
            output = model.generate(
                input_ids.to("cuda"),
                attention_mask=torch.ones_like(input_ids, device="cuda"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
    sequence = output[0, input_ids.shape[1] :].tolist()
    return (
        input_ids[0].tolist(),
        sequence,
        tokenizer.decode(sequence, skip_special_tokens=True, clean_up_tokenization_spaces=False),
    )


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as source:
        assert source.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        section = header["sections"][name]
        source.seek(16 + header_size + section["offset"])
        return source.read(section["length"])


def _engine_log_probs(bundle: Path, ids: list[int]):
    """Next-token log-probabilities of the bundle's engine along ``ids``, one token per step.

    Like the native pipeline, each step appends the attention keys and values at the current
    position, carries the convolution and SSM state and opens the mask to the filled rows.
    """
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(_read_section(bundle, "engine.plan"))
    context = engine.create_execution_context()
    dtypes = {trt.int32: torch.int32, trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}
    tensors = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        tensors[name] = torch.zeros(
            tuple(engine.get_tensor_shape(name)),
            dtype=dtypes[engine.get_tensor_dtype(name)],
            device="cuda",
        )
        assert context.set_tensor_address(name, tensors[name].data_ptr())
    mask = tensors["attention_mask"]
    assert len(ids) < mask.shape[0]
    mask[-1] = 1
    carried = [
        (tensors[name], tensors[name.replace("_in_", "_out_")])
        for name in tensors
        if name.startswith(("conv_in_", "ssm_in_"))
    ]
    appended = [
        (tensors[name], tensors[name.replace("cache_", "present_")])
        for name in tensors
        if name.startswith("cache_")
    ]
    stream = torch.cuda.current_stream()
    rows = []
    for position, token in enumerate(ids):
        tensors["token_id"].fill_(token)
        assert context.execute_async_v3(stream.cuda_stream)
        rows.append(torch.log_softmax(tensors["logits"][0].double(), -1))
        for previous, present in carried:
            previous.copy_(present)
        for history, present in appended:
            history[position].copy_(present[0])
        mask[position] = 1
    return torch.stack(rows)


def _reference_log_probs(model_dir: Path, ids: list[int]):
    import torch
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        )
        .eval()
        .to("cuda")
    )
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode():
            logits = model(torch.tensor([ids], device="cuda"), use_cache=False).logits[0]
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
    return torch.log_softmax(logits.double(), -1)


def _check_quantized(case_name, case, model_dir, bundle):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ids = tokenizer(case["kl_text"], add_special_tokens=False).input_ids
    expected = _reference_log_probs(model_dir, ids)
    actual = _engine_log_probs(bundle, ids)
    assert bool(actual.isfinite().all()), "the quantized engine returned non-finite logits"
    kl = float((expected.exp() * (expected - actual)).sum(-1).mean())
    top1 = float((expected.argmax(-1) == actual.argmax(-1)).double().mean())
    thresholds = json.loads((_TEST_DIR / "thresholds" / f"{case_name}.json").read_text())
    thresholds = thresholds["threshold_overrides"]
    record_evidence(
        "compare",
        {
            "tokens": len(ids),
            "teacher_forced_kl_mean": kl,
            "top1_agreement": top1,
            "thresholds": thresholds,
        },
    )
    assert kl <= thresholds["teacher_forced_kl_mean"], (kl, thresholds)
    assert top1 >= thresholds["top1_agreement"], (top1, thresholds)


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name, request, _bundles, tmp_path):
    manifest, case = _CASES[case_name]
    _require_selected(case_name, request.config, _collected_cases(request.session.items))
    binary = Path(os.environ.get("TRTMC_BINARY", ""))
    runtime_root = Path(os.environ.get("TRTMC_RUNTIME_ROOT", ""))
    assert binary.is_file() and os.access(binary, os.X_OK), "selected E2E requires TRTMC_BINARY"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), "TRTMC_RUNTIME_ROOT"
    assert (runtime_root / f"libtrtmc_model_{_FAMILY}.so").is_file(), "TRTMC_RUNTIME_ROOT"

    input_file = _TEST_DIR / "data" / case["prompt_file"]
    prompt = json.loads(input_file.read_text(encoding="utf-8"))["prompt"]
    record_evidence("inputs", {"prompt": prompt, "file": input_file})
    model_dir = _checkpoint(manifest)
    native_prompt_ids = _native_prompt_ids(model_dir, prompt, tmp_path)
    bundle = _bundle(_bundles, manifest, model_dir)
    argv = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--temperature",
        "0",
    ]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    native_ids, native_text = payload["token_ids"], payload["text"]
    prompt_ids, reference_ids, reference_text = _reference(
        model_dir, prompt, case["max_new_tokens"], manifest["reference_precision"]
    )
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    assert native_prompt_ids == prompt_ids
    assert len(prompt_ids) >= 2
    # A quantized bundle need not repeat the FP32 greedy tokens: its SDK runs must repeat the CLI.
    quantized = manifest.get("quantization", "none") != "none"
    _check_sdk(
        Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]),
        runtime_root,
        bundle,
        prompt,
        prompt_ids,
        native_text if quantized else reference_text,
        native_ids if quantized else reference_ids,
        tmp_path,
    )
    assert len(native_ids) >= 2, "the case must exercise decoding beyond prefill"
    if quantized:
        _check_quantized(case_name, case, model_dir, bundle)
    else:
        assert native_ids == reference_ids
        assert native_text == reference_text
    assert re.search(rf"\b{case['answer_pattern']}\b", native_text.casefold())
