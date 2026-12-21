# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for m2m_100.

Every case compares the native translation with the Transformers greedy translation by
normalized edit distance. A quantized case (``quantization`` in the manifest) also runs the
bundle engines on ``teacher_forced_inputs``: the reference greedy output is teacher-forced
through the encoder and decoder engines and the mean KL(reference, engine) per token and the
top-1 agreement must stay within ``max_mean_kl`` and ``min_top1``.
"""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
import pytest
from tensorrt_model_connect import BuildRequest, build

FAMILY = "m2m_100"
TASKS = frozenset({"text_translation"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value).resolve()
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime(manifest: dict) -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    manifest: dict,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    if int(manifest["tensor_parallel_size"]) > 1:
        mpirun = shutil.which("mpirun")
        assert mpirun, "selected multi-GPU E2E requires mpirun"
        invocation = [
            mpirun,
            "--tag-output",
            "-x",
            "LD_LIBRARY_PATH",
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    record_evidence("commands", {"argv": getattr(completed, "args", None)})
    record_evidence("native", {"stdout": getattr(completed, "stdout", None), "stderr": getattr(completed, "stderr", None)})
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def _thresholds(case_name: str) -> dict:
    path = THRESHOLD_ROOT / f"{case_name}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _edit_distance(left: str, right: str) -> float:
    a = " ".join(left.lower().split())
    b = " ".join(right.lower().split())
    previous = list(range(len(b) + 1))
    for index, char_a in enumerate(a, start=1):
        current = [index]
        for offset, char_b in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1, previous[offset] + 1, previous[offset - 1] + (char_a != char_b)
                )
            )
        previous = current
    return previous[-1] / max(len(a), len(b), 1)


def _torch_dtype(precision: str):
    import torch

    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
    }[precision]


def _visible_generated_ids(ids: list[int], decoder_start, eos) -> list[int]:
    result = list(ids)
    if decoder_start is not None and result and result[0] == int(decoder_start):
        result.pop(0)
    stop_tokens = {
        int(value) for value in (eos if isinstance(eos, list) else [eos]) if value is not None
    }
    if result and result[-1] in stop_tokens:
        result.pop()
    return result


def _bundle_sections(bundle: Path) -> dict[str, bytes]:
    data = bundle.read_bytes()
    (header_length,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16 : 16 + header_length])
    base = 16 + header_length
    return {
        name: data[base + item["offset"] : base + item["offset"] + item["length"]]
        for name, item in header["sections"].items()
    }


class _BundleEngines:
    """Encoder and one-token decoder engines of a bundle, called directly from Python."""

    def __init__(self, bundle: Path):
        import tensorrt as trt
        import torch

        self.torch = torch
        sections = _bundle_sections(bundle)
        runtime_config = json.loads(sections["runtime.json"])
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.encoder = self.runtime.deserialize_cuda_engine(sections["encoder.plan"])
        self.decoder = self.runtime.deserialize_cuda_engine(sections["engine.plan"])
        self.encoder_context = self.encoder.create_execution_context()
        self.decoder_context = self.decoder.create_execution_context()
        self.max_cache = int(runtime_config["max_cache_length"])
        self.max_source = int(runtime_config["max_source_length"])
        self.hidden = int(runtime_config["hidden_size"])
        self.pad = int(runtime_config["pad_token_id"])
        names = [self.decoder.get_tensor_name(i) for i in range(self.decoder.num_io_tensors)]
        self.layers = sum(1 for name in names if name.startswith("cache_k_"))
        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.outputs = {
            name: torch.empty(
                tuple(self.decoder.get_tensor_shape(name)),
                dtype=dtypes[self.decoder.get_tensor_dtype(name)],
                device="cuda",
            )
            for name in names
            if self.decoder.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
        }
        self.encoder_output = torch.empty(
            tuple(self.encoder.get_tensor_shape("encoder_output")),
            dtype=dtypes[self.encoder.get_tensor_dtype("encoder_output")],
            device="cuda",
        )

    def _run(self, context, tensors: dict) -> None:
        stream = self.torch.cuda.current_stream()
        for name, tensor in tensors.items():
            context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()

    def teacher_forced_logits(self, source_ids: list[int], decoder_ids: list[int]):
        """Return fp32 logits of every decoder step for the given source and decoder inputs."""
        torch = self.torch
        count = len(source_ids)
        assert count <= self.max_source and len(decoder_ids) <= self.max_cache
        input_ids = torch.full((self.max_source,), self.pad, dtype=torch.int32, device="cuda")
        input_ids[:count] = torch.tensor(source_ids, dtype=torch.int32)
        source_mask = torch.full((self.max_source,), -1e9, device="cuda")
        source_mask[:count] = 0
        self._run(
            self.encoder_context,
            {"input_ids": input_ids, "attention_mask": source_mask, "encoder_output": self.encoder_output},
        )
        cache = {
            f"cache_{kind}_{layer}": torch.zeros(self.max_cache, self.hidden, device="cuda")
            for layer in range(self.layers)
            for kind in "kv"
        }
        token = torch.zeros(1, dtype=torch.int32, device="cuda")
        position = torch.zeros(1, dtype=torch.int32, device="cuda")
        mask = torch.full((1, self.max_cache + 1), -1e4, device="cuda")
        mask[0, self.max_cache] = 0
        feeds = {
            "token_id": token,
            "position_id": position,
            "attention_mask": mask,
            "cross_attention_mask": source_mask,
            **cache,
            **{
                f"cross_{kind}_{layer}": self.encoder_output
                for layer in range(self.layers)
                for kind in "kv"
            },
            **self.outputs,
        }
        logits = []
        for step, token_id in enumerate(decoder_ids):
            token.fill_(token_id)
            position.fill_(step)
            self._run(self.decoder_context, feeds)
            for layer in range(self.layers):
                for kind in "kv":
                    cache[f"cache_{kind}_{layer}"][step].copy_(
                        self.outputs[f"present_{kind}_{layer}"].reshape(-1)
                    )
            mask[0, step] = 0
            logits.append(self.outputs["logits"].reshape(-1).float().clone())
        return torch.stack(logits)


def _teacher_forced_quality(bundle: Path, model_dir: Path, case: dict) -> dict:
    """Mean KL(reference, engine) per token and top-1 agreement over the case's inputs."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

    tokenizer = NllbTokenizer.from_pretrained(model_dir)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to("cuda")
        .eval()
    )
    engines = _BundleEngines(bundle)
    kl, top1, nonfinite = [], [], 0
    for item in case["teacher_forced_inputs"]:
        tokenizer.src_lang = item["source_language"]
        source_ids = tokenizer(item["text"])["input_ids"]
        forced_bos = tokenizer.convert_tokens_to_ids(item["target_language"])
        source = torch.tensor([source_ids], device="cuda")
        with torch.no_grad():
            generated = model.generate(
                source,
                attention_mask=torch.ones_like(source),
                max_new_tokens=int(case["max_new_tokens"]),
                do_sample=False,
                forced_bos_token_id=forced_bos,
            )[0].tolist()
            decoder_ids, targets = generated[:-1], generated[1:]
            reference = model(
                input_ids=source, decoder_input_ids=torch.tensor([decoder_ids], device="cuda")
            ).logits[0].float()
        logits = engines.teacher_forced_logits(source_ids, decoder_ids)
        if not bool(torch.isfinite(logits).all()):
            nonfinite += 1
            continue
        # Position 0 predicts the forced target-language token; it is not scored.
        reference_logp = torch.log_softmax(reference[1:], -1)
        engine_logp = torch.log_softmax(logits[1:], -1)
        kl += (reference_logp.exp() * (reference_logp - engine_logp)).sum(-1).tolist()
        top1 += (logits[1:].argmax(-1).cpu() == torch.tensor(targets[1:])).tolist()
    del model
    torch.cuda.empty_cache()
    return {
        "tokens": len(kl),
        "mean_kl": sum(kl) / max(len(kl), 1),
        "top1": sum(top1) / max(len(top1), 1),
        "nonfinite_inputs": nonfinite,
    }


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
):
    manifest["task"]
    return _run_json(
        binary,
        runtime_root,
        bundle,
        manifest,
        case,
        "run",
        "--prompt",
        _case_text(case),
        "--max-new-tokens",
        str(int(case["max_new_tokens"])),
        "--temperature",
        "1",
        "--top-k",
        "1",
        "--source-language-token-id",
        str(int(case["source_language_token_id"])),
        "--forced-bos-token-id",
        str(int(case["forced_bos_token_id"])),
    )


def _sdk_helpers(runtime_root: Path):
    directory = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    targets = ("test_m2m_100_sdk_c", "test_m2m_100_sdk_cpp")
    if (directory / "CMakeCache.txt").is_file() and os.access(directory, os.W_OK):
        subprocess.run(
            ["cmake", "--build", str(directory), "--target", *targets], check=True, timeout=600
        )
    paths = tuple(directory / name for name in targets)
    for path in paths:
        assert path.is_file() and os.access(path, os.X_OK), f"SDK consumer unavailable: {path}"
    return paths


def _verify_named_sdk(helpers, bundle, runtime_root, case, actual, source_ids, tmp_path):
    import numpy as np

    ids = tmp_path / "expected-target.i32"
    np.asarray(actual["token_ids"], dtype=np.int32).tofile(ids)
    assert actual["token_ids"][0] == case["forced_bos_token_id"]
    framed = tmp_path / "source.i32"
    np.asarray(source_ids, dtype=np.int32).tofile(framed)
    fixture = tmp_path / "translation-sdk.json"
    fixture.write_text(
        json.dumps(
            {
                "prompt": _case_text(case),
                "source": case["source_language"],
                "target": case["target_language"],
                "limit": case["max_new_tokens"],
                "ids": actual["token_ids"],
                "source_ids": source_ids,
                "text": actual["text"],
            }
        )
    )
    for command in (
        [
            helpers[0],
            bundle,
            runtime_root,
            _case_text(case),
            str(case["max_new_tokens"]),
            ids,
            actual["text"],
            case["source_language"],
            case["target_language"],
            framed,
        ],
        [helpers[1], bundle, runtime_root, fixture],
    ):
        argv = list(map(str, command))
        subprocess.run(argv, check=True, timeout=300)
        record_evidence("commands", {"argv": argv})


def _official_reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    manifest["task"]
    import torch
    from transformers import NllbTokenizer, AutoModelForSeq2SeqLM

    tokenizer = NllbTokenizer.from_pretrained(model_dir, src_lang=case["source_language"])
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to("cuda")
        .eval()
    )
    source_language_token_id = tokenizer.convert_tokens_to_ids(case["source_language"])
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(case["target_language"])
    assert source_language_token_id == int(case["source_language_token_id"])
    assert forced_bos_token_id == int(case["forced_bos_token_id"])
    encoded = tokenizer(_case_text(case), return_tensors="pt")
    content = tokenizer.encode(_case_text(case), add_special_tokens=False)
    expected_frame = (
        content + [tokenizer.eos_token_id, source_language_token_id]
        if tokenizer.legacy_behaviour
        else [source_language_token_id] + content + [tokenizer.eos_token_id]
    )
    assert encoded["input_ids"][0].tolist() == expected_frame
    record_evidence("inputs", {"reference_input_ids": encoded["input_ids"].tolist()})
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(case["max_new_tokens"]),
            do_sample=False,
            forced_bos_token_id=forced_bos_token_id,
        )
    ids = _visible_generated_ids(
        generated[0].cpu().tolist(),
        model.generation_config.decoder_start_token_id,
        model.generation_config.eos_token_id,
    )
    return {
        "token_ids": ids,
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "source_ids": expected_frame,
    }


def test_visible_generated_ids_exclude_decoder_control_tokens() -> None:
    assert _visible_generated_ids([2, 256057, 1034, 248075, 2], 2, 2) == [
        256057,
        1034,
        248075,
    ]


def _assert_parity(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    del manifest, case
    actual_text = str(actual["text"])
    assert actual_text
    limit = float(thresholds.get("contract_ned_threshold", 0.15))
    assert _edit_distance(actual_text, str(expected["text"])) <= limit


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    binary, runtime_root = _runtime(manifest)
    helpers = _sdk_helpers(runtime_root)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    reverse = {
        **case,
        "prompt": "La maison est merveilleuse.",
        "source_language": case["target_language"],
        "source_language_token_id": case["forced_bos_token_id"],
        "target_language": case["source_language"],
        "forced_bos_token_id": case["source_language_token_id"],
    }
    for translation_case in (case, reverse):
        record_evidence("inputs", {"translation_case": translation_case})
        with evidence_stage("native"):
            actual = _native(binary, runtime_root, bundle, model_dir, manifest, translation_case, tmp_path)
        record_evidence("native", actual)
        with evidence_stage("reference"):
            expected = _official_reference(model_dir, manifest, translation_case, tmp_path)
        with evidence_stage("sdk"):
            _verify_named_sdk(helpers, bundle, runtime_root, translation_case, actual,
                              expected["source_ids"], tmp_path)
        record_evidence("reference", expected)
        with evidence_stage("compare"):
            _assert_parity(actual, expected, manifest, translation_case, record_evidence("thresholds", _thresholds(case_name)))
    if manifest.get("quantization") not in (None, "none"):
        with evidence_stage("teacher_forced"):
            quality = record_evidence("teacher_forced", _teacher_forced_quality(bundle, model_dir, case))
            record_evidence(
                "thresholds",
                {"max_mean_kl": case["max_mean_kl"], "min_top1": case["min_top1"]},
            )
            assert quality["nonfinite_inputs"] == 0, quality
            assert quality["tokens"] > 0, quality
            assert quality["mean_kl"] <= float(case["max_mean_kl"]), quality
            assert quality["top1"] >= float(case["min_top1"]), quality
