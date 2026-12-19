# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for marian.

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

FAMILY = "marian"
TASKS = frozenset({"conditional_text_generation"})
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
    path = Path(value)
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


def test_build_generates_tokenizer_without_mutating_read_only_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from families.marian import model

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(
        json.dumps(
            {
                "model_type": "marian",
                "vocab_size": 62518,
                "d_model": 512,
                "encoder_layers": 6,
                "decoder_layers": 6,
                "encoder_attention_heads": 8,
                "decoder_attention_heads": 8,
                "encoder_ffn_dim": 2048,
                "decoder_ffn_dim": 2048,
                "max_position_embeddings": 512,
                "eos_token_id": 0,
                "pad_token_id": 62517,
                "decoder_start_token_id": 62517,
            }
        ),
        encoding="utf-8",
    )
    (snapshot / "source.spm").write_bytes(b"source sentencepiece")
    (snapshot / "vocab.json").write_text('{"<unk>":0}', encoding="utf-8")
    (snapshot / "tokenizer_config.json").write_text(
        '{"source_lang":"en","target_lang":"ru"}', encoding="utf-8"
    )
    tokenizer_json = b'{"version":"1.0","model":{"type":"Unigram","vocab":[]}}'
    conversion_dirs = []

    def ensure_tokenizer(self, directory: Path, **kwargs) -> bool:
        del self, kwargs
        directory = Path(directory)
        assert directory != snapshot
        assert (directory / "source.spm").read_bytes() == b"source sentencepiece"
        assert json.loads((directory / "vocab.json").read_text(encoding="utf-8")) == {"<unk>": 0}
        conversion_dirs.append(directory)
        (directory / "tokenizer.json").write_bytes(tokenizer_json)
        return True

    monkeypatch.setattr(model._MarianModel, "ensure_tokenizer_json", ensure_tokenizer)
    monkeypatch.setattr(model._MarianModel, "load_weights", lambda *args, **kwargs: {})
    monkeypatch.setattr(model._MarianModel, "build_engine", lambda *args, **kwargs: b"decoder")
    monkeypatch.setattr(
        model._MarianModel, "build_vision_engine", lambda *args, **kwargs: b"encoder"
    )

    snapshot.chmod(0o555)
    before = {path.name: path.read_bytes() for path in snapshot.iterdir()}
    sections = {}
    writer = SimpleNamespace(
        set_header=lambda **value: None,
        add_bytes=lambda name, value: sections.__setitem__(name, value),
        add_json=lambda name, value: sections.__setitem__(name, value),
    )
    try:
        model.build(
            BuildRequest(
                model_dir=snapshot,
                output_path=tmp_path / "marian.bundle",
                family=FAMILY,
                task="conditional_text_generation",
                precision="fp16",
            ),
            writer,
        )
        assert {path.name: path.read_bytes() for path in snapshot.iterdir()} == before
    finally:
        snapshot.chmod(0o755)

    assert conversion_dirs and not conversion_dirs[0].exists()
    assert sections["tokenizer.json"] == tokenizer_json
    assert sections["source.spm"] == b"source sentencepiece"
    assert json.loads(sections["tokenizer_config.json"])["target_lang"] == "ru"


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
    env = os.environ.copy()
    if int(manifest["tensor_parallel_size"]) > 1:
        mpirun = shutil.which("mpirun")
        assert mpirun, "selected multi-GPU E2E requires mpirun"
        env["TRTMC_NCCL_RENDEZVOUS"] = str(bundle.with_suffix(".nccl-rendezvous"))
        invocation = [
            mpirun,
            "--tag-output",
            "-x",
            "LD_LIBRARY_PATH",
            "-x",
            "TRTMC_NCCL_RENDEZVOUS",
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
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
        self.max_source = int(runtime_config["max_source_positions"])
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
        mask = torch.full((self.max_cache + 1,), -1e4, device="cuda")
        mask[self.max_cache] = 0
        feeds = {
            "token_id": token,
            "position_id": position,
            "attention_mask": mask,
            "encoder_mask": source_mask,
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
            mask[step] = 0
            logits.append(self.outputs["logits"].reshape(-1).float().clone())
        return torch.stack(logits)


def _teacher_forced_quality(bundle: Path, model_dir: Path, case: dict) -> dict:
    """Mean KL(reference, engine) per token and top-1 agreement over the case's inputs."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to("cuda")
        .eval()
    )
    engines = _BundleEngines(bundle)
    kl, top1, nonfinite = [], [], 0
    for text in case["teacher_forced_inputs"]:
        source_ids = tokenizer(text).input_ids
        source = torch.tensor([source_ids], device="cuda")
        with torch.no_grad():
            generated = model.generate(
                source,
                attention_mask=torch.ones_like(source),
                max_new_tokens=int(case["max_new_tokens"]),
                do_sample=False,
            )[0].tolist()
            decoder_ids, targets = generated[:-1], generated[1:]
            reference = model(
                input_ids=source, decoder_input_ids=torch.tensor([decoder_ids], device="cuda")
            ).logits[0].float()
        logits = engines.teacher_forced_logits(source_ids, decoder_ids)
        if not bool(torch.isfinite(logits).all()):
            nonfinite += 1
            continue
        reference_logp = torch.log_softmax(reference, -1)
        engine_logp = torch.log_softmax(logits, -1)
        kl += (reference_logp.exp() * (reference_logp - engine_logp)).sum(-1).tolist()
        top1 += (logits.argmax(-1).cpu() == torch.tensor(targets)).tolist()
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
    )


def _verify_sdk_clients(bundle, runtime_root, model_dir, manifest, case, actual, tmp_path):
    import numpy as np
    from transformers import AutoTokenizer

    prompt = _case_text(case)
    ids = tmp_path / "sdk-expected-tokens.i32"
    np.asarray(actual["token_ids"], dtype=np.int32).tofile(ids)
    limit = int(case["max_new_tokens"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    fixture = tmp_path / "cpp-translation.json"
    fixture.write_text(json.dumps({"source_ids": tokenizer(prompt).input_ids, "limit": limit,
                                  "target_ids": actual["token_ids"], "text": actual["text"]}))

    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(x for x in (str(runtime_root), env.get("LD_LIBRARY_PATH")) if x)
    size = int(manifest["tensor_parallel_size"])
    for language, arguments in (("c", [prompt, str(limit), str(ids), actual["text"]]),
                                ("cpp", [str(fixture)])):
        invocation = [str(build_dir / f"test_marian_sdk_{language}"), str(bundle), str(runtime_root), *arguments]
        if size > 1:
            env["TRTMC_NCCL_RENDEZVOUS"] = str(tmp_path / f"sdk-{language}.nccl-rendezvous")
            invocation = ["mpirun", "--tag-output", "-x", "LD_LIBRARY_PATH", "-x",
                          "TRTMC_NCCL_RENDEZVOUS", "-np", str(size), *invocation]
        subprocess.run(invocation, check=True, env=env, timeout=600)
        record_evidence("commands", {"argv": invocation})


def _official_reference(model_dir: Path, manifest: dict, case: dict, tmp_path: Path):
    manifest["task"]
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=_torch_dtype(case["reference_precision"])
        )
        .to("cuda")
        .eval()
    )
    encoded = tokenizer(_case_text(case), return_tensors="pt")
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    with torch.no_grad():
        generated = model.generate(
            **encoded, max_new_tokens=int(case["max_new_tokens"]), do_sample=False
        )
    ids = generated[0]
    return {
        "token_ids": ids.cpu().tolist(),
        "text": tokenizer.decode(ids, skip_special_tokens=True),
    }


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
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path)
        _verify_sdk_clients(bundle, runtime_root, model_dir, manifest, case, actual, tmp_path)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, manifest, case, tmp_path)
    record_evidence("reference", expected)
    with evidence_stage("compare"):
        _assert_parity(actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name)))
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
