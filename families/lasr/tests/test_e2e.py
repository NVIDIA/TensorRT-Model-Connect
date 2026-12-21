# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI, C and C++ SDK, and official-reference parity for LASR CTC."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from fnmatch import fnmatch
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

FAMILY = "lasr"
TASKS = frozenset({"speech_transcription"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
SAMPLE_RATE = 16000
BLANK_ID = 0
UNMATCHED = "unmatched-testcase-selection"
# BF16 against the FP32 reference: edit distance / reference length.
# Calibrated on GB300 (TRT 11.5.0.63): healthy medasr-bf16-medical achieves 0.0000 token and
# character error rates on both the 43.8 s clip (280 tokens / 1,388 chars) and 60 s max-profile clip.
# Synthetic BF16 end-to-end parity and FP32 pre-scaled attention overflow immunity are enforced in test_graph.py.
BF16_MAX_TOKEN_ERROR = 0.03
BF16_MAX_CHARACTER_ERROR = 0.03


def _manifest_value(container: dict, key: str, kinds: tuple[type, ...]):
    value = container[key]
    if isinstance(value, bool) or not isinstance(value, kinds):
        names = " or ".join(kind.__name__ for kind in kinds)
        raise TypeError(f"{FAMILY} manifest {key} must be a JSON {names}, not {value!r}")
    return value


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = _manifest_value(case, "name", (str,))
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (not model_filters or FAMILY in model_filters or name in model_filters
                       or manifest["name"] in model_filters)
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    named = FAMILY in model_filters or any(
        name in model_filters or manifest["name"] in model_filters for name, (_, manifest, _) in CASES.items())
    if named and not selected:
        raise pytest.UsageError(
            f"the E2E selection names {FAMILY}, but --e2e-testcase {', '.join(sorted(testcase_filters))} "
            f"matches none of its cases: {', '.join(sorted(CASES))}")
    return sorted(selected), True


def _resolve_unmatched(request) -> None:
    _, wanted = _filters(request.config)
    owned = set()
    for item in request.session.items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        name = getattr(item, "originalname", None) or item.name
        if fnmatch(name, "test_*e2e*") and params.get("case_name") not in (None, UNMATCHED):
            owned.add(params["case_name"])
    if wanted & owned:
        pytest.skip(f"another collected family owns --e2e-testcase {', '.join(sorted(wanted))}")
    pytest.fail(f"--e2e-testcase {', '.join(sorted(wanted))} matches no collected E2E case; "
                f"{FAMILY} has {', '.join(sorted(CASES))}")


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        model_filters, testcase_filters = _filters(metafunc.config)
        parameters = names
        if enabled and not names and testcase_filters and not model_filters:
            parameters = names = [UNMATCHED]
        if not enabled:
            parameters = [
                pytest.param(name, marks=pytest.mark.skip(
                    reason="direct E2E requires one of the three explicit E2E selectors"))
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=manifest["hf_id"],
                revision=manifest["hf_revision"],
                local_files_only=True,
            )
        )
    except Exception as error:  # noqa: BLE001
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    assert not (snapshot / "adapter_config.json").exists(), (
        f"selected {FAMILY} E2E snapshot must not contain PEFT adapter metadata"
    )
    return snapshot


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root


_BUILD_ENV_KEYS = (
    "PATH",
    "LD_LIBRARY_PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CC",
    "CXX",
    "CFLAGS",
    "CXXFLAGS",
    "LDFLAGS",
    "CUDA_HOME",
    "CUDA_PATH",
)


def _build_environment() -> dict[str, str]:
    return {key: os.environ[key] for key in _BUILD_ENV_KEYS if key in os.environ}


def _sdk_consumers() -> dict[str, Path]:
    native = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    targets = [f"test_{FAMILY}_sdk_c", f"test_{FAMILY}_sdk_cpp"]
    subprocess.run(
        ["cmake", "--build", str(native), "--parallel", "8", "--target", *targets],
        check=True,
        env=_build_environment(),
        timeout=900,
    )
    consumers = {target.rsplit("_", 1)[1]: native / target for target in targets}
    for path in consumers.values():
        assert path.is_file(), f"native build did not produce {path.name}"
    return consumers


MAX_WAV_DATA_BYTES = 128 * 1024 * 1024  # > 10x max 60 s stereo float32 clip
MAX_WAV_RIFF_BYTES = MAX_WAV_DATA_BYTES + 1024 * 1024
MAX_WAV_CHUNKS = 4096


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read standard RIFF/WAVE PCM16 or IEEE float32 into float32 array [frames, channels]."""
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"not a RIFF/WAVE file: {path}")
        riff_size = struct.unpack_from("<I", header, 4)[0]
        if riff_size < 4 or 8 + riff_size > file_size:
            raise ValueError(
                f"truncated RIFF payload (declared {riff_size} bytes, file {file_size} bytes) in {path}"
            )
        if riff_size > MAX_WAV_RIFF_BYTES:
            raise ValueError(f"RIFF payload too large ({riff_size} bytes) in {path}")
        end = 8 + riff_size
        offset = 12
        fmt = None
        data = None
        chunks = 0
        while offset < end:
            chunks += 1
            if chunks > MAX_WAV_CHUNKS:
                raise ValueError(f"too many WAV chunks (>{MAX_WAV_CHUNKS}) in {path}")
            if offset + 8 > end:
                raise ValueError(f"trailing partial WAV chunk header in {path}")
            handle.seek(offset)
            chunk_hdr = handle.read(8)
            chunk_id = chunk_hdr[:4]
            chunk_size = struct.unpack_from("<I", chunk_hdr, 4)[0]
            body_start = offset + 8
            body_end = body_start + chunk_size
            pad = chunk_size & 1
            if body_end + pad > end:
                raise ValueError(f"truncated WAV chunk {chunk_id!r} in {path}")
            if chunk_id == b"fmt " and chunk_size >= 16:
                fmt = struct.unpack_from("<HHIIHH", handle.read(16), 0)
            elif chunk_id == b"data":
                if data is not None:
                    raise ValueError(f"duplicate WAV data chunk in {path}")
                if chunk_size > MAX_WAV_DATA_BYTES:
                    raise ValueError(f"WAV data chunk too large ({chunk_size} bytes) in {path}")
                data = handle.read(chunk_size)
            offset = body_end + pad
    if fmt is None or data is None:
        raise ValueError(f"WAV missing fmt or data chunk: {path}")
    audio_format, channels, sample_rate, _, _, bits_per_sample = fmt
    if channels < 1:
        raise ValueError(f"invalid WAV channel count {channels} in {path}")
    if audio_format == 1 and bits_per_sample == 16:
        if len(data) % (2 * channels) != 0:
            raise ValueError(f"incomplete PCM16 frames in {path}")
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_format == 3 and bits_per_sample == 32:
        if len(data) % (4 * channels) != 0:
            raise ValueError(f"incomplete float32 frames in {path}")
        arr = np.frombuffer(data, dtype="<f4").copy()
    else:
        raise ValueError(f"unsupported WAV format={audio_format} bits={bits_per_sample} in {path}")
    return arr.reshape(-1, channels), int(sample_rate)


def _write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> Path:
    """Write IEEE float32 WAV (mono 1D or interleaved 2D [frames, channels])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype="<f4")
    if arr.ndim == 1:
        channels = 1
    elif arr.ndim == 2:
        channels = int(arr.shape[1])
    else:
        raise ValueError(f"WAV expects 1D or 2D array, got shape {arr.shape}")
    payload = np.ascontiguousarray(arr).tobytes()
    block_align = channels * 4
    byte_rate = rate * block_align
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, rate, byte_rate, block_align, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    header = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.write_bytes(header + fmt_chunk + data_chunk)
    return path


def _case_audio(case: dict, model_dir: Path, directory: Path) -> tuple[Path, np.ndarray, str]:
    if "checkpoint_audio" in case:
        rel = _manifest_value(case, "checkpoint_audio", (str,))
        source = model_dir / rel
        label = f"checkpoint:{rel}"
    else:
        rel = _manifest_value(case, "test_input_audio", (str,))
        source = TEST_ROOT / rel
        label = rel
    assert source.is_file(), f"selected {FAMILY} E2E input does not exist: {source}"
    audio, rate = _read_wav(source)
    assert rate == SAMPLE_RATE and audio.shape[1] == 1, f"{source.name} is not 16 kHz mono"
    samples = np.ascontiguousarray(audio[:, 0], dtype=np.float32)
    return _write_wav(directory / f"{case['name']}.wav", samples), samples, label


def _json_line(stdout: str, label: str) -> dict:
    payloads = [json.loads(line[line.find("{"):]) for line in stdout.splitlines() if line.strip().startswith("{")]
    assert len(payloads) == 1, f"{label} printed {len(payloads)} JSON lines: {stdout[-2000:]}"
    return payloads[0]


_SUBPROCESS_ENV_KEYS = (
    "PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_MODULE_LOADING",
)


def _environment(runtime_root: Path, work_dir: Path) -> dict[str, str]:
    cuda_cache = work_dir / "cuda_cache"
    cuda_cache.mkdir(parents=True, exist_ok=True)
    env = {key: os.environ[key] for key in _SUBPROCESS_ENV_KEYS if key in os.environ}
    env["CUDA_CACHE_PATH"] = str(cuda_cache)
    env["LD_LIBRARY_PATH"] = ":".join(v for v in (str(runtime_root), os.environ.get("LD_LIBRARY_PATH", "")) if v)
    return env


def _strict_int_list(values, label: str) -> list[int]:
    assert isinstance(values, list), f"{label} must be a JSON list, got {type(values).__name__}"
    result: list[int] = []
    for index, value in enumerate(values):
        assert type(value) is int, f"{label}[{index}] must be a JSON integer, got {value!r}"
        result.append(value)
    return result


def _native_cli(binary: Path, runtime_root: Path, bundle: Path, wav: Path, work_dir: Path) -> dict:
    completed = subprocess.run(
        [str(binary), "transcribe", str(bundle), "--runtime-root", str(runtime_root), "--input", str(wav)],
        capture_output=True, text=True, env=_environment(runtime_root, work_dir), timeout=1800)
    assert completed.returncode == 0, (
        f"trtmc transcribe exited with {completed.returncode}; stderr: {completed.stderr[-2000:]}"
    )
    return _json_line(completed.stdout, "trtmc transcribe")


def _native_sdk(consumer: Path, runtime_root: Path, bundle: Path, samples: np.ndarray, directory: Path) -> dict:
    pcm = directory / "sdk-input.f32"
    samples.astype("<f4").tofile(pcm)
    completed = subprocess.run(
        [str(consumer), str(bundle), str(runtime_root), str(pcm), str(SAMPLE_RATE), "1"],
        capture_output=True, text=True, env=_environment(runtime_root, directory), timeout=1800)
    assert completed.returncode == 0, (
        f"{consumer.name} exited with {completed.returncode}; stderr: {completed.stderr[-2000:]}"
    )
    return _json_line(completed.stdout, consumer.name)


def _official(model_dir: Path, samples: np.ndarray, dtype) -> dict:
    """Run official Transformers LasrForCTC + LasrFeatureExtractor + LasrTokenizer in FP32 (TF32 off)."""
    import torch
    from transformers import AutoModelForCTC, LasrFeatureExtractor, LasrTokenizer

    saved = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        fe = LasrFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
        tokenizer = LasrTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = (
            AutoModelForCTC.from_pretrained(
                str(model_dir),
                dtype=dtype,
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )
        try:
            extracted = fe(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
            input_features = extracted["input_features"].to(device="cuda", dtype=dtype)
            attention_mask = extracted["attention_mask"].to(device="cuda")
        except TypeError:
            # Transformers 5.2.0 passes a stray `center` argument inside LasrFeatureExtractor.__call__.
            wave = torch.as_tensor(samples, dtype=torch.float32).unsqueeze(0)
            input_features = fe._torch_extract_fbank_features(wave, "cpu").to(device="cuda", dtype=dtype)
            attention_mask = torch.ones(input_features.shape[:2], dtype=torch.bool, device="cuda")
        with torch.no_grad():
            logits = model(input_features=input_features, attention_mask=attention_mask).logits[0]
        assert bool(torch.isfinite(logits).all().item()), "official reference produced non-finite logits"
        frame_ids = logits.argmax(dim=-1).tolist()
        text = tokenizer.decode(frame_ids, skip_special_tokens=True)
        del model
        torch.cuda.empty_cache()
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cudnn.allow_tf32 = saved[1]
    ids = [token for token, _ in groupby(frame_ids) if token != BLANK_ID]
    return {"text": text, "token_ids": ids, "frames": len(frame_ids)}


def _edit_distance(first, second) -> int:
    previous = list(range(len(second) + 1))
    for index, left in enumerate(first, 1):
        current = [index]
        for column, right in enumerate(second, 1):
            current.append(min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + (left != right)))
        previous = current
    return previous[-1]


def _error_rate(hypothesis, reference) -> float:
    return _edit_distance(hypothesis, reference) / max(len(reference), 1)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory) -> dict:
    return {"root": tmp_path_factory.mktemp("bundles")}


def _bundle(bundles: dict, model_dir: Path, manifest: dict) -> Path:
    bundle = bundles["root"] / _manifest_value(manifest, "bundle", (str,))
    if manifest["name"] not in bundles:
        with evidence_stage("build"):
            build(BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=_manifest_value(manifest, "precision", (str,)),
                tensor_parallel_size=_manifest_value(manifest, "tensor_parallel_size", (int,)),
            ))
        bundles[manifest["name"]] = bundle
    assert bundle.is_file(), f"{FAMILY} bundle was not produced: {bundle}"
    return bundle


def _versions() -> dict:
    import tensorrt
    import torch
    import transformers

    def command(*arguments):
        try:
            completed = subprocess.run(
                arguments,
                capture_output=True,
                text=True,
                cwd=TEST_ROOT,
                env={key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH") if key in os.environ},
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"unavailable ({type(error).__name__})"
        return completed.stdout.strip() or completed.stderr.strip()

    return {
        "head": command("git", "rev-parse", "HEAD"),
        "gpu": torch.cuda.get_device_name(0),
        "driver": command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "tensorrt": tensorrt.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def _refused(binary: Path, runtime_root: Path, bundle: Path, wav: Path, options: list[str], message: str,
             work_dir: Path) -> None:
    completed = subprocess.run(
        [str(binary), "transcribe", str(bundle), "--runtime-root", str(runtime_root), "--input", str(wav), *options],
        capture_output=True, text=True, env=_environment(runtime_root, work_dir), timeout=600)
    assert completed.returncode != 0, f"accepted a request it must refuse: {options} {wav.name}"
    assert message in completed.stderr, f"{options} {wav.name}: {completed.stderr[-1000:]}"


def _check_contract(binary: Path, runtime_root: Path, bundle: Path, samples: np.ndarray, mono: dict,
                    manifest: dict, model_dir: Path, directory: Path) -> None:
    precision = manifest["precision"]
    stereo = _native_cli(binary, runtime_root, bundle,
                         _write_wav(directory / "stereo.wav", np.stack([samples, samples], axis=1)), directory)
    assert (stereo["text"], _strict_int_list(stereo["token_ids"], "stereo token_ids")) == (
        mono["text"],
        _strict_int_list(mono["token_ids"], "mono token_ids"),
    ), "a stereo clip of equal channels must transcribe identically to mono"
    # Exercise the longest legal profile length (960,000 samples -> 1,497 frames) against the FP32 reference
    # using the manifest's canonical first clip so the max-profile fixture does not depend on testcase order.
    import torch

    _, canonical_samples, _ = _case_audio(manifest["testcases"][0], model_dir, directory / "canonical")
    max_legal = np.zeros(960000, dtype=np.float32)
    copy_len = min(len(canonical_samples), 960000)
    max_legal[:copy_len] = canonical_samples[:copy_len]
    max_wav = _write_wav(directory / "max_legal.wav", max_legal)
    max_native = _native_cli(binary, runtime_root, bundle, max_wav, directory)
    max_ref = _official(model_dir, max_legal, torch.float32)
    assert max_ref["frames"] == 1497
    record_evidence("max_profile_input", {"audio": max_wav, "samples": 960000, "frames": max_ref["frames"]})
    record_evidence("max_profile_output", {
        "native_text": max_native["text"],
        "reference_text": max_ref["text"],
        "frames": max_ref["frames"],
    })
    max_checks = _compare(
        max_native,
        max_ref,
        precision,
        directory / "max_profile",
        "max-profile (960000 samples) against the FP32 reference",
    )
    assert all(check["passed"] for check in max_checks), f"max-profile parity failed: {max_checks}"
    if precision == "fp32":
        assert _strict_int_list(max_native["token_ids"], "max_profile token_ids") == max_ref["token_ids"]
        assert max_native["text"] == max_ref["text"]
    tiny = samples[:2319]
    longest = np.resize(samples, 960001)
    broken = samples[:4096].copy()
    broken[len(broken) // 2] = np.nan
    _refused(binary, runtime_root, bundle, _write_wav(directory / "rate.wav", samples[:4096], 48000), [],
             "requires 16000 Hz audio, not 48000 Hz", directory)
    _refused(binary, runtime_root, bundle, _write_wav(directory / "short.wav", tiny), [],
             "accepts 2320 to 960000 samples, not 2319", directory)
    _refused(binary, runtime_root, bundle, _write_wav(directory / "long.wav", longest), [],
             "accepts 2320 to 960000 samples, not 960001", directory)
    _refused(binary, runtime_root, bundle, _write_wav(directory / "nan.wav", broken), [],
             "non-finite audio sample", directory)
    _refused(binary, runtime_root, bundle, directory / "stereo.wav", ["--source-language", "en"],
             "omit source_language", directory)
    _refused(binary, runtime_root, bundle, directory / "stereo.wav", ["--set", "beam_size=2"],
             "does not declare config 'beam_size'", directory)


def _check(name: str, label: str, actual, operator: str, expected) -> dict:
    passed = {"==": actual == expected, "<=": actual <= expected}[operator]
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }


def _compare(native: dict, reference: dict, precision: str, directory: Path, label: str) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    native_ids = _strict_int_list(native["token_ids"], f"{label} native token_ids")
    reference_ids = reference["token_ids"]
    native_path = directory / "native_token_ids.npy"
    reference_path = directory / "reference_token_ids.npy"
    np.save(native_path, np.asarray(native_ids, dtype=np.int32))
    np.save(reference_path, np.asarray(reference_ids, dtype=np.int32))
    if precision == "fp32":
        checks = [
            _check("token_edit_distance", "Token edit distance", _edit_distance(native_ids, reference_ids), "==", 0),
            _check("character_edit_distance", "Transcript edit distance",
                   _edit_distance(native["text"], reference["text"]), "==", 0),
        ]
    else:
        checks = [
            _check("token_error_rate", "Token edit distance / reference tokens",
                   _error_rate(native_ids, reference_ids), "<=", BF16_MAX_TOKEN_ERROR),
            _check("character_error_rate", "Transcript edit distance / reference characters",
                   _error_rate(native["text"], reference["text"]), "<=", BF16_MAX_CHARACTER_ERROR),
        ]
    record_evidence("reference_comparison", {
        "label": label,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": checks,
    })
    return checks


@pytest.mark.e2e
def test_e2e(tmp_path: Path, bundles: dict, case_name: str, request) -> None:
    if case_name == UNMATCHED:
        _resolve_unmatched(request)
    manifest_path, manifest, case = CASES[case_name]
    assert manifest_path.is_file()
    binary, runtime_root = _runtime()
    consumers = _sdk_consumers()
    model_dir = _model_dir(manifest)
    wav, samples, source_label = _case_audio(case, model_dir, tmp_path / "audio")
    record_evidence("inputs", {
        "audio": wav,
        "sample_rate": SAMPLE_RATE,
        "samples": int(samples.shape[0]),
        "source": source_label,
        "manifest": manifest["name"],
    })
    bundle = _bundle(bundles, model_dir, manifest)
    versions = record_evidence("environment", _versions())
    print(f"{FAMILY} environment: {json.dumps(versions)}")
    with evidence_stage("native"):
        native = _native_cli(binary, runtime_root, bundle, wav, tmp_path)
        sdk = {
            language: _native_sdk(consumer, runtime_root, bundle, samples, tmp_path)
            for language, consumer in consumers.items()
        }
    mark_loaded()
    native_ids = _strict_int_list(native["token_ids"], "CLI token_ids")
    for language, result in sdk.items():
        sdk_ids = _strict_int_list(result["token_ids"], f"{language} SDK token_ids")
        assert (result["text"], sdk_ids) == (native["text"], native_ids), \
            f"{language} SDK differs from CLI"
    checked = bundles.setdefault("contract checked", set())
    if manifest["name"] not in checked:
        with evidence_stage("contract"):
            _check_contract(binary, runtime_root, bundle, samples, native, manifest, model_dir,
                            tmp_path / "contract")
        checked.add(manifest["name"])
    with evidence_stage("reference"):
        import torch

        reference = _official(model_dir, samples, torch.float32)
    native_text = native["text"]
    reference_text = reference["text"]
    reference_ids = reference["token_ids"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {
        "text": reference_text,
        "reference_text": reference_text,
        "reference_ids": reference_ids,
        "frames": reference["frames"],
        "precision": "fp32",
    })
    assert reference_text.strip(), "reference transcript is empty"
    precision = manifest["precision"]
    if precision != "fp32":
        record_evidence("thresholds", {
            "max_token_error_rate": BF16_MAX_TOKEN_ERROR,
            "max_character_error_rate": BF16_MAX_CHARACTER_ERROR,
        })
    checks = _compare(native, reference, precision, tmp_path, f"{case_name} against the FP32 reference")
    print(f"{FAMILY} {case_name}: " + ", ".join(f"{c['name']} {c['actual']}" for c in checks))
    failed = [c for c in checks if not c["passed"]]
    assert not failed, f"{case_name}: {failed}; native {native_text!r}, reference {reference_text!r}"
    if precision == "fp32":
        assert native_ids == reference_ids
        assert native_text == reference_text
    print(f"{FAMILY} parity: {len(reference_ids)} ids over {reference['frames']} frames, transcript {reference_text!r}")
