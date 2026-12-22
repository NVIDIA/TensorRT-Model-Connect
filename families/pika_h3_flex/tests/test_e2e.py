# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned native video and stereo-audio parity through the public Task API."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "pika_h3_flex"
TASKS = frozenset({"text_to_audio_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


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


@cache
def _native_test_binary(name: str) -> Path:
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


def _model_dir(manifest: dict) -> tuple[Path, str | None]:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR"), None
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot), manifest["hf_revision"]


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict, timeout: int) -> None:
    command = [
        sys.executable,
        "-m",
        "tensorrt_model_connect",
        "build",
        str(model_dir),
        "--family",
        FAMILY,
        "--task",
        manifest["task"],
        "--precision",
        manifest["precision"],
        "--tensor-parallel-size",
        str(manifest["tensor_parallel_size"]),
    ]
    for option in (
        "max_sequence_length",
        "image_height",
        "image_width",
        "video_num_frames",
        "max_batch_size",
        "quantization",
    ):
        if (value := manifest.get(option)) is not None:
            command.extend(("--" + option.replace("_", "-"), str(value)))
    for layer in manifest.get("fp32_layers", ()):
        command.extend(("--fp32-layer", str(layer)))
    # The child releases its CUDA allocations on exit. The parent can clean up
    # the bundle writer's sibling files even when a timeout kills the child.
    with tempfile.TemporaryDirectory(prefix=".pika-build-", dir=bundle.parent) as scratch:
        staged_bundle = Path(scratch) / bundle.name
        command.extend(("--output", str(staged_bundle)))
        record_evidence("build_process", {"argv": command})
        subprocess.run(command, check=True, timeout=timeout)
        staged_bundle.replace(bundle)


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("success", None),
        ("failure", subprocess.CalledProcessError),
        ("timeout", subprocess.TimeoutExpired),
    ],
)
def test_build_scratch_cleanup(mode, error, tmp_path, monkeypatch, capfd):
    fake_cli = tmp_path / "builder" / "tensorrt_model_connect"
    fake_cli.mkdir(parents=True)
    (fake_cli / "__init__.py").touch()
    (fake_cli / "__main__.py").write_text(
        "import os, pathlib, sys, time\n"
        "bundle = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "scratch = bundle.parent / 'writer-scratch'\n"
        "scratch.mkdir()\n"
        "(scratch / 'engine.plan').write_text('temporary engine')\n"
        "bundle.write_text('new bundle')\n"
        "print('build diagnostic', file=sys.stderr, flush=True)\n"
        "mode = os.environ['PIKA_TEST_BUILD_MODE']\n"
        "if mode == 'timeout': time.sleep(60)\n"
        "sys.exit(2 if mode == 'failure' else 0)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(fake_cli.parent))
    monkeypatch.setenv("PIKA_TEST_BUILD_MODE", mode)
    _, manifest, _ = CASES["pika-h3-flex-text-to-audio-video"]
    bundle = tmp_path / manifest["bundle"]
    bundle.write_text("existing bundle", encoding="utf-8")
    if error is None:
        _build(tmp_path, bundle, manifest, timeout=10)
    else:
        with pytest.raises(error):
            _build(tmp_path, bundle, manifest, timeout=2 if mode == "timeout" else 10)
    assert bundle.read_text(encoding="utf-8") == (
        "new bundle" if error is None else "existing bundle"
    )
    assert set(tmp_path.iterdir()) == {fake_cli.parent, bundle}
    assert "build diagnostic" in capfd.readouterr().err


def test_native_tokenizer(case_name):
    from transformers import AutoTokenizer

    _, manifest, _ = CASES[case_name]
    directory, _ = _model_dir(manifest)
    reference = AutoTokenizer.from_pretrained(directory / "tokenizer")
    for text in (
        "",
        "A quiet mountain lake.",
        "Grüße 世界 😀",
        "café cafe\u0301",
        "1234567890",
        "We're ready.\t\n",
        "<|im_start|>user\nHello<|im_end|>",
    ):
        result = subprocess.run(
            [
                str(_native_test_binary("test_pika_h3_flex_tokenizer")),
                str(directory / "tokenizer/tokenizer.json"),
                text,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr + result.stdout
        assert json.loads(result.stdout) == reference.encode(text, add_special_tokens=False)


def test_cpu_generator_stream(case_name, tmp_path):
    import numpy as np
    import torch

    _, _, case = CASES[case_name]
    counts = [24 * 37 * 30 * 52, 414 * 32, 24 * 37 * 30 * 52, 414 * 32]
    for seed in (42, 43):
        path = tmp_path / f"noise-{seed}.f32"
        result = subprocess.run(
            [str(_native_test_binary("test_pika_h3_flex_random")), str(path)],
            input=json.dumps(dict(seed=seed, counts=counts)),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr + result.stdout
        generator = torch.Generator("cpu").manual_seed(seed)
        expected = np.concatenate(
            [torch.randn(count, generator=generator).numpy() for count in counts]
        )
        actual = np.fromfile(path, dtype="<f4")
        assert actual.shape == expected.shape and np.isfinite(actual).all()
        assert np.max(np.abs(actual - expected)) <= case["noise_max_abs"]


def _video_metrics(actual, expected):
    import numpy as np

    square, dot, a2, b2, maximum = 0.0, 0.0, 0.0, 0.0, 0.0
    for a, b in zip(actual, expected):
        assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
        a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        difference = a - b
        square += float(difference @ difference)
        dot += float(a @ b)
        a2 += float(a @ a)
        b2 += float(b @ b)
        maximum = max(maximum, float(np.abs(difference).max()))
    return float(np.sqrt(square / actual.size)), maximum, dot / np.sqrt(a2 * b2)


def _run_reference(python, directory, input_path, output_dir, timeout, environment):
    stdout_path = output_dir / "reference-stdout.log"
    stderr_path = output_dir / "reference-process.log"
    result = None
    command = None
    try:
        with (
            tempfile.TemporaryDirectory(prefix="pika-reference-offload-") as scratch,
            stdout_path.open("w") as stdout,
            stderr_path.open("w") as stderr,
        ):
            command = [
                str(python),
                str(TEST_ROOT / "reference.py"),
                str(directory),
                str(input_path),
                str(output_dir),
                scratch,
            ]
            result = subprocess.run(
                command, stdout=stdout, stderr=stderr, check=False, timeout=timeout, env=environment
            )
    finally:
        record_evidence(
            "reference_process",
            {
                "argv": command,
                "stdout": stdout_path,
                "stderr": stderr_path,
                "returncode": None if result is None else result.returncode,
            },
        )
    return subprocess.CompletedProcess(
        result.args, result.returncode, stdout_path.read_text(), stderr_path.read_text()
    )


@pytest.mark.parametrize("mode", ["success", "failure", "timeout"])
def test_reference_offload_cleanup(mode, tmp_path, monkeypatch):
    script_dir = tmp_path / "script"
    script_dir.mkdir()
    monkeypatch.setattr(sys.modules[__name__], "TEST_ROOT", script_dir)
    (script_dir / "reference.py").write_text(
        "import pathlib, sys, time\n"
        "_, mode, output, scratch = sys.argv[1:]\n"
        "output, scratch = pathlib.Path(output), pathlib.Path(scratch)\n"
        "(output / 'scratch-path').write_text(str(scratch))\n"
        "(scratch / 'weights').write_text('temporary weights')\n"
        "(output / 'reference-output').write_text('retained output')\n"
        "print('reference stdout', flush=True)\n"
        "print('reference stderr', file=sys.stderr, flush=True)\n"
        "if mode == 'timeout': time.sleep(60)\n"
        "sys.exit(2 if mode == 'failure' else 0)\n"
    )
    if mode == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            _run_reference(sys.executable, tmp_path, mode, tmp_path, 2, os.environ.copy())
    else:
        result = _run_reference(sys.executable, tmp_path, mode, tmp_path, 10, os.environ.copy())
        assert result.returncode == (2 if mode == "failure" else 0)
        assert result.stdout == "reference stdout\n" and result.stderr == "reference stderr\n"
    scratch = Path((tmp_path / "scratch-path").read_text())
    assert not scratch.exists() and not scratch.is_relative_to(tmp_path)
    assert (tmp_path / "reference-output").read_text() == "retained output"
    assert (tmp_path / "reference-stdout.log").read_text() == "reference stdout\n"
    assert (tmp_path / "reference-process.log").read_text() == "reference stderr\n"


def test_official_checkpoint_e2e(case_name, tmp_path):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    if evidence_enabled():
        for key in ("image", "test_image", "audio"):
            if key in case:
                for source in (TEST_ROOT / case[key], TEST_ROOT / "data" / case[key]):
                    if source.is_file():
                        record_evidence("inputs", {key: source})
                        break
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "expected_hf_revision": manifest["hf_revision"],
            "hf_revision": None,
            "revision_status": "unresolved",
            "precision": manifest["precision"],
        },
    )
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(word in key for word in ("error", "cosine", "atol", "rtol", "snr", "rmse"))
        },
    )
    import numpy as np

    with evidence_stage("checkpoint"):
        directory, checkpoint_revision = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_revision": checkpoint_revision,
            "revision_status": "unverified"
            if checkpoint_revision is None
            else "pinned_cache_lookup",
        },
    )
    _, runtime_root = _runtime()
    runtime_binary = _native_test_binary("test_pika_h3_flex_runtime")
    from tools.ci.environment import prepared_python

    assert manifest["reference_environment"] == "isolated"
    reference_python = prepared_python(TEST_ROOT.parents[2], FAMILY, dict(os.environ))
    reference_environment = os.environ.copy()
    reference_environment.pop("PYTHONPATH", None)
    reference_environment.pop("PYTHONHOME", None)
    input_path = tmp_path / "reference-input.json"
    input_path.write_text(json.dumps([manifest, case]))
    with evidence_stage("reference"):
        oracle = _run_reference(
            reference_python,
            directory,
            input_path,
            tmp_path,
            case["runtime_timeout_s"],
            reference_environment,
        )
        reference_metadata = tmp_path / "reference-environment.json"
        if reference_metadata.is_file():
            record_evidence("reference_environment", json.loads(reference_metadata.read_text()))
        assert oracle.returncode == 0, oracle.stderr + oracle.stdout
        print(oracle.stdout, end="", flush=True)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest, case["runtime_timeout_s"])
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    requests = [
        dict(
            prompt=prompt,
            seed=case["seed"] + index,
            video=str(tmp_path / f"native-video-{index}.f32"),
            audio=str(tmp_path / f"native-audio-{index}.f32"),
        )
        for index, prompt in enumerate(case["prompts"])
    ]
    with evidence_stage("runtime"):
        native = subprocess.run(
            [str(runtime_binary), str(bundle), str(runtime_root)],
            input=json.dumps(requests),
            capture_output=True,
            text=True,
            check=False,
            timeout=case["runtime_timeout_s"],
        )
        native_log = tmp_path / "native-process.log"
        native_log.write_text(native.stderr)
        record_evidence(
            "native_process",
            {
                "argv": native.args,
                "stdout": native.stdout,
                "stderr": native_log,
                "stdin": json.dumps(requests),
                "returncode": native.returncode,
            },
        )
        assert native.returncode == 0, native.stderr + native.stdout
        results = json.loads(native.stdout.splitlines()[-1])
        assert len(results) == len(requests)
    with evidence_stage("comparison"):
        for index, result in enumerate(results):
            record_evidence(
                "inputs", {"prompt": case["prompts"][index], "seed": case["seed"] + index}
            )
            assert result["frames"] == 124 and result["height"] == 480 and result["width"] == 832
            assert (
                result["sample_rate"] == 32000
                and result["channels"] == 2
                and result["audio_count"] == 165333 * 2
            )
            assert result["audio_start_seconds"] == 0 and result["conditioned_prefix_frames"] == 0
            np.testing.assert_allclose(
                result["timestamps"], np.arange(124, dtype=np.float64) / 24, atol=1e-12, rtol=0
            )
            expected_video = np.memmap(
                tmp_path / f"reference-video-{index}.f32",
                dtype="<f4",
                mode="r",
                shape=(124, 480, 832, 3),
            )
            actual_video = np.memmap(
                requests[index]["video"], dtype="<f4", mode="r", shape=expected_video.shape
            )
            expected_audio = np.fromfile(
                tmp_path / f"reference-audio-{index}.f32", dtype="<f4"
            ).astype(np.float64)
            actual_audio = np.fromfile(requests[index]["audio"], dtype="<f4").astype(np.float64)
            if evidence_enabled():
                import struct
                from PIL import Image

                views = []
                selected = [0, 62, 123]
                preview_indices = [0, 31, 62, 93, 123]
                for role, video, audio in (
                    ("native", actual_video, actual_audio),
                    ("reference", expected_video, expected_audio),
                ):
                    # The full-resolution oracle above still compares all 124 frames.
                    # Retain lossless representative tensors and label the GIF as a preview.
                    frames_path = tmp_path / f"{role}-{index}-selected-frames.npz"
                    np.savez_compressed(frames_path, frames=np.stack([video[i] for i in selected]))
                    frames = [
                        Image.fromarray(
                            np.rint(np.clip(video[i], 0, 1) * 255).astype(np.uint8)
                        ).resize((416, 240))
                        for i in preview_indices
                    ]
                    preview = tmp_path / f"{role}-{index}-video-preview.gif"
                    frames[0].save(
                        preview, save_all=True, append_images=frames[1:], duration=500, loop=0
                    )
                    audio_path = tmp_path / f"{role}-{index}-stereo.wav"
                    pcm = audio.astype("<f4").tobytes()
                    audio_path.write_bytes(
                        struct.pack(
                            "<4sI4s4sIHHIIHH4sI",
                            b"RIFF",
                            36 + len(pcm),
                            b"WAVE",
                            b"fmt ",
                            16,
                            3,
                            2,
                            32000,
                            256000,
                            8,
                            32,
                            b"data",
                            len(pcm),
                        )
                        + pcm
                    )
                    observation = {
                        "sample": index,
                        "prompt": case["prompts"][index],
                        **({"mode": "official_diffusers"} if role == "reference" else {}),
                        "metadata": result
                        if role == "native"
                        else {
                            "video_shape": list(video.shape),
                            "sample_rate": 32000,
                            "channels": 2,
                        },
                        "selected_frames": frames_path,
                        "retained_frame_indices": selected,
                        "full_video_shape": list(video.shape),
                        "waveform": audio.astype(np.float32),
                        "video_preview_scope": {
                            "frame_indices": preview_indices,
                            "width": 416,
                            "height": 240,
                        },
                    }
                    if role == "native":
                        record_evidence("native", observation)
                    else:
                        record_evidence("reference", observation)
                    views.extend(
                        [
                            {
                                "title": f"Sample {index} / {role}",
                                "image": preview,
                                "caption": "Half-resolution preview of frames 0,31,62,93,123; metrics cover all 124 frames.",
                            },
                            {
                                "title": f"Sample {index} / {role}",
                                "audio": audio_path,
                                "caption": "Complete 32 kHz stereo waveform.",
                            },
                        ]
                    )
                record_evidence("views", views)

            rmse, maximum, cosine = _video_metrics(actual_video, expected_video)
            print(
                f"Pika video {index}: RMSE={rmse}, max_abs={maximum}, cosine={cosine}", flush=True
            )
            video_metrics = {"rmse": rmse, "max_abs_error": maximum, "cosine": cosine}
            record_evidence("metrics", {"sample": index, "video": video_metrics})
            assert (
                rmse <= case["video_rmse_max"]
                and maximum <= case["video_max_abs"]
                and cosine >= case["video_cosine_min"]
            )
            assert actual_audio.shape == expected_audio.shape and np.isfinite(actual_audio).all()
            assert actual_audio.min() >= -1 and actual_audio.max() <= 1
            difference = actual_audio - expected_audio
            energy, error = float(expected_audio @ expected_audio), float(difference @ difference)
            snr = float(10 * np.log10(energy / error)) if error else float("inf")
            cosine = float(
                actual_audio
                @ expected_audio
                / (np.linalg.norm(actual_audio) * np.linalg.norm(expected_audio))
            )
            maximum = float(np.abs(difference).max())
            print(
                f"Pika audio {index}: SNR={snr} dB, max_abs={maximum}, cosine={cosine}", flush=True
            )
            record_evidence(
                "metrics",
                {
                    "sample": index,
                    "video": video_metrics,
                    "audio": {"snr_db": snr, "cosine": cosine, "max_abs_error": maximum},
                },
            )
            assert (
                snr >= case["audio_snr_min_db"]
                and cosine >= case["audio_cosine_min"]
                and maximum <= case["audio_max_abs"]
            )


@pytest.mark.parametrize("rotary_dim", [96, 128])
def test_bf16_rope_matches_pytorch(case_name, rotary_dim, tmp_path):
    import tensorrt as trt
    import torch
    from families.pika_h3_flex.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    graph = Graph(None, logger)
    hidden = graph.net.add_input("hidden", trt.bfloat16, (1, 19, 32, 128))
    cosine = graph.net.add_input("cos", trt.bfloat16, (1, 19, 1, rotary_dim))
    sine = graph.net.add_input("sin", trt.bfloat16, (1, 19, 1, rotary_dim))
    graph.output(graph.rope(hidden, cosine, sine, rotary_dim), "result")
    path = tmp_path / "rope.plan"
    with path.open("wb") as stream:
        graph.save(stream)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    assert engine is not None
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.cuda.stream(stream):
        inputs = torch.randn((1, 19, 32, 128), generator=generator, device="cuda").bfloat16()
        angles = torch.randn((1, 19, 1, rotary_dim), generator=generator, device="cuda")
        cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
        rotated, tail = inputs[..., :rotary_dim], inputs[..., rotary_dim:]
        first, second = rotated.chunk(2, dim=-1)
        swapped = torch.cat((-second, first), dim=-1)
        expected = torch.cat((rotated * cosine + swapped * sine, tail), dim=-1)
        actual = torch.empty_like(inputs)
        for name, value in (("hidden", inputs), ("cos", cosine), ("sin", sine), ("result", actual)):
            context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert torch.equal(actual, expected)


def test_bf16_modulation_residual_and_affine(case_name, tmp_path):
    import numpy as np
    import tensorrt as trt
    import torch
    from families.pika_h3_flex.graph import Graph

    class Weights:
        index = {"linear.weight": None, "linear.bias": None}
        adapter = None

        def read(self, name):
            return np.array(
                [[1.0078125]] if name.endswith("weight") else [-1.015625], dtype=np.float32
            )

    logger = trt.Logger(trt.Logger.WARNING)
    graph = Graph(Weights(), logger)
    generator = torch.Generator(device="cuda").manual_seed(42)
    inputs = {
        name: torch.randn((1, 65536), generator=generator, device="cuda").bfloat16()
        for name in ("hidden", "scale", "shift", "residual", "gate")
    }
    inputs["linear_input"] = torch.tensor([[1.0078125]], device="cuda", dtype=torch.bfloat16)
    tensors = {
        name: graph.net.add_input(name, trt.bfloat16, tuple(value.shape))
        for name, value in inputs.items()
    }
    hidden, scale, shift, residual, gate = [
        tensors[name] for name in ("hidden", "scale", "shift", "residual", "gate")
    ]
    graph.output(graph.add(graph.mul(hidden, graph.add(scale, 1)), shift), "modulated")
    graph.output(graph.add(residual, graph.mul(gate, hidden)), "residual_output")
    graph.output(graph.linear(tensors["linear_input"], "linear"), "affine")
    expected = {
        "modulated": inputs["hidden"] * (1 + inputs["scale"]) + inputs["shift"],
        "residual_output": inputs["residual"] + inputs["gate"] * inputs["hidden"],
        "affine": torch.tensor([[2**-14]], device="cuda", dtype=torch.bfloat16),
    }
    path = tmp_path / "operator-boundaries.plan"
    with path.open("wb") as stream:
        graph.save(stream)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    assert engine is not None
    context = engine.create_execution_context()
    actual = {name: torch.empty_like(value) for name, value in expected.items()}
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    for name, value in {**inputs, **actual}.items():
        context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    for name, value in actual.items():
        assert torch.equal(value, expected[name]), name


def test_transformer_math_matches_pytorch(case_name, tmp_path):
    """Learned BF16 norms, separate LoRA projections and SDPA retain their arithmetic."""
    import tensorrt as trt
    import torch
    from families.pika_h3_flex.native_math import _bridge
    from families.pika_h3_flex.transformer_graph import TransformerGraph

    _, runtime_root = _runtime()
    math_root = _bridge().parent
    for name in (f"libtrtmc_model_{FAMILY}.so", "libtrtmc_byok_tvm_ffi.so"):
        assert (math_root / name).samefile(runtime_root / name), (
            "transformer math must use the installed native package selected by TRTMC_RUNTIME_ROOT",
            math_root / name,
            runtime_root / name,
        )
    generator = torch.Generator("cpu").manual_seed(42)

    def weight(*shape):
        return (torch.randn(shape, generator=generator) * 0.02).bfloat16()

    data = {
        "norm.weight": weight(5120) + 1,
        "linear.weight": weight(64, 5120),
        "linear.bias": weight(64),
        **{f"attn.to_{kind}.weight": weight(256, 5120) for kind in ("q", "k", "v")},
        "attn.norm_q.weight": weight(128) + 1,
        "attn.norm_k.weight": weight(128) + 1,
        "attn.to_out.0.weight": weight(5120, 256),
    }
    adapter = {
        "linear.lora_A.default.weight": weight(8, 5120),
        "linear.lora_B.default.weight": weight(64, 8),
    }

    class Weights:
        def __init__(self, values):
            self.data, self.index, self.adapter = values, dict.fromkeys(values), None

        def read(self, name):
            return self.data[name].float().numpy()

    weights = Weights(data)
    weights.adapter = Weights(adapter)
    logger = trt.Logger(trt.Logger.WARNING)
    graph = TransformerGraph(weights, logger, 1, 23, 64)
    hidden = graph.net.add_input("hidden", trt.bfloat16, (-1, 5120))
    graph.output(graph.norm(hidden, "norm", 1e-6), "rms")
    graph.output(graph.norm(hidden, "norm", 1e-6, round_before_affine=True), "qwen_rms")
    graph.output(graph.linear(hidden, "linear"), "linear")
    graph.output(graph.silu(hidden), "silu")
    graph.output(graph.attention(hidden, "attn", 2, 128, 1e-6), "attention")
    path = tmp_path / "transformer-math.plan"
    with path.open("wb") as stream:
        graph.save(stream)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    assert engine is not None
    context = engine.create_execution_context()
    parameters = {name: value.cuda() for name, value in data.items()}
    adapters = {name: value.cuda() for name, value in adapter.items()}

    for rows in (23, 61):
        inputs = torch.randn((rows, 5120), generator=generator).bfloat16().cuda()
        normalized = inputs.float() * torch.rsqrt(inputs.float().square().mean(-1, True) + 1e-6)
        linear = torch.nn.functional.linear(
            inputs, parameters["linear.weight"], parameters["linear.bias"]
        )
        update = torch.nn.functional.linear(
            torch.nn.functional.linear(inputs, adapters["linear.lora_A.default.weight"]),
            adapters["linear.lora_B.default.weight"],
        )
        projections = []
        for kind in ("q", "k", "v"):
            value = torch.nn.functional.linear(inputs, parameters[f"attn.to_{kind}.weight"])
            value = value.reshape(1, rows, 2, 128)
            if kind != "v":
                value = torch.nn.functional.rms_norm(
                    value, (128,), parameters[f"attn.norm_{kind}.weight"], 1e-6
                )
            projections.append(value.permute(0, 2, 1, 3))
        attended = torch.nn.functional.scaled_dot_product_attention(*projections)
        attended = attended.permute(0, 2, 1, 3).reshape(rows, 256)
        expected = {
            "rms": torch.nn.functional.rms_norm(inputs, (5120,), parameters["norm.weight"], 1e-6),
            "qwen_rms": normalized.bfloat16() * parameters["norm.weight"],
            "linear": linear + update,
            "silu": torch.nn.functional.silu(inputs),
            "attention": torch.nn.functional.linear(attended, parameters["attn.to_out.0.weight"]),
        }
        assert context.set_input_shape("hidden", tuple(inputs.shape))
        types = {torch.bfloat16: trt.bfloat16, torch.float32: trt.float32}
        for name, value in expected.items():
            assert tuple(context.get_tensor_shape(name)) == tuple(value.shape), (rows, name)
            assert engine.get_tensor_dtype(name) == types[value.dtype], (rows, name)
        actual = {name: torch.empty_like(value) for name, value in expected.items()}
        for name, value in {"hidden": inputs, **actual}.items():
            context.set_tensor_address(name, value.data_ptr())
        torch.cuda.synchronize()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        for name, value in actual.items():
            assert torch.equal(value, expected[name]), (rows, name)
