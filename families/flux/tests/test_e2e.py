# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for flux."""

from __future__ import annotations

from contextlib import ExitStack

from tools.e2e_evidence import evidence_stage, record_evidence
from families.flux.tests.reporting import (
    native_snapshot,
    record_native_preview,
    record_report_views,
    reference_snapshot,
)
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import pytest
import numpy as np
from tensorrt_model_connect import BuildRequest, build

FAMILY = "flux"
TASKS = frozenset({"text_to_image", "batch_text_to_image"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"
MPIRUN_TAG = re.compile(r"^\[(?:\d+,)?(?P<rank>\d+)\]<stdout>:")


def _parallel_size(manifest: dict) -> int:
    tensor_parallel_size = int(manifest.get("tensor_parallel_size", 1))
    context_parallel_size = int(manifest.get("context_parallel_size", 1))
    assert tensor_parallel_size == 1 or context_parallel_size == 1
    return max(tensor_parallel_size, context_parallel_size)


def _select_json_payload(stdout: str, parallel_size: int) -> dict:
    payloads = []
    rank0_payloads = []
    for line in stdout.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            payload = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        payloads.append(payload)
        if parallel_size == 1:
            rank0_payloads.append(payload)
            continue
        match = MPIRUN_TAG.match(line)
        if match is not None and int(match.group("rank")) == 0:
            rank0_payloads.append(payload)
    assert payloads, f"native runtime returned no JSON: {stdout[-1000:]}"
    assert rank0_payloads, (
        f"native distributed runtime returned no tagged rank 0 JSON: {stdout[-1000:]}"
    )
    assert all((payload == rank0_payloads[0] for payload in rank0_payloads))
    return rank0_payloads[0]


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
            repo_id=manifest["hf_id"],
            revision=manifest.get("hf_revision"),
            local_files_only=True,
            allow_patterns=["model_index.json"],
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime(manifest: dict) -> tuple[Path, Path, dict[str, Path]]:
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT").resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    configured = (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK)

    def locate(name: str) -> Path:
        if configured:
            return native_build / name
        for root in (runtime_root, native_build):
            path = root / name
            if path.is_file() and os.access(path, os.X_OK):
                return path
        return runtime_root / name

    consumers = {lang: locate(f"test_flux_sdk_{lang}") for lang in ("c", "cpp")}
    targets = [path.name for path in consumers.values()]
    if explicit := os.environ.get("TRTMC_BINARY"):
        path = Path(explicit)
        if not path.is_file() and "/" not in explicit:
            path = Path(shutil.which(explicit) or explicit)
        binary = path.resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), f"missing executable: {binary}"
    else:
        binary = locate("trtmc")
        targets.append("trtmc")
    if configured:
        subprocess.run(["cmake", "--build", str(native_build), "--target", *targets], check=True, timeout=1800)
    for path in (binary, *consumers.values()):
        assert path.is_file() and os.access(path, os.X_OK), f"missing executable: {path}"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = _parallel_size(manifest)
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return binary, runtime_root, consumers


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
            tensor_parallel_size=int(manifest.get("tensor_parallel_size", 1)),
            context_parallel_size=int(manifest.get("context_parallel_size", 1)),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_process(
    invocation: list[str], runtime_root: Path, ranks: int, timeout: int, rendezvous_root: Path,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(runtime_root), env.get("LD_LIBRARY_PATH"))))
    with ExitStack() as resources:
        if ranks > 1:
            directory = resources.enter_context(
                tempfile.TemporaryDirectory(prefix="flux-rendezvous-", dir=rendezvous_root)
            )
            mpirun = shutil.which("mpirun")
            assert mpirun, "selected multi-GPU E2E requires mpirun"
            env["TRTMC_NCCL_RENDEZVOUS"] = str(Path(directory) / "group.id")
            prefix = [mpirun, "--tag-output", "-np", str(ranks)]
            for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "TRTMC_NCCL_RENDEZVOUS"):
                if name in env:
                    prefix.extend(["-x", name])
            invocation = prefix + invocation
        return subprocess.run(invocation, check=True, capture_output=True, text=True, env=env, timeout=timeout)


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
    parallel_size = _parallel_size(manifest)
    completed = _run_process(
        invocation, runtime_root, parallel_size, int(case.get("runtime_timeout_s", 3600)), bundle.parent
    )
    record_evidence("commands", {"argv": getattr(completed, "args", None)})
    record_evidence(
        "native",
        {
            "stdout": getattr(completed, "stdout", None),
            "stderr": getattr(completed, "stderr", None),
        },
    )
    return _select_json_payload(completed.stdout, parallel_size)


def test_mpirun_json_selection_uses_only_canonical_rank_zero() -> None:
    stdout = "\n".join(
        (
            '[1,2]<stdout>:{"worker": true}',
            '[1,0]<stdout>:{"output": "image.png", "worker": false}',
            '[1,1]<stdout>:{"worker": true}',
            '[1,3]<stdout>:{"worker": true}',
        )
    )

    assert _select_json_payload(stdout, 4) == {"output": "image.png", "worker": False}


def _thresholds(case_name: str) -> dict:
    path = THRESHOLD_ROOT / f"{case_name}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    record_evidence("inputs", {"asset": path})
    return path


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    batch = inputs.get("batch_prompts", [])
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or
                (batch[0] if batch else ""))
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _torch_dtype(precision: str):
    import torch

    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
    }[precision]


def _is_flux2(manifest: dict) -> bool:
    return Path(str(manifest["hf_id"])).name.startswith("FLUX.2")


def _is_flux2_klein(manifest: dict) -> bool:
    return Path(str(manifest["hf_id"])).name.startswith("FLUX.2-klein")


def _psnr_db(actual: np.ndarray, expected: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(actual) - np.asarray(expected)) ** 2))
    return float("inf") if mse == 0.0 else 10.0 * float(np.log10(1.0 / mse))


def _initial_latents(manifest: dict, case: dict) -> np.ndarray:
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    if _is_flux2(manifest):
        assert height % 16 == 0 and width % 16 == 0
        shape = (1, 128, height // 16, width // 16)
    else:
        assert height % 8 == 0 and width % 8 == 0
        shape = (1, 16, height // 8, width // 8)
    return np.random.default_rng(int(case["seed"])).standard_normal(shape, dtype=np.float32)


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    initial_latents: np.ndarray | None,
):
    task = manifest["task"]
    if task == "text_to_image":
        frames = int(manifest["video_num_frames"]) if "video_num_frames" in manifest else 1
        is_video = frames > 1 or "video" in str(case.get("test_type", ""))
        command = "generate-video" if is_video else "generate-image"
        output = tmp_path / ("native-frames" if is_video else "native.png")
        arguments = [
            "--prompt",
            _case_text(case),
            "--output",
            str(output),
            "--height",
            str(int(manifest["image_height"])),
            "--width",
            str(int(manifest["image_width"])),
            "--num-steps",
            str(int(case["num_inference_steps"])),
            "--seed",
            str(int(case["seed"])),
        ]
        if case.get("negative_prompt"):
            arguments.extend(("--negative-prompt", str(case["negative_prompt"])))
        for key, option in (("guidance_scale", "--guidance-scale"), ("cfg_scale", "--cfg-scale")):
            if key in case:
                arguments.extend((option, str(float(case[key]))))
        assert initial_latents is not None
        latents_path = tmp_path / "initial-latents.raw"
        np.ascontiguousarray(initial_latents).tofile(latents_path)
        record_evidence("inputs", {"raw_file": latents_path})
        arguments.extend(("--initial-latents-raw", str(latents_path)))
        payload = _run_json(binary, runtime_root, bundle, manifest, case, command, *arguments)
        payload["artifact"] = str(output)
        record_native_preview(output)
        return payload
    if task == "batch_text_to_image":
        inputs = case["inputs"]
        prompts = [str(prompt) for prompt in inputs["batch_prompts"]]
        seeds = [int(seed) for seed in inputs["batch_seeds"]]
        assert len(prompts) == len(seeds) == int(inputs["expected_batch_size"])
        prompts_path = tmp_path / "prompts.txt"
        prompts_path.write_text("\n".join(prompts) + "\n", encoding="utf-8")
        output = tmp_path / "native-images"
        arguments = [
            "--prompts",
            str(prompts_path),
            "--seeds",
            ",".join((str(seed) for seed in seeds)),
            "--output",
            str(output),
            "--height",
            str(int(manifest["image_height"])),
            "--width",
            str(int(manifest["image_width"])),
            "--num-steps",
            str(int(case["num_inference_steps"])),
        ]
        if case.get("negative_prompt"):
            arguments.extend(("--negative-prompt", str(case["negative_prompt"])))
        for key, option in (("guidance_scale", "--guidance-scale"), ("cfg_scale", "--cfg-scale")):
            if key in case:
                arguments.extend((option, str(float(case[key]))))
        payload = _run_json(
            binary, runtime_root, bundle, manifest, case, "generate-image-batch", *arguments
        )
        assert len(payload["outputs"]) == int(inputs["expected_batch_size"])
        assert [Path(item["output"]).name for item in payload["outputs"]] == [
            f"{index}.png" for index in range(int(inputs["expected_batch_size"]))
        ]
        payload["artifact"] = str(output)
        record_native_preview(output)
        return payload
    raise AssertionError(f"{FAMILY} has no direct native test for task={task}")


def _official_reference(
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    initial_latents: np.ndarray | None,
):
    del tmp_path
    task = manifest["task"]
    import torch
    from diffusers import Flux2KleinPipeline, Flux2Pipeline, FluxPipeline

    dtype = _torch_dtype(case["reference_precision"])
    if dtype == torch.float32:
        # An FP32 reference must not run its matmuls in TF32.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if _is_flux2_klein(manifest):
        pipeline_class = Flux2KleinPipeline
    else:
        pipeline_class = Flux2Pipeline if _is_flux2(manifest) else FluxPipeline
    load_options = {"torch_dtype": dtype, "local_files_only": True}
    if _is_flux2(manifest):
        load_options["low_cpu_mem_usage"] = True
    pipeline = pipeline_class.from_pretrained(model_dir, **load_options)
    pipeline.enable_sequential_cpu_offload()
    if task == "batch_text_to_image":
        prompts = [str(prompt) for prompt in case["inputs"]["batch_prompts"]]
        generator = [
            torch.Generator(device="cuda").manual_seed(int(seed))
            for seed in case["inputs"]["batch_seeds"]
        ]
    else:
        prompts = _case_text(case)
        assert initial_latents is not None
        unpacked = torch.from_numpy(initial_latents.copy()).to(device="cuda", dtype=dtype)
        if _is_flux2(manifest):
            reference_latents = unpacked
        else:
            reference_latents = pipeline._pack_latents(
                unpacked,
                initial_latents.shape[0],
                initial_latents.shape[1],
                initial_latents.shape[2],
                initial_latents.shape[3],
            )
    kwargs = {
        "prompt": prompts,
        "height": int(manifest["image_height"]),
        "width": int(manifest["image_width"]),
        "num_inference_steps": int(case["num_inference_steps"]),
    }
    if task == "batch_text_to_image":
        kwargs["generator"] = generator
    else:
        kwargs["latents"] = reference_latents
    if int(manifest.get("video_num_frames", 1)) > 1:
        kwargs["num_frames"] = int(manifest["video_num_frames"])
    if case.get("negative_prompt"):
        # Flux2KleinPipeline always uses the empty prompt as its CFG negative.
        assert not _is_flux2_klein(manifest), "FLUX.2-klein reference takes no negative prompt"
        kwargs["negative_prompt"] = case["negative_prompt"]
    if "guidance_scale" in case:
        kwargs["guidance_scale"] = float(case["guidance_scale"])
    elif _is_flux2_klein(manifest):
        kwargs["guidance_scale"] = 4.0
    elif _is_flux2(manifest):
        kwargs["guidance_scale"] = 3.5
    output = pipeline(**kwargs)
    if task == "world_model_generation" or int(manifest.get("video_num_frames", 1)) > 1:
        images = output.frames[0]
    else:
        images = output.images
    return {
        "images": [np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in images]
    }


def _write_semantic_artifacts(case: dict, actual_images: list, expected_images: list) -> None:
    if not case.get("semantic_assessment"):
        return
    output_root = os.environ.get("TRTMC_E2E_ARTIFACT_DIR")
    if not output_root:
        return
    from PIL import Image

    output = Path(output_root) / str(case["name"])
    output.mkdir(parents=True, exist_ok=False)
    paired_count = min(len(actual_images), len(expected_images))
    assert paired_count > 0
    sample_count = int(case.get("semantic_samples", 1))
    assert 1 <= sample_count <= min(6, paired_count)
    if sample_count == 1:
        sample_indices = [(paired_count - 1) // 2]
    else:
        sample_indices = [
            round(index * (paired_count - 1) / (sample_count - 1)) for index in range(sample_count)
        ]
    for source_index in sample_indices:
        actual = actual_images[source_index]
        expected = expected_images[source_index]
        for label, image in (("trt", actual), ("reference", expected)):
            pixels = np.rint(np.clip(np.asarray(image), 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(pixels).save(output / f"{label}-{source_index:03d}.png")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "family": "flux",
                "case": case["name"],
                "frame_count": len(actual_images),
                "prompt": _case_text(case),
                "sample_count": sample_count,
                "sampled_frame_indices": sample_indices,
                "schema_version": 1,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _assert_contract(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    from PIL import Image

    artifact = Path(actual["artifact"])
    if artifact.is_dir():
        actual_paths = sorted(artifact.glob("*.png"))
    else:
        actual_paths = [artifact]
    assert actual_paths
    actual_images = [
        np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        for path in actual_paths
    ]
    expected_images = expected["images"]
    assert expected_images
    expected_count = int(case.get("inputs", {}).get("expected_batch_size", 1))
    if manifest["task"] == "batch_text_to_image":
        assert len(actual_images) == len(expected_images) == expected_count
        pairwise_mae = min(
            float(np.mean(np.abs(actual_images[left] - actual_images[right])))
            for left in range(len(actual_images))
            for right in range(left + 1, len(actual_images))
        )
        assert pairwise_mae >= float(thresholds.get("batch_min_pairwise_pixel_mae", 0.001))
    else:
        assert len(actual_images) >= 1

    pixels = np.asarray(actual_images)
    assert float(pixels.mean()) >= float(thresholds.get("min_pixel_mean", 0.15))
    assert float(pixels.mean()) <= float(thresholds.get("max_pixel_mean", 0.85))
    assert float(pixels.std()) >= float(thresholds.get("min_pixel_std", 0.05))
    if "min_psnr_db" in thresholds:
        # Opt-in pixel agreement with the official pipeline on shared initial
        # latents; cases without the threshold keep the statistics contract.
        assert len(actual_images) == len(expected_images)
        for actual_image, expected_image in zip(actual_images, expected_images):
            psnr = _psnr_db(actual_image, expected_image)
            record_evidence("compare", {"psnr_db": psnr})
            assert psnr >= float(thresholds["min_psnr_db"]), f"PSNR {psnr:.2f} dB"
    _write_semantic_artifacts(case, actual_images, expected_images)


def test_semantic_artifacts_are_paired(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(tmp_path))
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("a test image\n", encoding="utf-8")
    case = {
        "name": "semantic-probe",
        "prompt": "a test image",
        "prompt_file": str(prompt_file),
        "semantic_assessment": True,
    }
    _write_semantic_artifacts(
        case,
        [np.zeros((2, 2, 3), dtype=np.float32)],
        [np.ones((2, 2, 3), dtype=np.float32)],
    )
    output = tmp_path / "semantic-probe"
    assert sorted(path.name for path in output.iterdir()) == [
        "metadata.json",
        "reference-000.png",
        "trt-000.png",
    ]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "case": "semantic-probe",
        "family": "flux",
        "frame_count": 1,
        "prompt": "a test image",
        "sample_count": 1,
        "sampled_frame_indices": [0],
        "schema_version": 1,
    }


def _verify_public_clients(
    consumers: dict[str, Path], runtime_root: Path, bundle: Path, manifest: dict,
    case: dict, actual: dict, tmp_path: Path,
) -> None:
    from PIL import Image

    batch = manifest["task"] == "batch_text_to_image"
    if batch:
        inputs = case["inputs"]
        items = [
            {"prompt": str(prompt), "seed": int(seed)}
            for prompt, seed in zip(inputs["batch_prompts"], inputs["batch_seeds"], strict=True)
        ]
        paths = [Path(actual["artifact"]) / f"{i}.png" for i in range(len(items))]
    else:
        items = [{"prompt": _case_text(case), "seed": int(case["seed"])}]
        paths = [Path(actual["artifact"])]
    height, width = int(manifest["image_height"]), int(manifest["image_width"])
    fixture = {
        "batch": batch, "batch_available": int(manifest.get("max_batch_size", 1)) > 1, "items": items,
        "height": height, "width": width, "steps": int(case["num_inference_steps"]),
    }
    for name in ("guidance_scale", "cfg_scale"):
        if name in case:
            fixture[name] = float(case[name])
    if case.get("negative_prompt"):
        fixture["negative_prompt"] = case["negative_prompt"]
    if not batch:
        fixture["latents"] = str(tmp_path / "initial-latents.raw")
    fixture_path = tmp_path / "sdk-input.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    ranks = _parallel_size(manifest)
    receipts = []
    outputs = []
    shape = (len(items), height, width, 3)
    for language in ("c", "cpp"):
        output = tmp_path / f"sdk-{language}.f32"
        if language == "cpp":
            command = [str(consumers[language]), str(bundle), str(runtime_root), str(fixture_path), str(output)]
        else:
            command = [
                str(consumers[language]), str(bundle), str(runtime_root), str(output),
                str(height), str(width), str(fixture["steps"]), str(int(batch)),
                fixture.get("latents", ""), str(fixture.get("guidance_scale", "")),
                str(fixture.get("cfg_scale", "")), fixture.get("negative_prompt", ""),
            ]
            for item in items:
                command.extend([str(item["seed"]), item["prompt"]])
        completed = _run_process(
            command, runtime_root, ranks, int(case.get("runtime_timeout_s", 3600)), tmp_path
        )
        seen = set()
        for line in completed.stdout.splitlines():
            start = line.find("{")
            if start < 0:
                continue
            try:
                data = json.loads(line[start:])
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or "flux_sdk" not in data:
                continue
            rank = data["rank"]
            if ranks > 1:
                tag = MPIRUN_TAG.match(line)
                assert tag and int(tag.group("rank")) == rank
            assert 0 <= rank < ranks and rank not in seen
            assert data == {"flux_sdk": language, "rank": rank, "worker": rank != 0, "items": len(items)}
            receipts.append(data)
            seen.add(rank)
        assert seen == set(range(ranks)), f"missing FLUX SDK rank receipts: {completed.stdout[-1000:]}"
        assert output.stat().st_size == len(items) * height * width * 3 * np.dtype(np.float32).itemsize
        pixels = np.memmap(output, dtype=np.float32, mode="r", shape=shape)
        for item, path in zip(pixels, paths, strict=True):
            with Image.open(path) as image:
                reference = np.asarray(image.convert("RGB"))
            png_pixels = np.floor(item * np.float32(255) + np.float32(0.5)).astype(np.uint8)
            np.testing.assert_array_equal(png_pixels, reference)
        outputs.append(pixels)
    np.testing.assert_array_equal(outputs[0].view(np.uint32), outputs[1].view(np.uint32))
    record_evidence(
        "public_sdk",
        {"ranks": receipts, "shape": list(shape), "compared_float32_values": int(outputs[0].size),
         "matched_cli_pngs": len(paths)},
    )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root, consumers = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    initial_latents = (
        None if manifest["task"] == "batch_text_to_image" else _initial_latents(manifest, case)
    )
    record_evidence(
        "inputs",
        {
            "initial_latents": None
            if initial_latents is None
            else {
                "shape": list(initial_latents.shape),
                "dtype": str(initial_latents.dtype),
                "note": "The native stage records the supplied raw latent file within the evidence bound.",
            }
        },
    )
    with evidence_stage("native"):
        actual = _native(
            binary, runtime_root, bundle, model_dir, manifest, case, tmp_path, initial_latents
        )
    record_evidence("native", native_snapshot(actual))
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, manifest, case, tmp_path, initial_latents)
    record_report_views(actual, expected, tmp_path / "paired-report-views")
    record_evidence("reference", reference_snapshot(expected))
    with evidence_stage("compare"):
        _assert_contract(
            actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name))
        )
    with evidence_stage("public_sdk"):
        _verify_public_clients(consumers, runtime_root, bundle, manifest, case, actual, tmp_path)
