# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native appearance projections against the pinned Diffusers pipeline."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

_ROOT = Path(__file__).resolve().parent
_CASE_NAME = "marigold-iid-appearance-v1-1"
_MANIFEST = json.loads((_ROOT / "manifests" / f"{_CASE_NAME}.json").read_text(encoding="utf-8"))
_CASE = _MANIFEST["testcases"][0]
_APPEARANCE = ("albedo", "roughness", "metallicity")
# On two B300A runs (one 640x384 image and three maps per run), healthy
# FP32 results were 95.0–97.2 dB. Replayed wrong native maps and a spatial
# misalignment must fail the same bound below.
_MIN_PSNR_DB = 40.0


def _selectors(config, option):
    return {item.strip() for value in config.getoption(option) or () for item in value.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _selectors(metafunc.config, "--e2e-model")
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            item for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (item := line.strip()) and not item.startswith("#")
        )
    cases = _selectors(metafunc.config, "--e2e-testcase")
    model_matches = bool(models & {"marigold", _CASE_NAME})
    case_matches = not cases or _CASE_NAME in cases
    if not models and not cases:
        parameter = pytest.param(_CASE_NAME, marks=pytest.mark.skip(reason="select Marigold E2E explicitly"))
    elif model_matches and not case_matches:
        raise pytest.UsageError("No Marigold case matches both E2E selectors")
    elif (not models or model_matches) and case_matches:
        parameter = _CASE_NAME
    elif not models:
        parameter = None
    else:
        metafunc.parametrize("case_name", [])
        return
    metafunc.parametrize("case_name", [parameter])


def _skip_other_family(request):
    requested = _selectors(request.config, "--e2e-testcase")
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items if hasattr(item, "callspec") and "e2e" in item.name
    }
    if unknown := requested - collected:
        pytest.fail(f"Unknown E2E cases: {sorted(unknown)}")
    pytest.skip("Selected E2E cases belong to another family")


def _required_path(value, label):
    assert value, f"selected Marigold E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected Marigold E2E {label} does not exist: {path}"
    return path


def _sdk_consumer():
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR").resolve()
    consumer = native_build / "test_marigold_sdk_cpp"
    if not consumer.is_file():
        subprocess.run(
            ["cmake", "--build", str(native_build), "--target", consumer.name],
            check=True,
            timeout=900,
        )
    assert consumer.is_file() and os.access(consumer, os.X_OK), f"Marigold SDK consumer is not executable: {consumer}"
    return consumer


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True))


def _reference(checkpoint, path, latents, steps):
    import numpy as np
    from PIL import Image
    import torch
    from diffusers import MarigoldIntrinsicsPipeline

    pipeline = MarigoldIntrinsicsPipeline.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
    )
    pipeline.set_progress_bar_config(disable=True)
    # Run the independent reference on CPU to reduce GPU memory usage.
    with Image.open(path) as image:
        prediction = pipeline(
            image=image, latents=torch.from_numpy(latents), num_inference_steps=steps,
            processing_resolution=0, match_input_resolution=False, output_type="np",
        ).prediction
    assert prediction.shape == (2, latents.shape[2] * 8, latents.shape[3] * 8, 3)
    albedo, material = prediction
    return {
        "albedo": albedo,
        "roughness": np.repeat(material[..., :1], 3, axis=-1),
        "metallicity": np.repeat(material[..., 1:2], 3, axis=-1),
    }


def _psnr(actual, expected):
    import numpy as np

    mse = float(np.square(actual.astype(np.float64) - expected).mean())
    return -10.0 * np.log10(max(mse, 1e-20))


def _save_image(array, path):
    import numpy as np
    from PIL import Image

    Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(path)
    return path


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
def test_e2e(tmp_path, request, case_name):
    if case_name is None:
        _skip_other_family(request)
    assert case_name == _CASE_NAME
    import numpy as np
    from PIL import Image
    import torch

    assert torch.cuda.is_available(), "Marigold E2E needs a CUDA GPU"
    root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    sdk = _sdk_consumer()
    height, width = (_MANIFEST[key] for key in ("image_height", "image_width"))
    assert _MANIFEST["trust_remote_code"] is False
    checkpoint = _checkpoint()
    bundle = tmp_path / _MANIFEST["bundle"]
    build(BuildRequest(
        model_dir=checkpoint, output_path=bundle, family="marigold",
        task=_MANIFEST["task"], precision=_MANIFEST["precision"], image_height=height, image_width=width,
        tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
    ))

    input_path = tmp_path / "vehicle-input.png"
    with Image.open(_ROOT / _CASE["image"]) as image:
        image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR).save(input_path)
    steps = _CASE["num_steps"]
    seed = _CASE["seed"]
    latents = np.random.default_rng(seed).standard_normal((1, 8, height // 8, width // 8), dtype=np.float32)
    replay = tmp_path / "initial.f32"
    latents.tofile(replay)
    record_evidence("inputs", {
        "manifest": _MANIFEST, "case": _CASE, "image": input_path, "num_steps": steps,
        "replay": {"latents": replay, "shape": list(latents.shape), "numpy_default_rng_seed": seed},
    })
    prefix = tmp_path / "native-"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(root), env.get("LD_LIBRARY_PATH"))))
    subprocess.run([str(sdk), str(bundle), str(root), str(input_path), str(replay), str(steps), str(prefix)],
                   check=True, timeout=900, env=env)
    references = _reference(checkpoint, input_path, latents, steps)
    views = []
    for index, name in enumerate(_APPEARANCE, start=1):
        native = np.fromfile(f"{prefix}{name}.f32", dtype=np.float32).reshape(height, width, 3)
        reference = references[name]
        record_evidence("native", {"map": name, "values": native})
        record_evidence("reference", {"map": name, "values": reference})
        assert native.shape == reference.shape
        for pixels in (native, reference):
            assert np.isfinite(pixels).all()
            assert ((pixels >= 0) & (pixels <= 1)).all()
        score = float(_psnr(native, reference))
        native_file = _save_image(native, tmp_path / f"native-{name}.png")
        reference_file = _save_image(reference, tmp_path / f"reference-{name}.png")
        views.extend((
            {"title": f"Sample {index} / Native", "image": native_file, "caption": name},
            {"title": f"Sample {index} / Reference", "image": reference_file, "caption": name},
        ))
        record_evidence("reference_comparison", {
            "label": name, "scope": "independent_reference", "enforced": True,
            "native": native_file, "reference": reference_file,
            "checks": [{"name": "psnr", "label": f"{name} PSNR (dB)", "scope": "independent_reference",
                        "actual": score, "operator": ">=", "expected": _MIN_PSNR_DB,
                        "passed": score >= _MIN_PSNR_DB}],
        })
        assert score >= _MIN_PSNR_DB, f"{name} PSNR: {score:.2f} dB"
        wrong_name = "metallicity" if name == "roughness" else "roughness"
        wrong_map = float(_psnr(native, references[wrong_name]))
        shifted = float(_psnr(np.roll(native, width // 4, axis=1), reference))
        record_evidence("negative_control", {"map": name, "wrong_map_psnr": wrong_map, "shifted_psnr": shifted})
        assert wrong_map < _MIN_PSNR_DB
        assert shifted < _MIN_PSNR_DB
    record_evidence("views", views)
