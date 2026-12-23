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
_FAMILY = "marigold"
_APPEARANCE = ("albedo", "roughness", "metallicity")
# A case may set its own bound ("min_psnr_db"); this is the FP32 default. On two B300A
# runs (one 640x384 image and three maps per run), healthy FP32 results were 95.0–97.2 dB.
# Replayed wrong native maps and a spatial misalignment must fail every case bound.
_MIN_PSNR_DB = 40.0


def _cases():
    cases = {}
    for path in sorted((_ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == _FAMILY
        for case in manifest["testcases"]:
            assert case["name"] not in cases, f"duplicate Marigold E2E case {case['name']}"
            cases[case["name"]] = (manifest, case)
    return cases


_CASES = _cases()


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
    unknown = {name for name in models | cases if name.startswith(f"{_FAMILY}-") and name not in _CASES}
    if unknown:
        raise pytest.UsageError(f"unknown Marigold E2E case: {', '.join(sorted(unknown))}")
    if not models and not cases:
        params = [
            pytest.param(name, id=name, marks=pytest.mark.skip(reason="select Marigold E2E explicitly"))
            for name in _CASES
        ]
        metafunc.parametrize("case_name", params)
        return
    params = [
        pytest.param(name, id=name)
        for name, (manifest, _) in _CASES.items()
        if (not models or models & {_FAMILY, manifest["name"], name}) and (not cases or name in cases)
    ]
    if not params and (_FAMILY in models or cases & set(_CASES)):
        raise pytest.UsageError("No Marigold case matches both E2E selectors")
    if not params and not models:
        params = [None]
    metafunc.parametrize("case_name", params)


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


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True))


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
    manifest, case = _CASES[case_name]
    min_psnr_db = float(case.get("min_psnr_db", _MIN_PSNR_DB))
    import numpy as np
    from PIL import Image
    import torch

    assert torch.cuda.is_available(), "Marigold E2E needs a CUDA GPU"
    root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    sdk = _sdk_consumer()
    height, width = (manifest[key] for key in ("image_height", "image_width"))
    assert manifest["trust_remote_code"] is False
    checkpoint = _checkpoint(manifest)
    bundle = tmp_path / manifest["bundle"]
    build(BuildRequest(
        model_dir=checkpoint, output_path=bundle, family="marigold",
        task=manifest["task"], precision=manifest["precision"], image_height=height, image_width=width,
        tensor_parallel_size=manifest["tensor_parallel_size"], quantization=manifest.get("quantization"),
    ))

    input_path = tmp_path / "vehicle-input.png"
    with Image.open(_ROOT / case["image"]) as image:
        image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR).save(input_path)
    steps = case["num_steps"]
    seed = case["seed"]
    latents = np.random.default_rng(seed).standard_normal((1, 8, height // 8, width // 8), dtype=np.float32)
    replay = tmp_path / "initial.f32"
    latents.tofile(replay)
    record_evidence("inputs", {
        "manifest": manifest, "case": case, "image": input_path, "num_steps": steps,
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
                        "actual": score, "operator": ">=", "expected": min_psnr_db,
                        "passed": score >= min_psnr_db}],
        })
        assert score >= min_psnr_db, f"{name} PSNR: {score:.2f} dB"
        wrong_name = "metallicity" if name == "roughness" else "roughness"
        wrong_map = float(_psnr(native, references[wrong_name]))
        shifted = float(_psnr(np.roll(native, width // 4, axis=1), reference))
        record_evidence("negative_control", {"map": name, "wrong_map_psnr": wrong_map, "shifted_psnr": shifted})
        assert wrong_map < min_psnr_db
        assert shifted < min_psnr_db
    record_evidence("views", views)
