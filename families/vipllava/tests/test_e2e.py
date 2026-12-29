# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference.

The fp32 bundle must match the FP64 reference features within ``atol=0.001,
rtol=0.0001``. A 16-bit or quantized bundle (``precision`` other than fp32 in
its manifest) must keep every fixture within ``relative_l2_max`` (feature-map
L2 error over reference L2 norm) and above ``cosine_min``
(``thresholds/<case>.json``).
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "vipllava"
TASKS = frozenset({"image_to_spatial_features"})
ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
MANIFEST = MANIFESTS[0]
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS}) == 1


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select vipllava with an explicit E2E selector")
    manifest, _ = CASES[case_name]
    exact = manifest["precision"] == "fp32"
    import torch
    from PIL import Image, ImageOps
    from transformers import VipLlavaModel, CLIPImageProcessor

    model_dir = os.environ.get("TRTMC_VIPLLAVA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_vipllava.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = CLIPImageProcessor.from_pretrained(model_dir)
    reference, loading = VipLlavaModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    # Small CPU rounding differences can amplify through the tapped encoder blocks.
    reference.vision_tower.double()
    reference.multi_modal_projector.double()
    pixels = np.random.default_rng(497).integers(0, 256, (336, 336, 3), dtype=np.uint8)
    # Prepare all fixtures on the supported single-image canvas.
    with Image.open(Path(__file__).parent / "data/vehicle.jpeg") as photograph:
        vehicle = ImageOps.fit(photograph.convert("RGB"), (336, 336), Image.Resampling.BICUBIC)
    fixtures = (
        ("seeded-noise", Image.fromarray(pixels)),
        ("flipped-noise", Image.fromarray(pixels[::-1].copy())),
        ("vehicle-photo", vehicle),
    )
    image_paths = {name: tmp_path / f"{name}.png" for name, _ in fixtures}
    for name, image in fixtures:
        image.save(image_paths[name])
    record_evidence(
        "inputs", {"images": list(image_paths.values()), "fixture_names": list(image_paths)}
    )
    atol, rtol = 0.001, 0.0001
    if exact:
        record_evidence("thresholds", {"atol": atol, "rtol": rtol})
    else:
        bounds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        record_evidence("thresholds", bounds)
    for name, image in fixtures:
        result = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                manifest["task"],
                "--image",
                str(image_paths[name]),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"]
        assert tuple(pixel_values.shape) == (1, 3, 336, 336)
        with torch.inference_mode():
            expected = (
                reference.get_image_features(pixel_values=pixel_values.double())
                .pooler_output.reshape(1, 24, 24, 4096)
                .permute(0, 3, 1, 2)
            )
            expected = [expected]
        height, width = pixel_values.shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 1
        for native, features in zip(actual["maps"], expected):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == "image_features"
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 14
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            record_evidence("native", {"fixture": name, "values": values})
            record_evidence("reference", {"fixture": name, "values": features})
            assert np.isfinite(values).all()
            if exact:
                np.testing.assert_allclose(
                    values, features, atol=atol, rtol=rtol, err_msg=f"fixture: {name}"
                )
                continue
            native64, reference64 = values.astype(np.float64), features.astype(np.float64)
            relative = float(np.linalg.norm(native64 - reference64) / np.linalg.norm(reference64))
            cosine = float(
                native64.ravel()
                @ reference64.ravel()
                / (np.linalg.norm(native64) * np.linalg.norm(reference64))
            )
            print(f"VIP-LLaVA {case_name} {name}: relative L2 {relative:.4f}, cosine {cosine:.5f}")
            record_evidence(
                "reference_comparison",
                {
                    "label": f"Image features of {name}",
                    "scope": "independent_reference",
                    "enforced": True,
                    "checks": [
                        {
                            "name": "relative_l2",
                            "scope": "independent_reference",
                            "actual": relative,
                            "operator": "<=",
                            "expected": bounds["relative_l2_max"],
                            "passed": relative <= bounds["relative_l2_max"],
                        },
                        {
                            "name": "cosine",
                            "scope": "independent_reference",
                            "actual": cosine,
                            "operator": ">=",
                            "expected": bounds["cosine_min"],
                            "passed": cosine >= bounds["cosine_min"],
                        },
                    ],
                },
            )
            assert relative <= bounds["relative_l2_max"], (name, relative)
            assert cosine >= bounds["cosine_min"], (name, cosine)
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == 1.0
        assert transform["offset_y"] == transform["offset_x"] == 0.0
        assert transform["coordinates"] == "image_edges"


def _selected(config, case_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(value.split(","))
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(value.split(","))
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )
