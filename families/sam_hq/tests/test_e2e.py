# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint -> bundle -> native task -> independent CPU reference."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_allclose_comparison, record_evidence

FAMILY = "sam_hq"
TASKS = frozenset({"image_to_spatial_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/sam-hq-base.json").read_text())


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select sam_hq with an explicit E2E selector")
    record_evidence("inputs", {"manifest": MANIFEST})
    import torch
    from PIL import Image
    from transformers import SamHQModel, SamImageProcessor

    model_dir = os.environ.get("TRTMC_SAM_HQ_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary, runtime = Path(os.environ["TRTMC_BINARY"]), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_sam_hq.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=Path(model_dir),
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    torch.set_num_threads(4)
    processor = SamImageProcessor.from_pretrained(model_dir)
    reference, loading = SamHQModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()
    generator = np.random.default_rng(465)
    for index, side in enumerate((173, 1024)):
        source = generator.integers(0, 256, (side, side, 3), dtype=np.uint8)
        image = Image.fromarray(source)
        path = tmp_path / f"input-{index}.png"
        image.save(path)
        record_evidence("inputs", {"image": path, "sample_index": index})
        record_evidence("native", None)
        record_evidence("reference", None)
        record_evidence("views", [])
        result = subprocess.run(
            [
                str(binary),
                "extract-features",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                MANIFEST["task"],
                "--image",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        actual = json.loads(result.stdout)
        if evidence_enabled():
            try:
                maps = {
                    item["name"]: np.asarray(item["values"], dtype=np.float32).reshape(item["shape"])
                    for item in actual["maps"]
                }
                record_evidence("native", {"features": maps.pop("image_embeddings"), **maps})
            except (KeyError, TypeError, ValueError):
                record_evidence("native", actual)
        inputs = processor(images=image, return_tensors="pt", input_data_format="channels_last")
        assert tuple(inputs["pixel_values"].shape) == (1, 3, 1024, 1024)
        with torch.inference_mode():
            outputs = reference.vision_encoder(inputs["pixel_values"])
            expected = [
                outputs.last_hidden_state,
                outputs.intermediate_embeddings[0].permute(0, 3, 1, 2),
            ]
        record_evidence("reference", {"features": expected[0][0], "early_features": expected[1][0]})
        height, width = inputs["pixel_values"].shape[-2:]
        assert actual["processed_image_height"] == height
        assert actual["processed_image_width"] == width
        assert len(actual["maps"]) == len(expected) == 2
        for name, native, features in zip(
            ("image_embeddings", "early_features"), actual["maps"], expected
        ):
            features = features.numpy()[0]
            assert native["shape"] == list(features.shape)
            assert native["name"] == name
            assert native["axes"] == ["channel", "y", "x"]
            assert native["stride_y"] == native["stride_x"] == 16
            values = np.asarray(native["values"], dtype=np.float32).reshape(features.shape)
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values, features, atol=0.001, rtol=0.0001)
            record_allclose_comparison(
                f"{name} for image {index}", values, features, atol=0.001, rtol=0.0001
            )
        transform = actual["source_to_processed"]
        assert transform["scale_y"] == transform["scale_x"] == pytest.approx(1024 / side)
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
