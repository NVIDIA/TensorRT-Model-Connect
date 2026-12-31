# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native Shap-E mesh generation with the official Diffusers pipeline."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from tensorrt_model_connect.build import BuildRequest, build

from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _noise(seed):
    rng = np.random.RandomState(seed)
    uniform = (rng.randint(0, 2**32, size=(1024 * 1024 // 2, 2), dtype=np.uint32) + 0.5) / 2**32
    radius = np.sqrt(-2 * np.log(uniform[:, 0]))
    angle = 2 * np.pi * uniform[:, 1]
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1).astype(np.float32)


def _reference(checkpoint, case):
    import torch
    from diffusers import ShapEPipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = ShapEPipeline.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=False
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    latents = torch.from_numpy(_noise(case["seed"])).reshape(1, -1).cuda()
    mesh = pipeline(
        case["prompt"],
        latents=latents,
        num_inference_steps=case["steps"],
        guidance_scale=case["guidance_scale"],
        output_type="mesh",
    ).images[0]
    return {
        "vertices": mesh.verts.float().cpu().numpy(),
        "faces": mesh.faces.cpu().numpy(),
        "colors": np.stack([mesh.vertex_channels[channel].float().cpu().numpy()
                            for channel in ("R", "G", "B")], axis=-1),
    }


def _native(qualification, runtime, bundle, case, root):
    spec = root / "request.json"
    spec.write_text(json.dumps(case))
    argv = [str(qualification), str(runtime), str(bundle), str(spec), str(root)]
    record_evidence("commands", {"argv": argv})
    subprocess.run(argv, check=True, timeout=300)
    return {
        "vertices": np.fromfile(root / "vertices.f32", dtype=np.float32).reshape(-1, 3),
        "faces": np.fromfile(root / "faces.u32", dtype=np.uint32).reshape(-1, 3),
        "colors": np.fromfile(root / "colors.f32", dtype=np.float32).reshape(-1, 3),
    }


def _surface_area(mesh):
    triangle = mesh["vertices"][mesh["faces"]]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    return float(np.linalg.norm(normal, axis=1).astype(np.float64).sum() * 0.5)


def _assert_mesh(mesh):
    vertices, faces, colors = (mesh[key] for key in ("vertices", "faces", "colors"))
    assert len(vertices) > 1000 and len(faces) > 1000, "expected a nonempty detailed mesh"
    assert np.isfinite(vertices).all() and (np.abs(vertices) <= 1).all()
    assert colors.shape == vertices.shape and ((colors >= 0) & (colors <= 1)).all()
    assert (faces >= 0).all() and (faces < len(vertices)).all()
    assert np.all(faces[:, 0] != faces[:, 1])
    assert np.all(faces[:, 0] != faces[:, 2])
    assert np.all(faces[:, 1] != faces[:, 2])


def _compare(actual, expected, case):
    from scipy.spatial import cKDTree

    _assert_mesh(actual)
    _assert_mesh(expected)
    distance, indices = cKDTree(expected["vertices"]).query(actual["vertices"])
    reverse, _ = cKDTree(actual["vertices"]).query(expected["vertices"])
    area = _surface_area(expected)
    measures = {
        "max_vertex_distance": float(max(distance.max(), reverse.max())),
        "max_mean_vertex_distance": float(max(distance.mean(), reverse.mean())),
        "max_color_mean_error": float(np.abs(actual["colors"] - expected["colors"][indices]).mean()),
        "max_relative_surface_area_error": abs(_surface_area(actual) - area) / area,
        "max_relative_face_count_error": abs(len(actual["faces"]) / len(expected["faces"]) - 1),
    }
    thresholds = {name: case[name] for name in measures}
    record_evidence("thresholds", thresholds)
    record_evidence("compare", measures)
    for name, value in measures.items():
        assert value <= thresholds[name], f"{name} was {value:g}, limit {thresholds[name]:g}"


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    models, cases = (
        {name.strip() for group in pytestconfig.getoption(option) for name in group.split(",")}
        for option in ("--e2e-model", "--e2e-testcase")
    )
    if not (case_name in cases or not cases and models & {"shap_e", "shap-e", "all"}):
        pytest.skip("select shap_e with an explicit E2E selector")

    import torch
    from huggingface_hub import snapshot_download

    manifest, case = CASES[case_name]
    with evidence_stage("setup"):
        assert torch.cuda.is_available(), "Shap-E correctness proof requires CUDA"
        assert case["reference_precision"] == "fp32"
        checkpoint = Path(os.environ.get("TRTMC_SHAP_E_CHECKPOINT") or snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        ))
        native_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        qualification = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "families/shap_e/test_shap_e_task"
        record_evidence("checkpoint", {
            "hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        })
        record_evidence("inputs", {
            key: case[key] for key in ("prompt", "seed", "steps", "guidance_scale")
        })
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            checkpoint, bundle, "shap_e", manifest["task"], manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        ))
    with evidence_stage("native"):
        actual = _native(qualification, native_root, bundle, case, tmp_path)
        record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _reference(checkpoint, case)
        record_evidence("reference", expected)
    with evidence_stage("compare"):
        _compare(actual, expected, case)
