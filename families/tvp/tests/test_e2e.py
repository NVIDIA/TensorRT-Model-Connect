# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public TVP Task against the official checkpoint on the model-card video."""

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
VIDEO_BYTES = 1156824


def _sample_frames(video):
    import cv2

    file = cv2.VideoCapture(str(video))
    assert file.isOpened(), f"cannot open fixture {video}"
    try:
        fps = file.get(cv2.CAP_PROP_FPS)
        count = int(file.get(cv2.CAP_PROP_FRAME_COUNT))
        assert fps > 0 and count >= 48
        indices = np.linspace(0, min(count - 1, fps * 48 / 3 - 1), 48, dtype=int)
        frames = []
        for index in indices:
            file.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = file.read()
            assert ok, f"cannot read frame {index}"
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(frames), indices, fps, count / fps
    finally:
        file.release()


def _reference(checkpoint, frames, queries, duration):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, TvpForVideoGrounding

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    network = TvpForVideoGrounding.from_pretrained(
        checkpoint, local_files_only=True, weights_only=True, attn_implementation="eager"
    ).eval().cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pixels = processor.image_processor(
        [Image.fromarray(frame) for frame in frames], return_tensors="pt"
    )["pixel_values"].cuda()
    result = []
    with torch.inference_mode():
        for query in queries:
            tokens = processor.tokenizer(
                query, truncation=True, padding="max_length", max_length=100, return_tensors="pt"
            ).to("cuda")
            logits = network(
                input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, pixel_values=pixels
            ).logits
            result.append([float(endpoint) * duration for endpoint in logits[0]])
    return np.asarray(result)


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    models = pytestconfig.getoption("--e2e-model")
    selected = pytestconfig.getoption("--e2e-testcase")
    cases = {name.strip() for group in selected for name in group.split(",")} - {""}
    if not (
        case_name in cases
        or not cases and any(
            name in {"tvp", manifest["name"], "all"} for group in models for name in group.split(",")
        )
    ):
        pytest.skip("select tvp with an explicit E2E selector")

    import torch
    from huggingface_hub import snapshot_download

    with evidence_stage("setup"):
        assert torch.cuda.is_available(), "TVP correctness proof requires CUDA"
        assert case["reference_precision"] == "fp32"
        checkpoint = Path(os.environ.get("TRTMC_TVP_CHECKPOINT") or snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        ))
        video = Path(os.environ["TRTMC_TVP_MODEL_DIR"]) / "tvp-demo.mp4"
        assert video.stat().st_size == VIDEO_BYTES
        frames, indices, fps, duration = _sample_frames(video)
        native_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        qualification = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "families/tvp/test_tvp_task"
        raw = tmp_path / "frames.rgb"
        frames.tofile(raw)
        metadata = tmp_path / "frames.json"
        metadata.write_text(json.dumps({
            "height": frames.shape[1], "width": frames.shape[2], "duration": duration,
            "timestamps": (indices / fps).tolist(), "queries": case["queries"],
        }))
        record_evidence("checkpoint", {
            "hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"],
        })
        record_evidence("inputs", {
            "queries": case["queries"], "frame_indices": indices, "duration_seconds": duration,
            "video_bytes": VIDEO_BYTES, "video_url": manifest["external_files"][0]["url"],
        })
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            checkpoint, bundle, "tvp", manifest["task"], manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        ))
    with evidence_stage("native"):
        argv = [str(qualification), str(native_root), str(bundle), str(raw), str(metadata)]
        record_evidence("commands", {"argv": argv})
        completed = subprocess.run(argv, capture_output=True, check=True, text=True, timeout=300)
        actual = np.asarray(json.loads(completed.stdout.splitlines()[-1]))
        record_evidence("native", {"endpoints_seconds": actual})
    with evidence_stage("reference"):
        expected = _reference(checkpoint, frames, case["queries"], duration)
        record_evidence("reference", {"endpoints_seconds": expected})
    with evidence_stage("compare"):
        tolerance = case["absolute_endpoint_error_seconds"]
        errors = np.abs(actual - expected)
        record_evidence("thresholds", {"absolute_endpoint_error_seconds": tolerance})
        record_evidence("compare", {"max_absolute_endpoint_error_seconds": float(errors.max())})
        print(f"TVP_E2E {case_name} max_abs_endpoint_error_s={errors.max():.4f} "
              f"query_gap_s={np.max(np.abs(expected[0] - expected[2])):.4f}")
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
        np.testing.assert_array_equal(actual[0], actual[1])
        assert np.max(np.abs(expected[0] - expected[2])) > tolerance
