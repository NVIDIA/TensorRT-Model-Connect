# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned D-FINE checkpoint, complete engine and native detection Task parity."""

import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_allclose_comparison, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/dfine-xlarge-obj365.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"dfine", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select D-FINE E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_DFINE_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures(case):
    from PIL import Image

    image = Image.open(Path(__file__).parent / case["test_image"]).convert("RGB")
    images = [
        np.asarray(image).copy(),
        np.asarray(image.resize((379, 721), Image.Resampling.BILINEAR)).copy(),
        np.asarray(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)).copy(),
    ]
    return images + [images[0].copy()]


def check_preprocessing(processor, images, native_build, tmp_path):
    rng = np.random.default_rng(399)
    probes = images[:3] + [
        rng.integers(0, 256, (967, 321, 3), dtype=np.uint8),
        rng.integers(0, 256, (79, 513, 3), dtype=np.uint8),
    ]
    for i, image in enumerate(probes):
        source, target = tmp_path / f"rgb-{i}.f32", tmp_path / f"preprocessed-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "dfine_preprocess"),
                str(source),
                *map(str, image.shape[:2]),
                str(target),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        expected = processor(images=image, return_tensors="pt").pixel_values.numpy()
        actual = np.fromfile(target, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)


def reference(root, images):
    import torch
    from transformers import DFineForObjectDetection, RTDetrImageProcessor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = RTDetrImageProcessor.from_pretrained(root)
    model, info = DFineForObjectDetection.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    for image in images:
        pixels = processor(images=image, return_tensors="pt").pixel_values
        with torch.inference_mode():
            output = model(pixels.cuda())
            detection = processor.post_process_object_detection(
                output, threshold=0.5, target_sizes=[image.shape[:2]]
            )[0]
        results.append(
            {
                "pixels": pixels,
                "logits": output.logits.cpu().numpy(),
                "pred_boxes": output.pred_boxes.cpu().numpy(),
                "scores": detection["scores"].cpu().numpy(),
                "labels": detection["labels"].cpu().numpy(),
                "boxes": detection["boxes"].cpu().numpy(),
            }
        )
    del model, output, detection
    gc.collect()
    torch.cuda.empty_cache()
    return processor, results


def compare_detections(actual, expected, case, label):
    assert len(actual) == len(expected["scores"])
    assert all(actual[i]["score"] >= actual[i + 1]["score"] for i in range(len(actual) - 1))
    unused = set(range(len(expected["scores"])))
    matches = []
    for value in actual:
        choices = [i for i in unused if int(expected["labels"][i]) == value["class_id"]]
        assert choices, "native detector returned an unmatched class"
        index = min(choices, key=lambda i: float(np.abs(expected["boxes"][i] - value["box"]).sum()))
        np.testing.assert_allclose(
            value["box"], expected["boxes"][index], atol=case["pixel_box_atol"], rtol=0
        )
        np.testing.assert_allclose(
            value["score"], expected["scores"][index], atol=case["score_atol"], rtol=0
        )
        unused.remove(index)
        matches.append(index)
    assert not unused
    if matches and evidence_enabled():
        record_allclose_comparison(
            f"{label} detection boxes (pixels)", [item["box"] for item in actual],
            expected["boxes"][matches], atol=case["pixel_box_atol"], rtol=0,
        )
        record_allclose_comparison(
            f"{label} detection scores", [item["score"] for item in actual],
            expected["scores"][matches], atol=case["score_atol"], rtol=0,
        )


def _match_queries(boxes, logits, reference_boxes, reference_logits, case):
    from scipy.optimize import linear_sum_assignment

    assert boxes.shape == reference_boxes.shape
    assert logits.shape == reference_logits.shape
    assert boxes.shape[:2] == logits.shape[:2]
    matches = []
    for actual_box, actual_logit, expected_box, expected_logit in zip(
        boxes, logits, reference_boxes, reference_logits, strict=True
    ):
        # Build admissible edges under the original box and logit tolerances.
        admissible = np.isclose(
            actual_box[:, None, :], expected_box[None, :, :],
            atol=case["boxes_atol"], rtol=case["boxes_rtol"],
        ).all(axis=-1)
        rows, columns = np.nonzero(admissible)
        admissible[rows, columns] = np.isclose(
            actual_logit[rows], expected_logit[columns],
            atol=case["logits_atol"], rtol=case["logits_rtol"],
        ).all(axis=-1)
        rows, columns = linear_sum_assignment(~admissible)
        assert np.all(admissible[rows, columns]), "no one-to-one detection match within tolerance"
        assert np.unique(columns).size == expected_box.shape[0]
        matches.append(columns)
    return np.stack(matches)


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import RTDetrImageProcessor
    from families.dfine.tests.math_check import check_stages
    from families.dfine.tests.trt_check import execute, bundle_plan

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    check_stages(tmp_path)
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "dfine"
    assert (runtime / "libtrtmc_model_dfine.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "dfine_preprocess", "dfine_e2e", "dfine_sdk_c",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    images = fixtures(case)
    record_evidence("inputs", {"manifest": MANIFEST, "case": case, "operation": "batch"})
    if evidence_enabled():
        image_files = []
        for index, image in enumerate(images):
            path = tmp_path / f"batch-input-{index}.png"
            try:
                Image.fromarray(image).save(path)
            except (OSError, ValueError) as error:
                record_evidence("input_preview_error", {"sample": index, "reason": str(error)})
            else:
                image_files.append(path)
        record_evidence("inputs", {"media": image_files})
    check_preprocessing(RTDetrImageProcessor.from_pretrained(root), images, native_build, tmp_path)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        _, expected = reference(root, images)
    record_evidence("reference", [
        {key: item[key] for key in ("boxes", "labels", "scores")} for item in expected
    ])
    assert len(expected[0]["scores"]) > 0
    for i, item in enumerate(expected):
        np.savez(
            tmp_path / f"reference-{i}.npz", **{k: v for k, v in item.items() if k != "pixels"}
        )
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                image_height=MANIFEST["image_height"],
                image_width=MANIFEST["image_width"],
            )
        )
    with evidence_stage("engine_compare"):
        plan = bundle_plan(bundle)
        for item in expected:
            actual = execute(plan, {"pixel_values": item["pixels"]})
            # Close encoder proposal scores can permute decoder queries.
            boxes = actual["pred_boxes"].numpy()
            logits = actual["logits"].numpy()
            reference_boxes = item["pred_boxes"]
            matches = _match_queries(boxes, logits, reference_boxes, item["logits"], case)
            batch = np.arange(boxes.shape[0])[:, None]
            np.testing.assert_allclose(
                logits,
                item["logits"][batch, matches],
                atol=case["logits_atol"],
                rtol=case["logits_rtol"],
            )
            np.testing.assert_allclose(
                boxes,
                reference_boxes[batch, matches],
                atol=case["boxes_atol"],
                rtol=case["boxes_rtol"],
            )
        del plan
    requests = []
    for i, image in enumerate(images):
        source = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        requests.append({"file": str(source), "height": image.shape[0], "width": image.shape[1]})
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "dfine_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
        record_evidence("native", actual)
    assert len(actual) == len(expected)
    for index, (item, wanted, image) in enumerate(zip(actual, expected, images)):
        assert (item["height"], item["width"]) == image.shape[:2]
        compare_detections(item["boxes"], wanted, case, f"Batch image {index}")
    assert actual[0] == actual[-1]
    first = requests[0]
    with evidence_stage("sdk_c"):
        command = [
            str(native_build / "dfine_sdk_c"), str(bundle), str(runtime), first["file"],
            str(first["height"]), str(first["width"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        from_c = json.loads(result.stdout.strip().splitlines()[-1])
        assert (from_c["height"], from_c["width"]) == images[0].shape[:2]
        compare_detections(from_c["boxes"], expected[0], case, "C SDK")
        record_evidence("commands", {"argv": command})
    image_file = tmp_path / "input.png"
    Image.fromarray(images[0]).save(image_file)
    with evidence_stage("cli"):
        record_evidence("inputs", {"operation": "cli", "media": [image_file]})
        record_evidence("native", None)
        record_evidence("reference", {key: expected[0][key] for key in ("boxes", "labels", "scores")})
        command = [
            os.environ["TRTMC_BINARY"],
            "detect",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image_file),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("native", cli)
        boxes = np.asarray(cli["boxes"]).reshape(-1, 4)
        compare_detections(
            [
                {"class_id": label, "score": score, "box": box}
                for label, score, box in zip(cli["classes"], cli["scores"], boxes)
            ],
            expected[0],
            case,
            "CLI",
        )
        record_evidence("commands", {"argv": command})
