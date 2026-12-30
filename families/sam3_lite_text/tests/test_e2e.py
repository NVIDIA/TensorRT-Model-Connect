# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Sam3LiteText checkpoint through the native abstract multimodal Task."""

import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    for manifest, case in CASES.values():
        if models and not models.intersection({"sam3_lite_text", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Sam3LiteText E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(manifest):
    if path := os.environ.get("TRTMC_SAM3_LITE_TEXT_MODEL_DIR"):
        root = Path(path)
        return root, {"model_dir": str(root), "source": "local_override"}
    from huggingface_hub import snapshot_download

    repo_id, revision = manifest["hf_id"], manifest["hf_revision"]
    root = Path(snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True))
    return root, {
        "model_dir": str(root),
        "source": "hub_snapshot",
        "hf_id": repo_id,
        "hf_revision": revision,
    }


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).parent / "data/car.jpeg")
        .convert("RGB")
        .resize((1008, 1008), Image.Resampling.BILINEAR)
    ).copy()
    y, x = np.meshgrid(np.arange(1008), np.arange(1008), indexing="ij")
    checker = np.stack(
        [((x // 47 + y // 47) % 2) * 220 + 16, (x * 3) % 256, (y * 5) % 256], -1
    ).astype(np.uint8)
    return [image, image.copy(), checker, image.copy()]


def check_inputs(root, native_build, tmp_path, processor):
    prompts = [
        "car",
        "sky",
        "red car",
        "an electric car",
        "A WHITE CAR",
        " a  car ",
        "car\n sky\troad",
        "person traffic light",
    ]
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(prompts))
    p = subprocess.run(
        [str(native_build / "sam3_lite_text_tokenizer"), str(root / "tokenizer.json"), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(p.stdout)
    assert len(actual) == len(prompts)
    for text, ids in zip(prompts, actual):
        assert ids == processor.tokenizer(text, add_special_tokens=True).input_ids


def reference(root, processor, images, manifest, case, tmp_path):
    import torch
    from PIL import Image
    from safetensors.numpy import load_file
    from transformers import Sam3LiteTextModel

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = Sam3LiteTextModel.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=manifest["trust_remote_code"],
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["mismatched_keys"]
        and not info["error_msgs"]
        and not info["unexpected_keys"]
    )
    raw = load_file(str(root / "model.safetensors"))
    state = model.state_dict()
    assert raw.keys() == state.keys()
    for name, value in raw.items():
        np.testing.assert_array_equal(value, state[name].detach().numpy())
    del raw, state
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, (image, prompt) in enumerate(zip(images, case["prompts"])):
            inputs = processor(
                images=Image.fromarray(image),
                text=prompt,
                return_tensors="pt",
            ).to("cuda")
            assert inputs.input_ids.shape == (1, 32) and inputs.pixel_values.shape == (
                1,
                3,
                1008,
                1008,
            )
            output = model(
                pixel_values=inputs.pixel_values,
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
            )
            result = processor.post_process_instance_segmentation(
                output,
                threshold=case["score_threshold"],
                mask_threshold=case["mask_threshold"],
                target_sizes=[(1008, 1008)],
            )[0]
            masks = result["masks"].cpu().numpy().astype(np.bool_)
            if masks.shape[0] == 0:
                masks = masks.reshape(0, 1008, 1008)
            path = tmp_path / f"reference-masks-{i}.npy"
            np.save(path, masks)
            results.append(
                dict(
                    mask_file=path,
                    iou_scores=result["scores"].cpu().tolist(),
                    boxes=result["boxes"].cpu().numpy().reshape(-1).tolist(),
                    num_masks=masks.shape[0],
                    height=1008,
                    width=1008,
                )
            )
    del model, inputs, output, result
    gc.collect()
    torch.cuda.empty_cache()
    return results


def compare(actual, expected, case, cli=False):
    assert (
        actual["num_masks"] == expected["num_masks"]
        and actual["height"] == expected["height"] == 1008
        and actual["width"] == expected["width"] == 1008
    )
    np.testing.assert_allclose(
        actual["iou_scores"],
        expected["iou_scores"],
        atol=case["score_atol"],
        rtol=case["score_rtol"],
    )
    np.testing.assert_allclose(
        np.asarray(actual["boxes"]).reshape(-1), expected["boxes"], atol=case["box_atol"], rtol=0
    )
    masks = (
        np.asarray(actual["masks"], np.float32).reshape(-1, 1008, 1008)
        if cli
        else np.fromfile(actual["mask_file"], np.float32).reshape(-1, 1008, 1008)
    )
    assert np.isfinite(masks).all() and np.isin(masks, [0, 1]).all()
    wanted = np.load(expected["mask_file"])
    assert masks.shape == wanted.shape
    if len(masks):
        observed = masks.astype(np.bool_)
        intersection = np.logical_and(observed, wanted).sum((1, 2))
        union = np.logical_or(observed, wanted).sum((1, 2))
        iou = np.divide(
            intersection, union, out=np.ones(len(union), dtype=np.float64), where=union != 0
        )
        print("mask IoU", iou.tolist(), flush=True)
        assert np.all(iou >= case["mask_iou_min"])


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import Sam3Processor
    from families.sam3_lite_text.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    root, checkpoint_evidence = checkpoint(manifest)
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    cli = Path(os.environ["TRTMC_BINARY"])
    assert cli.is_file()
    assert (runtime / "libtrtmc_model_sam3_lite_text.so").is_file()
    assert resolve_family(load_model_metadata(root))[0] == "sam3_lite_text"
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "sam3_lite_text_e2e", "sam3_lite_text_tokenizer",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    small = tmp_path / "small"
    small.mkdir()
    with evidence_stage("reference_math"):
        check_stages(small)
    processor = Sam3Processor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    check_inputs(root, native_build, tmp_path, processor)
    images = fixtures()
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence("checkpoint", checkpoint_evidence)
    with evidence_stage("reference"):
        expected = reference(root, processor, images, manifest, case, tmp_path)
    assert (
        expected[0]["num_masks"] > 0
        and expected[0]["boxes"] == expected[-1]["boxes"]
        and expected[0]["iou_scores"] == expected[-1]["iou_scores"]
    )
    assert np.array_equal(np.load(expected[0]["mask_file"]), np.load(expected[-1]["mask_file"]))
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, (image, prompt) in enumerate(zip(images, case["prompts"])):
        p = tmp_path / f"image-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(p)
        requests.append(dict(file=str(p), prompt=prompt))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    mask_dir = tmp_path / "native-masks"
    mask_dir.mkdir()
    with evidence_stage("native"):
        command = [
            str(native_build / "sam3_lite_text_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(mask_dir),
        ]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(p.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    record_evidence("native", [{**item, "mask_file": Path(item["mask_file"])} for item in actual])
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        compare(a, b, case)
    assert (
        actual[0]["boxes"] == actual[-1]["boxes"]
        and actual[0]["iou_scores"] == actual[-1]["iou_scores"]
    )
    assert np.array_equal(
        np.fromfile(actual[0]["mask_file"], np.float32),
        np.fromfile(actual[-1]["mask_file"], np.float32),
    )
    image = tmp_path / "image.png"
    Image.fromarray(images[0]).save(image)
    with evidence_stage("cli"):
        command = [
            str(cli),
            "segment-prompted",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image),
            "--prompt",
            case["prompts"][0],
        ]
        p = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        compare(json.loads(p.stdout.strip().splitlines()[-1]), expected[0], case, cli=True)
        record_evidence("commands", dict(argv=command))
