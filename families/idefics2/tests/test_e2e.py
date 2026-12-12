# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Idefics2 checkpoint through the native abstract multimodal Task."""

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

MANIFEST = json.loads((Path(__file__).parent / "manifests/idefics2-8b.json").read_text())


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
        if models and not models.intersection({"idefics2", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Idefics2 E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_IDEFICS2_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((320, 320))
    ).copy()
    y, x = np.meshgrid(np.arange(247), np.arange(247), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    return [image, checker, image.copy(), image.copy()]


def check_inputs(root, native_build, tmp_path, processor, images):
    from PIL import Image
    from families.idefics2.model import tokenizer_model

    prompts = [
        "Describe this image.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<s> hi </s>",
        "<unk> <end_of_utterance>",
        "▁ hello",
        "<fake_token_around_image>hello",
        "x<fake_token_around_image>hello",
        "<fake_token_around_image><fake_token_around_image>中文",
    ]
    ids = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    model = tmp_path / "tokenizer.model"
    model.write_bytes(tokenizer_model(root))
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps({"prompts": prompts, "decode": ids}, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "idefics2_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = processor(
            text="<image>" + prompt, images=Image.fromarray(images[0]), return_tensors="pt"
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected
        assert actual["decoded"][i] == processor.tokenizer.decode(ids[i], skip_special_tokens=True)
    rng = np.random.default_rng(411)
    for i, image in enumerate(images[:2] + [rng.integers(0, 256, (63, 63, 3), dtype=np.uint8)]):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "idefics2_preprocess"),
                str(source),
                *map(str, image.shape[:2]),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor.image_processor(images=Image.fromarray(image), return_tensors="pt")[
            "pixel_values"
        ].numpy()
        actual = np.fromfile(destination, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def reference(root, images, case, processor):
    import torch
    from PIL import Image
    from transformers import Idefics2ForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = Idefics2ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for image, prompt in zip(images, case["prompts"]):
            inputs = processor(
                images=Image.fromarray(image), text="<image>" + prompt, return_tensors="pt"
            ).to("cuda")
            # Reuse the upstream connector output while recomputing the causal
            # text prefix. No reference model math or generation policy changes.
            features = model.get_image_features(
                inputs.pixel_values, inputs.pixel_attention_mask
            ).pooler_output
            output = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                image_hidden_states=features,
                use_cache=False,
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
            )
            generated = output[0, inputs.input_ids.shape[1] :].tolist()
            results.append(
                dict(
                    token_ids=generated,
                    text=processor.tokenizer.decode(generated, skip_special_tokens=True),
                )
            )
    del model, inputs, output, features
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import Idefics2Processor
    from families.idefics2.tests.math_check import check_stages

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    binary = Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc")).resolve()
    targets = ["idefics2_e2e", "idefics2_sdk", "idefics2_preprocess", "idefics2_tokenizer"]
    if "TRTMC_BINARY" not in os.environ and not binary.is_file():
        binary = native_build / "trtmc"
    if binary == native_build / "trtmc":
        targets.append("trtmc")
    with evidence_stage("native_helpers"):
        if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
            command = ["cmake", "--build", str(native_build), "--target", *targets]
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
        for path in [binary, *(native_build / name for name in targets)]:
            assert path.is_file() and os.access(path, os.X_OK), f"missing native executable {path}"
    check_stages()
    root = checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == "idefics2"
    assert (runtime / "libtrtmc_model_idefics2.so").is_file()
    processor = Idefics2Processor.from_pretrained(root, use_fast=False)
    images = fixtures()
    assert case["prompt"] == case["prompts"][1]
    np.testing.assert_array_equal(
        np.asarray(Image.open(Path(__file__).parent / case["test_image"]).convert("RGB")), images[1]
    )
    check_inputs(root, native_build, tmp_path, processor, images)
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        expected = reference(root, images, case, processor)
    assert expected[0] == expected[-1] and expected[0]["token_ids"] != expected[1]["token_ids"]
    record_evidence("reference", expected)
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
    requests = []
    for i, (image, prompt) in enumerate(zip(images, case["prompts"])):
        path = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(path)
        requests.append(
            dict(
                file=str(path),
                height=image.shape[0],
                width=image.shape[1],
                prompt=prompt,
                max_new_tokens=case["max_new_tokens"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "idefics2_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    assert actual == expected
    with evidence_stage("sdk"):
        command = [str(native_build / "idefics2_sdk"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        sdk = json.loads(result.stdout.strip().splitlines()[-1])
        assert sdk == expected
        record_evidence("commands", {"argv": command})
        record_evidence("sdk", sdk)
    path = tmp_path / "image.png"
    Image.fromarray(images[0]).save(path)
    with evidence_stage("cli"):
        command = [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(path),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)
