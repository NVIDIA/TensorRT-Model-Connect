# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Granite4Vision checkpoint through the native abstract multimodal Task."""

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

MANIFEST = json.loads((Path(__file__).parent / "manifests/granite-vision-4.1-4b.json").read_text())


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
        if models and not models.intersection({"granite4_vision", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = (
            [] if selected else [pytest.mark.skip(reason="select Granite4Vision E2E explicitly")]
        )
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_GRANITE4_VISION_MODEL_DIR"):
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
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((384, 384))
    ).copy()
    y, x = np.meshgrid(np.arange(384), np.arange(384), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    return [image, checker, image.copy(), image.copy()]


def formatted_prompt(processor, prompt):
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        add_generation_prompt=True,
        tokenize=False,
    )


def check_inputs(root, native_build, tmp_path, processor, images):
    from PIL import Image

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
    model = tmp_path / "tokenizer.json"
    model.write_text(processor.tokenizer.backend_tokenizer.to_str())
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps({"prompts": prompts, "decode": ids}, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "granite4_vision_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = processor(
            text=formatted_prompt(processor, prompt),
            images=Image.fromarray(images[0]),
            return_tensors="np",
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected
        assert actual["decoded"][i] == processor.tokenizer.decode(ids[i], skip_special_tokens=True)
    rng = np.random.default_rng(411)
    for i, image in enumerate(images[:2] + [rng.integers(0, 256, (384, 384, 3), dtype=np.uint8)]):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "granite4_vision_preprocess"),
                str(source),
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        expected = processor.image_processor(images=Image.fromarray(image), return_tensors="np")[
            "pixel_values"
        ]
        actual = np.fromfile(destination, np.float32).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def reference(root, images, case, processor):
    import torch
    from PIL import Image
    from transformers import Granite4VisionForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = Granite4VisionForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    from families.granite4_vision.model import load_weights

    raw = load_weights(root)
    state = model.state_dict()
    assert set(raw) == set(state) - {"lm_head.weight"}
    for name, value in raw.items():
        np.testing.assert_array_equal(value.astype(np.float32), state[name].detach().numpy())
    np.testing.assert_array_equal(
        state["lm_head.weight"].detach().numpy(),
        state["model.language_model.embed_tokens.weight"].detach().numpy(),
    )
    del raw, state
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for image, prompt in zip(images, case["prompts"]):
            inputs = processor(
                images=Image.fromarray(image),
                text=formatted_prompt(processor, prompt),
                return_tensors="pt",
            ).to("cuda")
            # Reuse the upstream connector output while recomputing the causal
            # text prefix. No reference model math or generation policy changes.
            features = model.get_image_features(inputs.pixel_values, inputs.image_sizes)
            output = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                mm_encoder_outputs={"image": features},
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


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    targets = ["granite4_vision_e2e"]
    if override := os.environ.get("TRTMC_BINARY"):
        binary = Path(override).resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), f"missing native CLI: {binary}"
    elif runtime != build_dir and (runtime / "trtmc").is_file() and os.access(runtime / "trtmc", os.X_OK):
        binary = runtime / "trtmc"
    else:
        binary = build_dir / "trtmc"
        targets.append("trtmc")
    if (build_dir / "CMakeCache.txt").is_file() and os.access(build_dir, os.W_OK):
        command = ["cmake", "--build", str(build_dir), "--target", *targets]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    assert binary.is_file() and os.access(binary, os.X_OK), f"missing native CLI: {binary}"
    for name in ("granite4_vision_e2e", "granite4_vision_preprocess", "granite4_vision_tokenizer"):
        target = build_dir / name
        assert target.is_file() and os.access(target, os.X_OK), f"missing native helper: {target}"
    return runtime, binary, build_dir


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import Granite4VisionProcessor
    from families.granite4_vision.tests.math_check import check_stages

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    runtime, binary, native_build = _native_paths()
    check_stages()
    root = checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == "granite4_vision"
    assert (runtime / "libtrtmc_model_granite4_vision.so").is_file()
    processor = Granite4VisionProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    images = fixtures()
    assert case["prompt"] == case["prompts"][1]
    with Image.open(Path(__file__).parent / case["image_path"]) as benchmark_image:
        np.testing.assert_array_equal(np.asarray(benchmark_image.convert("RGB")), images[1])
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
        command = [str(native_build / "granite4_vision_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    assert actual == expected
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
