# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Idefics2 checkpoint through the native abstract multimodal Task.

The FP32 bundle must reproduce the Transformers FP32 greedy tokens and text
exactly. A 16-bit or quantized bundle (``precision`` other than fp32 in its
manifest) must give native tokens that the Transformers FP32 model, forced
through them, ranks within ``near_tie_logit_tolerance`` of its top logit, and
its plans must stay within ``teacher_forced_kl_mean`` of the FP32 model on a
teacher-forced passage (``thresholds/<case>.json``).
"""

import gc
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = next(m for m in MANIFESTS if m["name"] == "idefics2-8b")
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS}) == 1
# Teacher-forced passage for the plan KL check of 16-bit and quantized bundles.
PASSAGE = (
    "The photograph was taken on a quiet afternoon. In the foreground there is a small "
    "vehicle parked near the edge of the road, and behind it a row of trees casts long "
    "shadows across the pavement. The colors are muted, and the light suggests that the "
    "sun is low in the sky."
)
PASSAGE_TOKENS = 48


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
        if models and not models.intersection({"idefics2", manifest["name"], case["name"]}):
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


def forced_reference(root, images, case, processor, native):
    """FP32 Transformers logit gaps of the native tokens and FP32 log-probabilities of the
    teacher-forced passage after the first image and prompt."""
    import torch
    from PIL import Image
    from transformers import Idefics2ForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Idefics2ForConditionalGeneration.from_pretrained(
        root, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    gaps, passage = [], None
    with torch.inference_mode():
        for i, (image, prompt, result) in enumerate(zip(images, case["prompts"], native)):
            inputs = processor(
                images=Image.fromarray(image), text="<image>" + prompt, return_tensors="pt"
            ).to("cuda")
            features = model.get_image_features(
                inputs.pixel_values, inputs.pixel_attention_mask
            ).pooler_output
            start = inputs.input_ids.shape[1]
            tokens = result["token_ids"]
            ids = torch.cat([inputs.input_ids, torch.tensor([tokens], device="cuda")], 1)
            logits = (
                model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), image_hidden_states=features
                )
                .logits[0, start - 1 : start - 1 + len(tokens)]
                .float()
            )
            logits[:, 32000:32002] = -float("inf")
            chosen = logits.gather(1, torch.tensor(tokens, device="cuda")[:, None])[:, 0]
            gaps += (logits.max(1).values - chosen).tolist()
            if i == 0:
                forced = processor.tokenizer(" " + PASSAGE, add_special_tokens=False).input_ids
                forced = forced[:PASSAGE_TOKENS]
                ids = torch.cat([inputs.input_ids, torch.tensor([forced], device="cuda")], 1)
                logits = (
                    model(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        image_hidden_states=features,
                    )
                    .logits[0, start - 1 : start - 1 + len(forced)]
                    .float()
                )
                logits[:, 32000:32002] = -float("inf")
                passage = dict(
                    ids=inputs.input_ids[0].tolist(),
                    forced=forced,
                    pixels=inputs.pixel_values[0].float().cpu(),
                    log_probs=torch.log_softmax(logits, -1).cpu(),
                )
    del model, inputs, features, logits
    gc.collect()
    torch.cuda.empty_cache()
    return gaps, passage


def read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def plan_kl(bundle, passage):
    """Mean KL(Transformers FP32 || bundle plans) along the teacher-forced passage.

    The bundle's plans run like the native runtime: five vision crops, then one
    text call per position over the 512-token sequence.
    """
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    stream = torch.cuda.Stream()

    def plan(name):
        engine = runtime.deserialize_cuda_engine(read_section(bundle, name))
        context = engine.create_execution_context()
        buffers = {}
        for index in range(engine.num_io_tensors):
            tensor = engine.get_tensor_name(index)
            dtype = {trt.float32: torch.float32, trt.int32: torch.int32}[
                engine.get_tensor_dtype(tensor)
            ]
            shape = tuple(engine.get_tensor_shape(tensor))
            buffers[tensor] = torch.zeros(shape, dtype=dtype, device="cuda")
            context.set_tensor_address(tensor, buffers[tensor].data_ptr())

        def run(**inputs):
            for key, value in inputs.items():
                buffers[key].copy_(value.reshape(buffers[key].shape))
            torch.cuda.synchronize()  # the copies run on the default stream
            assert context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            return buffers

        return engine, context, run

    *vision_plan, vision = plan("vision.plan")
    features = torch.cat(
        [
            vision(pixel_values=crop[None].cuda())["image_features"].clone().reshape(64, -1)
            for crop in passage["pixels"]
        ]
    )
    *text_plan, text = plan("text.plan")
    ids = passage["ids"]
    positions = torch.zeros(512, dtype=torch.int32)
    image_rows = [i for i, token in enumerate(ids) if token == 32001]
    positions[image_rows] = torch.arange(len(image_rows), dtype=torch.int32)
    kls = []
    for step, reference in enumerate(passage["log_probs"]):
        sequence = ids + passage["forced"][:step]
        tokens = torch.zeros(512, dtype=torch.int32)
        tokens[: len(sequence)] = torch.tensor(sequence, dtype=torch.int32)
        logits = (
            text(
                input_ids=tokens.cuda(),
                image_indices=positions.cuda(),
                image_features=features,
                last_index=torch.tensor([len(sequence) - 1], dtype=torch.int32).cuda(),
            )["logits"]
            .reshape(-1)
            .float()
            .cpu()
        )
        logits[32000:32002] = -float("inf")
        assert torch.isfinite(logits[:32000]).all()
        log_probs = torch.log_softmax(logits, -1)
        valid = torch.isfinite(reference)
        kls.append(float((reference[valid].exp() * (reference[valid] - log_probs[valid])).sum()))
    del vision_plan, text_plan, features
    torch.cuda.empty_cache()
    return float(np.mean(kls))


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import Idefics2Processor
    from families.idefics2.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    exact = manifest["precision"] == "fp32"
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
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "quantization": manifest.get("quantization"),
        },
    )
    if exact:
        with evidence_stage("reference"):
            expected = reference(root, images, case, processor)
        assert expected[0] == expected[-1] and expected[0]["token_ids"] != expected[1]["token_ids"]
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
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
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
    if exact:
        assert actual == expected
    else:
        expected = actual
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        record_evidence("thresholds", thresholds)
        assert actual[0] == actual[-1]
        with evidence_stage("reference"):
            gaps, passage = forced_reference(root, images, case, processor, actual)
        with evidence_stage("teacher_forced"):
            kl = plan_kl(bundle, passage)
        checks = [
            (
                "largest_gap",
                "Largest FP32 logit gap of a native token",
                max(gaps),
                thresholds["near_tie_logit_tolerance"],
            ),
            (
                "teacher_forced_kl",
                "Plan KL to FP32 on a teacher-forced passage",
                kl,
                thresholds["teacher_forced_kl_mean"],
            ),
        ]
        record_evidence(
            "reference_comparison",
            {
                "label": "Native tokens forced through Transformers FP32",
                "scope": "independent_reference",
                "enforced": True,
                "checks": [
                    {
                        "name": name,
                        "label": label,
                        "scope": "independent_reference",
                        "actual": value,
                        "operator": "<=",
                        "expected": bound,
                        "passed": value <= bound,
                    }
                    for name, label, value, bound in checks
                ],
            },
        )
        print(f"Idefics2 {case_name}: largest gap {max(gaps):.4f}, plan KL {kl:.5f}")
        for name, _, value, bound in checks:
            assert value <= bound, {name: value, "bound": bound}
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
