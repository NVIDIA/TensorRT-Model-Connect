# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned GLM-4.1V checkpoint through the native abstract multimodal Task.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 and quantized
bundles, whose rounding can flip a near tie) passes when every native token is within that margin
of the FP32 model's largest logit given the same image and the bundle's own earlier tokens, the
image features keep ``vision_cosine_min`` cosine similarity, and the text engine's
teacher-forced KL divergence from the FP32 model on the FP32 greedy tokens stays below
``teacher_forced_kl_mean``.
"""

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
from tools.variant_coverage import covers_variant

MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision and quantization.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["glm4.1v-9b-thinking"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
IMAGE_TOKEN = 151343


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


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
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    parameters = []
    for name, manifest in OWNER.items():
        case = {"name": name}
        if variant is not None and _variant(manifest) != variant:
            continue
        if models and not models.intersection({"glm4v", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select GLM-4.1V E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_GLM4V_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def processor_for(root):
    from transformers import AutoTokenizer, Glm4vImageProcessor, Glm4vVideoProcessor, Glm4vProcessor

    return Glm4vProcessor(
        image_processor=Glm4vImageProcessor.from_pretrained(root),
        tokenizer=AutoTokenizer.from_pretrained(root, trust_remote_code=False),
        video_processor=Glm4vVideoProcessor.from_pretrained(root),
    )


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((224, 224))
    ).copy()
    y, x = np.meshgrid(np.arange(224), np.arange(224), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    return [image, checker, image.copy(), image.copy()]


def check_inputs(root, native_build, tmp_path, processor, images):
    from PIL import Image
    from types import SimpleNamespace
    from transformers import Glm4vConfig
    from transformers.models.glm4v.modeling_glm4v import Glm4vModel
    from families.glm4v.model import runtime_tokenizer

    shim = SimpleNamespace(config=Glm4vConfig.from_pretrained(root))
    shim.get_vision_position_ids = lambda *a, **k: Glm4vModel.get_vision_position_ids(shim, *a, **k)

    prompts = [
        "Describe this image.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<think>think</think>",
        "[gMASK]<sop>",
        "0123456789012345",
        "we're I'LL you've She's",
        "!?.\n\n",
        "x<answer>42</answer>y",
    ]
    decode_ids = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    # Include individual byte pieces to exercise replacement of incomplete UTF-8.
    decode_ids.extend([[i] for i in range(256)])
    inputs = tmp_path / "tokenizer-inputs.json"
    tokenizer_file = tmp_path / "effective-tokenizer.json"
    tokenizer_file.write_text(json.dumps(runtime_tokenizer(root)))
    long_prompt = "a" * 100_000
    inputs.write_text(
        json.dumps(
            {"prompts": prompts, "decode": decode_ids, "raw_prompts": [long_prompt]},
            ensure_ascii=False,
        )
    )
    result = subprocess.run(
        [str(native_build / "glm4v_tokenizer"), str(tokenizer_file), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    assert actual["raw_ids"] == [processor.tokenizer.encode(long_prompt, add_special_tokens=False)]
    for i, prompt in enumerate(prompts):
        for chat in (False, True):
            text = "<|begin_of_image|><|image|><|end_of_image|>" + prompt
            if chat:
                text = processor.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = processor(text=text, images=Image.fromarray(images[0]), return_tensors="pt")
            expected = inputs.input_ids[0].tolist()
            assert actual["chat_ids" if chat else "ids"][i] == expected
            positions, _ = Glm4vModel.get_rope_index(
                shim,
                inputs.input_ids,
                inputs.mm_token_type_ids,
                image_grid_thw=inputs.image_grid_thw,
            )
            supplied = np.asarray(actual["chat_positions" if chat else "raw_positions"][i]).reshape(
                3, 256
            )
            np.testing.assert_array_equal(supplied[:, : len(expected)], positions[:, 0].numpy())
    for i, ids in enumerate(decode_ids):
        assert actual["decoded"][i] == processor.tokenizer.decode(ids, skip_special_tokens=True)
    rng = np.random.default_rng(325)
    for i, image in enumerate(images[:2] + [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)]):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "glm4v_preprocess"),
                str(source),
                *map(str, image.shape[:2]),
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


def checkpoint_requests(images, case):
    # Keep the original last repeat and add the raw and system-message routes.
    result = [
        (image, prompt, case["use_chat_template"], "", case["max_new_tokens"])
        for image, prompt in zip(images, case["prompts"], strict=True)
    ]
    result[-1:-1] = [
        (images[0], case["prompts"][0], False, "", 8),
        (images[0], case["prompts"][0], True, "Be concise.", 8),
    ]
    return result


def prompt_text(processor, prompt, chat, system=""):
    if not chat:
        return "<|begin_of_image|><|image|><|end_of_image|>" + prompt
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_reference_model(root):
    import torch
    from transformers import Glm4vForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = Glm4vForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    return model.cuda().eval()


def reference(root, images, case, processor, tmp_path, native=None):
    """FP32 greedy tokens of every request; with ``native`` token lists, also the FP32 logits
    along the greedy tokens and the greedy logit gaps of the native tokens."""
    import torch
    from PIL import Image

    model = load_reference_model(root)
    expected, features, gaps = [], [], []
    with torch.inference_mode():
        for i, (image, prompt, chat, system, limit) in enumerate(checkpoint_requests(images, case)):
            text = prompt_text(processor, prompt, chat, system)
            inputs = processor(images=Image.fromarray(image), text=text, return_tensors="pt").to(
                "cuda"
            )
            visual = model.get_image_features(
                inputs.pixel_values, inputs.image_grid_thw
            ).pooler_output[0]
            visual = visual.cpu().numpy()[None]
            assert np.isfinite(visual).all() and visual.std() > 0.01
            features.append(visual)
            output = model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                use_cache=False,
                suppress_tokens=[IMAGE_TOKEN],
                output_logits=native is not None,
                return_dict_in_generate=True,
            )
            prompt_ids = inputs.input_ids[0].tolist()
            ids = output.sequences[0, len(prompt_ids) :].tolist()
            expected.append(
                dict(token_ids=ids, text=processor.tokenizer.decode(ids, skip_special_tokens=True))
            )
            saved = dict(features=visual, pixels=inputs.pixel_values.cpu().numpy())
            if native is not None:
                saved["prompt"] = np.asarray(prompt_ids)
                saved["logits"] = torch.stack(output.logits)[:, 0].float().cpu().numpy()
                gaps.append(native_gaps(model, inputs, native[i]))
            np.savez(tmp_path / f"reference-vision-{i}.npz", **saved)
    assert np.max(np.abs(features[0] - features[1])) > 0.01
    del model, inputs, output, visual, features
    gc.collect()
    torch.cuda.empty_cache()
    return expected, gaps


def native_gaps(model, inputs, tokens):
    """Per native token: the FP32 model's largest logit minus that token's logit, given the
    same image and prompt and the native earlier tokens."""
    import torch

    length = inputs.input_ids.shape[1]
    # The last native token is never fed back.
    extra = torch.tensor([tokens[:-1]], dtype=inputs.input_ids.dtype, device="cuda")
    ids = torch.cat([inputs.input_ids, extra], 1)
    types = torch.cat([inputs.mm_token_type_ids, torch.zeros_like(extra)], 1)
    logits = (
        model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            mm_token_type_ids=types,
            pixel_values=inputs.pixel_values,
            image_grid_thw=inputs.image_grid_thw,
            use_cache=False,
        )
        .logits[0, length - 1 :]
        .float()
    )
    logits[:, IMAGE_TOKEN] = -float("inf")
    chosen = logits.gather(1, torch.tensor(tokens, device="cuda")[:, None])[:, 0]
    return (logits.max(1).values - chosen).tolist()


def engine_inputs(prompt, generated):
    """Text engine inputs of one request, as the native runtime builds them."""
    ids = list(prompt) + list(generated)
    capacity = MANIFEST["max_sequence_length"]
    padded = np.full((1, capacity), 151329, np.int32)
    padded[0, : len(ids)] = ids
    indices = np.zeros((1, capacity), np.int32)
    coordinates = np.zeros((3, capacity), np.int32)
    position, i = 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_TOKEN:
            for j in range(64):
                indices[0, i + j] = j
                coordinates[:, i + j] = (position, position + j // 8, position + j % 8)
            position, i = position + 8, i + 64
        else:
            coordinates[:, i] = position
            position, i = position + 1, i + 1
    return padded, indices, coordinates, len(ids) - 1


def check_engines(bundle, tmp_path, expected, case):
    """Image-feature cosine and teacher-forced text KL of the bundle against the FP32 model."""
    import torch
    from families.glm4v.tests.trt_check import Plan, bundle_plan

    vision_plan, text_plan = Plan(bundle_plan(bundle)), Plan(bundle_plan(bundle, "text.plan"))
    cosines, divergences = [], []
    for i, item in enumerate(expected):
        wanted = dict(np.load(tmp_path / f"reference-vision-{i}.npz"))
        image = vision_plan({"pixel_values": torch.from_numpy(wanted["pixels"])})["image_features"]
        actual = image.numpy().reshape(-1)
        reference = wanted["features"].reshape(-1)
        cosines.append(
            float(actual @ reference / np.linalg.norm(actual) / np.linalg.norm(reference))
        )
        for step, logits in enumerate(wanted["logits"]):
            ids, indices, coordinates, last = engine_inputs(
                wanted["prompt"], item["token_ids"][:step]
            )
            engine = text_plan(
                {
                    "input_ids": torch.from_numpy(ids),
                    "image_indices": torch.from_numpy(indices),
                    "position_ids": torch.from_numpy(coordinates),
                    "image_features": image,
                    "last_index": torch.tensor([last], dtype=torch.int32),
                },
            )["logits"].reshape(-1)
            assert torch.isfinite(engine).all()
            engine[IMAGE_TOKEN] = -1e9
            logits = torch.from_numpy(logits).clone()
            logits[IMAGE_TOKEN] = -1e9
            p, q = torch.log_softmax(logits, 0), torch.log_softmax(engine, 0)
            divergences.append(float((p.exp() * (p - q)).sum()))
    result = dict(
        vision_cosine_min=min(cosines), teacher_forced_kl_mean=float(np.mean(divergences))
    )
    print(f"{case['name']}: {result}, {len(divergences)} positions")
    return result


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    binary = Path(os.environ.get("TRTMC_BINARY") or runtime / "trtmc").resolve()
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    assert binary.is_file() and os.access(binary, os.X_OK), f"missing native CLI: {binary}"
    if (build_dir / "CMakeCache.txt").is_file() and os.access(build_dir, os.W_OK):
        command = ["cmake", "--build", str(build_dir), "--target", "glm4v_e2e"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    for name in ("glm4v_e2e", "glm4v_preprocess", "glm4v_tokenizer"):
        target = build_dir / name
        assert target.is_file() and os.access(target, os.X_OK), f"missing native helper: {target}"
    return runtime, binary, build_dir


def _check_case(case_name, tmp_path):
    import torch
    from PIL import Image
    from families.glm4v.tests.math_check import check_stages
    from families.glm4v.tests.trt_check import bundle_plan, execute

    case = next(c for c in OWNER[case_name]["testcases"] if c["name"] == case_name)
    manifest = OWNER[case_name]
    exact = "logit_margin" not in case
    assert case["reference_precision"] == "fp32"
    assert exact == (_variant(manifest) == ("fp32", "none"))
    runtime, binary, native_build = _native_paths()
    check_stages()
    root = checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == manifest["family"]
    assert (runtime / "libtrtmc_model_glm4v.so").is_file()
    processor = processor_for(root)
    images = fixtures()
    assert case["prompt"] == case["prompts"][1]
    with Image.open(Path(__file__).parent / case["image_path"]) as sample:
        np.testing.assert_array_equal(np.asarray(sample.convert("RGB")), images[1])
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
            expected, _ = reference(root, images, case, processor, tmp_path)
        assert expected[0] == expected[-1] and all(
            item["text"] and item["token_ids"] for item in expected
        )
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
    if exact:
        with evidence_stage("engine_compare"):
            plan = bundle_plan(bundle)
            for i in range(len(expected)):
                wanted = dict(np.load(tmp_path / f"reference-vision-{i}.npz"))
                actual = execute(plan, {"pixel_values": torch.from_numpy(wanted["pixels"])})[
                    "image_features"
                ].numpy()
                np.testing.assert_allclose(
                    actual, wanted["features"], atol=case["vision_atol"], rtol=case["vision_rtol"]
                )
            del plan
    requests = []
    for i, (image, prompt, chat, system, limit) in enumerate(checkpoint_requests(images, case)):
        path = tmp_path / f"input-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(path)
        requests.append(
            dict(
                file=str(path),
                height=image.shape[0],
                width=image.shape[1],
                prompt=prompt,
                max_new_tokens=limit,
                use_chat_template=chat,
                system=system,
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "glm4v_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    if exact:
        assert actual == expected
    else:
        with evidence_stage("reference"):
            expected, gaps = reference(
                root, images, case, processor, tmp_path, [item["token_ids"] for item in actual]
            )
        record_evidence("reference", expected)
        with evidence_stage("engine_compare"):
            metrics = check_engines(bundle, tmp_path, expected, case)
        _near_greedy(tmp_path, processor, actual, requests, gaps, metrics, case)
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
            "--use-chat-template",
            str(case["use_chat_template"]).lower(),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        # The CLI runs the same bundle as the first native request.
        wanted = expected[0] if exact else actual[0]
        assert cli["token_ids"] == wanted["token_ids"] and cli["text"] == wanted["text"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)


def _near_greedy(tmp_path, processor, actual, requests, gaps, metrics, case):
    """A bf16 or quantized bundle: every native token near the FP32 greedy choice, image
    features and teacher-forced logits close to the FP32 model."""
    eos = {151329, 151336, 151338, 151348}
    largest = max(max(values) for values in gaps)
    checks = {
        "greedy_logit_gap": (largest, "<=", case["logit_margin"]),
        "vision_cosine": (metrics["vision_cosine_min"], ">=", case["vision_cosine_min"]),
        "teacher_forced_kl_mean": (
            metrics["teacher_forced_kl_mean"],
            "<=",
            case["teacher_forced_kl_mean"],
        ),
    }
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps({"logit_gaps": gaps, **metrics}))
    actual_path = tmp_path / "native.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False))
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers FP32 logits on the native tokens",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": operator,
                    "expected": bound,
                    "passed": value <= bound if operator == "<=" else value >= bound,
                }
                for name, (value, operator, bound) in checks.items()
            ],
        },
    )
    print(f"{case['name']}: largest greedy logit gap {largest:.4g}, {metrics}")
    for name, (value, operator, bound) in checks.items():
        assert value <= bound if operator == "<=" else value >= bound, (
            f"{name} {value:.4g} not {operator} {bound}"
        )
    for item, request in zip(actual, requests, strict=True):
        ids = item["token_ids"]
        assert ids and (len(ids) == request["max_new_tokens"] or ids[-1] in eos)
        assert item["text"] == processor.tokenizer.decode(ids, skip_special_tokens=True)
    assert actual[0] == actual[-1]


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_official_checkpoint_bf16_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_official_checkpoint_fp8_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)
