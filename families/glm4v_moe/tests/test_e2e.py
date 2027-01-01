# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned GLM-4.5V checkpoint through the native abstract multimodal Task."""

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

MANIFEST = json.loads((Path(__file__).parent / "manifests/glm4.5v.json").read_text())
FP8_MANIFEST = json.loads((Path(__file__).parent / "manifests/glm4.5v-fp8.json").read_text())


def pytest_generate_tests(metafunc):
    if metafunc.function.__name__ == "test_quantized_checkpoint_e2e":
        _parametrize(metafunc, FP8_MANIFEST, "case_name")
        return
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
        if models and not models.intersection({"glm4v_moe", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select GLM-4.5V E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _parametrize(metafunc, manifest, fixture):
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
    for case in manifest["testcases"]:
        if models and not models.intersection({"glm4v_moe", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select GLM-4.5V E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize(fixture, parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_GLM4V_MOE_MODEL_DIR"):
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
    from transformers import Glm4vMoeConfig
    from transformers.models.glm4v_moe.modeling_glm4v_moe import Glm4vMoeModel
    from families.glm4v_moe.model import runtime_tokenizer

    shim = SimpleNamespace(config=Glm4vMoeConfig.from_pretrained(root))
    shim.get_vision_position_ids = lambda *a, **k: Glm4vMoeModel.get_vision_position_ids(
        shim, *a, **k
    )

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
    templates = [
        dict(prompt=text, system_prompt=system, enable_thinking=thinking)
        for text, system, thinking in (
            ("Hi.", "", False),
            ("Name the colors.", "Be concise.", False),
            ("already/nothink", "", False),
            ("中文", "", True),
        )
    ]
    inputs.write_text(
        json.dumps(
            {"prompts": prompts, "decode": decode_ids, "templates": templates}, ensure_ascii=False
        )
    )
    result = subprocess.run(
        [str(native_build / "glm4v_moe_tokenizer"), str(tokenizer_file), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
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
            positions, _ = Glm4vMoeModel.get_rope_index(
                shim,
                inputs.input_ids,
                inputs.mm_token_type_ids,
                image_grid_thw=inputs.image_grid_thw,
            )
            supplied = np.asarray(actual["chat_positions" if chat else "raw_positions"][i]).reshape(
                3, 128
            )
            np.testing.assert_array_equal(supplied[:, : len(expected)], positions[:, 0].numpy())
    for template, supplied in zip(templates, actual["templates"]):
        text = prompt_text(
            processor,
            template["prompt"],
            True,
            template["enable_thinking"],
            template["system_prompt"],
        )
        inputs = processor(text=text, images=Image.fromarray(images[0]), return_tensors="pt")
        assert supplied["ids"] == inputs.input_ids[0].tolist()
        expected_positions, _ = Glm4vMoeModel.get_rope_index(
            shim, inputs.input_ids, inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw
        )
        np.testing.assert_array_equal(
            np.asarray(supplied["positions"]).reshape(3, 128)[:, : inputs.input_ids.shape[1]],
            expected_positions[:, 0].numpy(),
        )
    for i, ids in enumerate(decode_ids):
        assert actual["decoded"][i] == processor.tokenizer.decode(ids, skip_special_tokens=True)
    rejected = tmp_path / "invalid-tokenizer-inputs.json"
    for placeholder in ("<|image|>", "<|video|>"):
        rejected.write_text(
            json.dumps(
                {
                    "prompts": [],
                    "decode": [],
                    "templates": [
                        dict(
                            prompt="Describe the image.",
                            system_prompt=placeholder,
                            enable_thinking=False,
                        )
                    ],
                }
            )
        )
        result = subprocess.run(
            [str(native_build / "glm4v_moe_tokenizer"), str(tokenizer_file), str(rejected)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 1
        assert "inserts its one-image prefix automatically" in result.stderr
    rng = np.random.default_rng(405)
    for i, image in enumerate(images[:2] + [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)]):
        source, destination = tmp_path / f"pre-input-{i}.f32", tmp_path / f"pre-output-{i}.f32"
        (image.astype(np.float32) / np.float32(255)).tofile(source)
        subprocess.run(
            [
                str(native_build / "glm4v_moe_preprocess"),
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


def prompt_text(processor, prompt, chat, thinking=True, system=""):
    if not chat:
        return "<|begin_of_image|><|image|><|end_of_image|>" + prompt
    messages = [dict(role="system", content=system)] if system else []
    messages.append(dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)]))
    return processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def reference(root, images, case, processor, tmp_path):
    import torch
    from PIL import Image
    import transformers
    from transformers import Glm4vMoeForConditionalGeneration

    assert transformers.__version__ == MANIFEST["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = Glm4vMoeForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
        device_map="auto",
        max_memory={0: "140GiB", "cpu": "90GiB"},
        offload_buffers=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    assert not info.get("unexpected_keys")
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.config.get_text_config()._experts_implementation == "grouped_mm"
    model.eval()
    expected, features = [], []
    with torch.inference_mode():
        for i, (image, prompt) in enumerate(zip(images, case["prompts"])):
            text = prompt_text(
                processor,
                prompt,
                case["use_chat_template"][i],
                case["enable_thinking"][i],
                case["system_prompts"][i],
            )
            inputs = processor(images=Image.fromarray(image), text=text, return_tensors="pt").to(
                "cuda"
            )
            visual = model.get_image_features(
                inputs.pixel_values, inputs.image_grid_thw
            ).pooler_output[0]
            visual = visual.float().cpu().numpy()[None]
            assert np.isfinite(visual).all() and visual.std() > 0.01
            features.append(visual)
            np.savez(
                tmp_path / f"reference-vision-{i}.npz",
                features=visual,
                pixels=inputs.pixel_values.cpu().numpy(),
            )
            output = model.generate(
                **inputs,
                max_new_tokens=case["max_new_tokens"][i],
                do_sample=False,
                use_cache=False,
                repetition_penalty=1.0,
                eos_token_id=[151329, 151336, 151338, model.config.image_token_id],
            )
            ids = output[0, inputs.input_ids.shape[1] :].tolist()
            expected.append(
                dict(token_ids=ids, text=processor.tokenizer.decode(ids, skip_special_tokens=True))
            )
    assert np.max(np.abs(features[0] - features[1])) > 0.01
    del model, inputs, output, visual, features
    gc.collect()
    torch.cuda.empty_cache()
    return expected


def check_small_math():
    from families.glm4v_moe.tests.math_check import check_math

    check_math()


def test_official_checkpoint_e2e(case_name, tmp_path):
    import torch
    from PIL import Image
    from families.glm4v_moe.tests.trt_check import bundle_plan
    from families.glm4v_moe.tests.math_check import execute
    import tensorrt as trt

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_glm4v_moe.so").is_file()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime)))
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "glm4v_moe_tokenizer",
        "glm4v_moe_preprocess",
        "glm4v_moe_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math()
    processor = processor_for(root)
    images = fixtures()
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
        expected = reference(root, images, case, processor, tmp_path)
    assert expected[0] == expected[-1] and all(item["token_ids"] for item in expected)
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
    with evidence_stage("engine_compare"):
        plan = bundle_plan(bundle)
        logger = trt.Logger(trt.Logger.ERROR)
        trt_runtime = trt.Runtime(logger)
        engine = trt_runtime.deserialize_cuda_engine(plan)
        assert engine
        context = engine.create_execution_context()
        for i in range(len(images)):
            wanted = dict(np.load(tmp_path / f"reference-vision-{i}.npz"))
            actual = (
                execute(engine, context, {"pixel_values": torch.from_numpy(wanted["pixels"])})[
                    "image_features"
                ]
                .float()
                .numpy()
            )
            features = wanted["features"]
            np.testing.assert_allclose(
                actual, features, atol=case["vision_atol"], rtol=case["vision_rtol"]
            )
            relative_rms = np.linalg.norm(actual - features) / np.linalg.norm(features)
            assert relative_rms <= case["vision_max_relative_rms"], (
                f"Vision image {i} relative RMS error {relative_rms:.6f} exceeds "
                f"{case['vision_max_relative_rms']:.6f}"
            )
        del context, engine, trt_runtime, plan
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
                max_new_tokens=case["max_new_tokens"][i],
                use_chat_template=case["use_chat_template"][i],
                enable_thinking=case["enable_thinking"][i],
                system_prompt=case["system_prompts"][i],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "glm4v_moe_e2e"), str(bundle), str(runtime), str(inputs)]
        # Prefix replay reads the full checkpoint-scale plan set for every token.
        record_evidence("commands", {"argv": command})
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        assert result.returncode == 0, result.stderr
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    assert actual == expected
    path = tmp_path / "image.png"
    Image.fromarray(images[0]).save(path)
    with evidence_stage("cli"):
        command = [
            os.environ["TRTMC_BINARY"],
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(path),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"][0]),
            "--use-chat-template",
            str(case["use_chat_template"][0]).lower(),
            "--enable-thinking",
            str(case["enable_thinking"][0]).lower(),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=1200)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["token_ids"] == expected[0]["token_ids"] and cli["text"] == expected[0]["text"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)


def teacher_forced_reference(root, images, prompts, tokens, processor):
    """Transformers BF16 greedy tokens of each image prompt and the logits along them."""
    import torch
    from PIL import Image
    from transformers import Glm4vMoeForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    model = Glm4vMoeForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        max_memory={0: "140GiB", "cpu": "90GiB"},
        offload_buffers=True,
    ).eval()
    references = []
    try:
        with torch.inference_mode():
            for image, prompt in zip(images, prompts):
                text = prompt_text(processor, prompt, True, False)
                inputs = processor(images=Image.fromarray(image), text=text, return_tensors="pt")
                inputs = inputs.to("cuda")
                start = inputs.input_ids.shape[1]
                generated = model.generate(
                    **inputs,
                    max_new_tokens=tokens,
                    do_sample=False,
                    repetition_penalty=1.0,
                    eos_token_id=[151329, 151336, 151338, model.config.image_token_id],
                )
                full = dict(inputs)
                full["input_ids"] = generated
                full["attention_mask"] = torch.ones_like(generated)
                extra = generated.shape[1] - start
                types = inputs.mm_token_type_ids
                full["mm_token_type_ids"] = torch.cat(
                    [types, torch.zeros((1, extra), dtype=types.dtype, device=types.device)], 1
                )
                logits = model(**full).logits[0, start - 1 : generated.shape[1] - 1]
                references.append(
                    dict(
                        ids=generated[0].tolist(),
                        start=start,
                        pixels=inputs.pixel_values.float().cpu(),
                        logits=logits.float().cpu(),
                    )
                )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return references


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_quantized_checkpoint_e2e(case_name, tmp_path):
    """FP8 bundle: native generation, then teacher-forced scores against Transformers BF16.

    The Transformers BF16 greedy tokens of each image prompt are fed through the bundle's
    plans with the native positions; every generated step is scored by top-1 agreement and
    KL(Transformers || engine).
    """
    from families.glm4v_moe.tests.teacher_forced import engine_logits, scores

    manifest = FP8_MANIFEST
    case = next(c for c in manifest["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "bf16" and case["oracle"] == "teacher_forced"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_glm4v_moe.so").is_file()
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
        },
    )
    processor = processor_for(root)
    images = fixtures()[: len(case["prompts"])]
    with evidence_stage("reference"):
        references = teacher_forced_reference(
            root, images, case["prompts"], case["teacher_forced_tokens"], processor
        )
        record_evidence(
            "reference",
            {"greedy_token_ids": [r["ids"][r["start"] :] for r in references]},
        )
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
                quantization=manifest["quantization"],
            )
        )
    path = tmp_path / "image.png"
    from PIL import Image

    Image.fromarray(images[0]).save(path)
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"],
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
            "true",
            "--enable-thinking",
            "false",
        ]
        record_evidence("commands", {"argv": command})
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=3600)
        native = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("native", native)
    reference_first = references[0]["ids"][references[0]["start"]]
    assert native["token_ids"] and native["token_ids"][0] == reference_first
    with evidence_stage("teacher_forced"):
        agree, kl, finite = [], [], True
        for reference, actual in zip(references, engine_logits(bundle, references)):
            step_agree, step_kl, step_finite = scores(reference["logits"], actual)
            agree += step_agree
            kl += step_kl
            finite = finite and step_finite
    top1 = sum(agree) / len(agree)
    kl_mean = sum(kl) / len(kl)
    record_evidence(
        "teacher_forced", {"steps": len(kl), "top1": top1, "kl_mean": kl_mean, "finite": finite}
    )
    print(f"GLM-4.5V fp8 teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, KL {kl_mean:.5f}")
    assert finite, "the FP8 engine produced non-finite logits"
    assert top1 >= case["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= case["teacher_forced_kl_mean"], f"KL mean {kl_mean:.5f}"
