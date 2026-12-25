# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned Granite4Vision checkpoint through the native abstract multimodal Task.

The FP32 case must reproduce the Transformers FP32 greedy tokens exactly. Other cases (BF16
projections, quantized decoders) must give the same answers through every native entry point,
and the bundle's engines, fed the Transformers FP32 answers one token at a time like the native
pipeline, must stay within ``thresholds/<case>.json``: the mean teacher-forced KL to
Transformers FP32 and the top-1 agreement.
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

TESTS = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((TESTS / "manifests").glob("*.json"))]
MANIFEST = next(m for m in MANIFESTS if m["precision"] == "fp32" and "quantization" not in m)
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
        if models and not models.intersection({"granite4_vision", manifest["name"], case["name"]}):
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


def reference(root, images, case, processor, with_log_probs=False):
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
    results, forcing = [], []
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
            if with_log_probs:
                prompt = inputs.input_ids[0].tolist()
                forced = torch.tensor([prompt + generated[:-1]], device="cuda")
                logits = model(
                    input_ids=forced, mm_encoder_outputs={"image": features}, use_cache=False
                ).logits[0, len(prompt) - 1 :]
                forcing.append(
                    dict(
                        ids=prompt + generated,
                        prompt_length=len(prompt),
                        pixels=inputs.pixel_values.reshape(2, 3, 384, 384).float().cpu(),
                        log_probs=_log_probs(logits, model.config.image_token_index).cpu(),
                    )
                )
    del model, inputs, output, features
    gc.collect()
    torch.cuda.empty_cache()
    return (results, forcing) if with_log_probs else results


def _log_probs(logits, image_token_id):
    """FP64 log-probabilities with the image placeholder excluded, as the native sampler does."""
    import torch

    logits = logits.double().clone()
    logits[..., image_token_id] = -torch.inf
    return torch.log_softmax(logits, -1)


def _read_section(bundle, name):
    with bundle.open("rb") as source:
        assert source.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        section = header["sections"][name]
        source.seek(16 + header_size + section["offset"])
        return source.read(section["length"])


def _engine_log_probs(bundle, forced, image_token_id):
    """Log-probabilities of the bundle's engines along each forced answer, run like the native
    pipeline: the vision engine once per image, then one full text-engine call per token."""
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for name in ("vision.plan", "text.plan"):
        engine = runtime.deserialize_cuda_engine(_read_section(bundle, name))
        context = engine.create_execution_context()
        tensors = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            dtype = {trt.int32: torch.int32, trt.float32: torch.float32}[
                engine.get_tensor_dtype(key)
            ]
            tensors[key] = torch.zeros(
                tuple(engine.get_tensor_shape(key)), dtype=dtype, device="cuda"
            )
            assert context.set_tensor_address(key, tensors[key].data_ptr())
        engines[name] = engine, context, tensors

    def run(name, inputs):
        _, context, tensors = engines[name]
        for key, value in inputs.items():
            tensors[key].copy_(value.reshape(tensors[key].shape))
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return tensors

    capacity = engines["text.plan"][2]["input_ids"].shape[1]
    results = []
    for item in forced:
        encoded = run("vision.plan", {"pixel_values": item["pixels"].cuda()})
        features = {
            key: encoded[key].clone()
            for key in engines["text.plan"][2]
            if key.startswith("features_")
        }
        ids, prompt_length = item["ids"], item["prompt_length"]
        positions = torch.zeros(capacity, dtype=torch.int32)
        image = [i for i, token in enumerate(ids[:prompt_length]) if token == image_token_id]
        positions[image] = torch.arange(len(image), dtype=torch.int32)
        rows = []
        for length in range(prompt_length, len(ids)):
            tokens = torch.zeros(capacity, dtype=torch.int32)
            tokens[:length] = torch.tensor(ids[:length], dtype=torch.int32)
            last = torch.tensor([length - 1], dtype=torch.int32)
            inputs = dict(input_ids=tokens, image_indices=positions, last_index=last, **features)
            output = run("text.plan", {k: v.cuda() for k, v in inputs.items()})
            rows.append(output["logits"].reshape(-1).clone())
        results.append(_log_probs(torch.stack(rows), image_token_id).cpu())
    return results


def check_forced(case_name, bundle, forced, image_token_id):
    """Teacher-forced KL and top-1 of the bundle's engines against Transformers FP32."""
    import torch

    actual = _engine_log_probs(bundle, forced, image_token_id)
    expected = torch.cat([item["log_probs"] for item in forced])
    actual = torch.cat(actual)
    assert bool(actual.isfinite().any(-1).all()), "the engine returned no finite logit"
    kl = float((expected.exp() * (expected - actual)).nan_to_num().sum(-1).mean())
    top1 = float((expected.argmax(-1) == actual.argmax(-1)).double().mean())
    thresholds = json.loads((TESTS / "thresholds" / f"{case_name}.json").read_text())
    thresholds = thresholds["threshold_overrides"]
    record_evidence(
        "compare",
        {
            "tokens": len(expected),
            "teacher_forced_kl_mean": kl,
            "top1_agreement": top1,
            "thresholds": thresholds,
        },
    )
    assert kl <= thresholds["teacher_forced_kl_mean"], (kl, thresholds)
    assert top1 >= thresholds["top1_agreement"], (top1, thresholds)


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    targets = ["granite4_vision_e2e"]
    if override := os.environ.get("TRTMC_BINARY"):
        binary = Path(override).resolve()
        assert binary.is_file() and os.access(binary, os.X_OK), f"missing native CLI: {binary}"
    elif (
        runtime != build_dir
        and (runtime / "trtmc").is_file()
        and os.access(runtime / "trtmc", os.X_OK)
    ):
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

    manifest, case = CASES[case_name]
    exact = manifest["precision"] == "fp32" and manifest.get("quantization", "none") == "none"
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
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        expected = reference(root, images, case, processor, with_log_probs=not exact)
        if not exact:
            expected, forced = expected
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
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                quantization=manifest.get("quantization", "none"),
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
        command = [
            str(native_build / "granite4_vision_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    if exact:
        assert actual == expected
    else:
        # The same image and prompt give the same answer; a different image gives another one.
        assert len(actual) == len(expected) and all(item["token_ids"] for item in actual)
        assert actual[0] == actual[-1] and actual[0]["token_ids"] != actual[1]["token_ids"]
        with evidence_stage("compare"):
            check_forced(
                case_name, bundle, forced, processor.tokenizer.convert_tokens_to_ids("<image>")
            )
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
        assert cli["text"] == actual[0]["text"] and cli["token_ids"] == actual[0]["token_ids"]
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)
