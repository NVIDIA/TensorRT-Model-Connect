# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned checkpoint through the native ordered-video Task and command line.

The FP32 bundle must reproduce the Transformers FP32 greedy tokens exactly.
Other bundles (FP16, or ``quantization`` in their manifest) are checked against
the same FP32 model: forced through the native tokens, it must rank each native
token within ``near_tie_logit_tolerance`` (``thresholds/<case>.json``) of its
top logit, and the bundle's engines must stay within ``teacher_forced_kl_mean``
of it along a teacher-forced answer.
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
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len({(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}) == 1
MANIFEST = MANIFESTS[0]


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
        if models and not models.intersection({"llava_next_video", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = (
            [] if selected else [pytest.mark.skip(reason="select LLaVA-NeXT-Video E2E explicitly")]
        )
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_LLAVA_NEXT_VIDEO_MODEL_DIR"):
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
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((336, 336))
    ).copy()
    y, x = np.meshgrid(np.arange(336), np.arange(336), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    video = np.stack([image, image[:, ::-1]])
    return [video, video[::-1].copy(), np.stack([checker, checker[:, ::-1]]), video.copy()]


def chat_text(processor, prompt):
    return processor.apply_chat_template(
        [dict(role="user", content=[dict(type="video"), dict(type="text", text=prompt)])],
        tokenize=False,
        add_generation_prompt=True,
    )


def check_inputs(root, native_build, tmp_path, processor, videos):
    from families.llava_next_video.model import tokenizer_model

    prompts = [
        "Describe the video.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<s> hi </s>",
        "<unk>",
        "▁ hello",
    ]
    decoded = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    decoded.extend(([229, 68], [232, 146, 174]))
    model = tmp_path / "tokenizer.model"
    model.write_bytes(tokenizer_model(root))
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(dict(prompts=prompts, decode=decoded), ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "llava_next_video_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = processor(
            text=chat_text(processor, prompt), videos=videos[0], return_tensors="np"
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected, prompt
    assert actual["decoded"] == [
        processor.tokenizer.decode(ids, skip_special_tokens=True) for ids in decoded
    ]
    for i, video in enumerate(videos[:3]):
        expected = processor.video_processor(videos=video, return_tensors="np")[
            "pixel_values_videos"
        ]
        for format_name in ("u8", "f32"):
            source, destination = (
                tmp_path / f"pre-{i}.{format_name}",
                tmp_path / f"pre-{i}-{format_name}.out",
            )
            (video if format_name == "u8" else video.astype(np.float32) / np.float32(255)).tofile(
                source
            )
            subprocess.run(
                [
                    str(native_build / "llava_next_video_preprocess"),
                    str(source),
                    format_name,
                    str(destination),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            values = np.fromfile(destination, np.float32).reshape(expected.shape)
            np.testing.assert_allclose(values, expected, atol=2e-6, rtol=2e-6)


def reference(root, videos, case, processor, forced=None):
    """Transformers FP32 greedy ids and text per request.

    With ``forced`` (native ids per request) each result also has the logit
    gaps: the top logit minus the logit of each forced token when the model is
    forced through the preceding ones. A case with ``teacher_forced_tokens``
    also gets the greedy answer to ``teacher_forced_prompt`` on the first video
    with its log-probabilities and frames, for ``_engine_kl``.
    """
    import torch
    from transformers import LlavaNextVideoForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = LlavaNextVideoForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()

    def forced_logits(inputs, tokens):
        length = inputs.input_ids.shape[1]
        sequence = torch.tensor([inputs.input_ids[0].tolist() + tokens], device="cuda")
        return model(
            input_ids=sequence,
            attention_mask=torch.ones_like(sequence),
            pixel_values_videos=inputs.pixel_values_videos,
        ).logits[0, length - 1 : length - 1 + len(tokens)]

    results, teacher = [], None
    with torch.inference_mode():
        for i, (video, prompt) in enumerate(zip(videos, case["prompts"])):
            inputs = processor(
                videos=video, text=chat_text(processor, prompt), return_tensors="pt"
            ).to("cuda")
            output = model.generate(
                **inputs, use_cache=False, do_sample=False, max_new_tokens=case["max_new_tokens"]
            )
            generated = output[0, inputs.input_ids.shape[1] :].tolist()
            results.append(
                dict(
                    token_ids=generated,
                    text=processor.tokenizer.decode(generated, skip_special_tokens=True),
                )
            )
            if forced is not None and forced[i]:
                logits = forced_logits(inputs, forced[i])
                chosen = logits.gather(1, torch.tensor(forced[i], device="cuda")[:, None])[:, 0]
                results[-1]["gaps"] = (logits.max(-1).values - chosen).tolist()
        if case.get("teacher_forced_tokens"):
            inputs = processor(
                videos=videos[0],
                text=chat_text(processor, case["teacher_forced_prompt"]),
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=case["teacher_forced_tokens"],
                min_new_tokens=case["teacher_forced_tokens"],
            )
            tokens = output[0, inputs.input_ids.shape[1] :].tolist()
            teacher = dict(
                prompt_ids=inputs.input_ids[0].tolist(),
                tokens=tokens,
                log_probs=torch.log_softmax(forced_logits(inputs, tokens).float(), -1).cpu(),
                pixels=inputs.pixel_values_videos[0].float().cpu(),
            )
    model = inputs = output = None
    gc.collect()
    torch.cuda.empty_cache()
    return results, teacher


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle_path, teacher):
    """Mean KL(Transformers FP32 || bundle engines) along the teacher-forced answer.

    The bundle's vision plan encodes the reference frames; its text plan then
    scores each answer position like the native runtime (full prefix, last row).
    """
    import tensorrt as trt
    import torch

    runtime_config = json.loads(_read_section(bundle_path, "runtime.json"))
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.Stream()

    def run(plan, tensors):
        engine = runtime.deserialize_cuda_engine(_read_section(bundle_path, plan))
        context = engine.create_execution_context()
        outputs = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")

        def step(values):
            for name, tensor in {**values, **outputs}.items():
                assert context.set_tensor_address(name, tensor.data_ptr()), name
            stream.wait_stream(torch.cuda.current_stream())
            assert context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            return outputs

        step.engine = engine  # the context must not outlive its engine
        return step if tensors is None else step(tensors)

    features = run("vision.plan", dict(pixel_values=teacher["pixels"].cuda().contiguous()))
    features = features["video_features"].clone()
    capacity = runtime_config["capacity"]
    sequence = teacher["prompt_ids"] + teacher["tokens"]
    ids = torch.zeros(1, capacity, dtype=torch.int32, device="cuda")
    ids[0, : len(sequence)] = torch.tensor(sequence, dtype=torch.int32)
    indices = torch.full_like(ids, -1)
    video = (ids[0] == runtime_config["video_token_id"]).nonzero()[:, 0]
    indices[0, video] = torch.arange(len(video), dtype=torch.int32, device="cuda")
    step = run("text.plan", None)
    last = torch.zeros(1, dtype=torch.int32, device="cuda")
    log_probs = []
    for index in range(len(teacher["tokens"])):
        last.fill_(len(teacher["prompt_ids"]) - 1 + index)
        logits = step(
            dict(input_ids=ids, video_indices=indices, last_index=last, video_features=features)
        )["logits"]
        log_probs.append(torch.log_softmax(logits.reshape(-1), -1))
    actual = torch.stack(log_probs)
    expected = teacher["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import LlavaNextVideoProcessor
    from families.llava_next_video.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    exact = manifest["precision"] == "fp32" and manifest.get("quantization") in (None, "none")
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    helpers = ("llava_next_video_e2e", "llava_next_video_preprocess", "llava_next_video_tokenizer")
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        helper_build = ["cmake", "--build", str(native_build), "--target", "llava_next_video_e2e"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": helper_build})
            subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ.get("TRTMC_BINARY", native_build / "trtmc")).resolve()
    for helper in (binary, *(native_build / target for target in helpers)):
        assert helper.is_file() and os.access(helper, os.X_OK), (
            f"missing native executable: {helper}"
        )
    assert resolve_family(load_model_metadata(root))[0] == "llava_next_video"
    assert (runtime / "libtrtmc_model_llava_next_video.so").is_file()
    processor = LlavaNextVideoProcessor.from_pretrained(root, trust_remote_code=False)
    videos = fixtures()
    assert case["prompt"] == case["prompts"][2]
    assert case["num_frames"] == len(videos[2])
    pair = [case["image_path"], "data/checker-flipped.png"]
    for frame, relative in zip(videos[2], pair, strict=True):
        with Image.open(Path(__file__).parent / relative) as sample:
            np.testing.assert_array_equal(frame, np.asarray(sample.convert("RGB")))
    check_inputs(root, native_build, tmp_path, processor, videos)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(
            model_dir=str(root),
            hf_id=manifest["hf_id"],
            hf_revision=manifest["hf_revision"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
        ),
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
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                video_num_frames=manifest["video_num_frames"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
            )
        )
    requests = []
    for i, (video, prompt) in enumerate(zip(videos, case["prompts"])):
        files = []
        for f, frame in enumerate(video):
            path = tmp_path / f"video-{i}-frame-{f}.u8"
            frame.tofile(path)
            files.append(str(path))
        requests.append(
            dict(
                files=files,
                format=["u8", "f32", "mixed", "f32"][i],
                prompt=prompt,
                max_new_tokens=case["max_new_tokens"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "llava_next_video_e2e"),
            str(bundle),
            str(runtime),
            str(inputs),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected, teacher = reference(
            root,
            videos,
            case,
            processor,
            forced=None if exact else [item["token_ids"] for item in actual],
        )
    assert expected[0]["token_ids"] == expected[-1]["token_ids"]
    assert all(item["token_ids"] for item in expected)
    record_evidence("reference", expected)
    if exact:
        assert actual == expected
    else:
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        assert all(item["token_ids"] for item in actual)
        gaps = [gap for item in expected for gap in item["gaps"]]
        kl = _engine_kl(bundle, teacher)
        record_evidence("teacher_forced", dict(kl_mean=kl, gaps=gaps))
        assert max(gaps) <= thresholds["near_tie_logit_tolerance"], gaps
        assert kl <= thresholds["teacher_forced_kl_mean"], kl
    paths = []
    for f, frame in enumerate(videos[0]):
        path = tmp_path / f"frame-{f}.png"
        Image.fromarray(frame).save(path)
        paths.extend(["--frame", str(path)])
    with evidence_stage("cli"):
        command = [
            str(binary),
            "describe-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
            *paths,
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == actual[0]["text"] and cli["token_ids"] == actual[0]["token_ids"]
        record_evidence("commands", dict(argv=command))
