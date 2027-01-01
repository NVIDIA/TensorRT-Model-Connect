# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native ImagesTextToText Task versus the original Transformers Fuyu model.

The BF16 bundle must reproduce the Transformers FP32 greedy tokens exactly. A quantized
bundle (``quantization`` in its manifest) must give the expected answer; Transformers FP32,
forced through the native tokens, must rank each of them within ``near_tie_logit_tolerance``
of its top logit; and the bundle's engine, teacher-forced along a Transformers greedy
continuation of ``teacher_forced_prompt``, must stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``).
"""

import json
import os
from pathlib import Path
import struct
import subprocess

from PIL import Image, ImageDraw, ImageFont
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "fuyu"
ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["name"] == "fuyu-8b-bf16")
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}
OWNER = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}


def _selection(config, flag):
    return {name.strip() for value in config.getoption(flag) for name in value.split(",") if name.strip()}


def _models(config):
    models = _selection(config, "--e2e-model")
    if selection_file := config.getoption("--e2e-models-file"):
        models.update(line.strip() for line in Path(selection_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    return models


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _models(config)
    cases = _selection(config, "--e2e-testcase")
    family_selected = FAMILY in models
    selected = [name for name in CASES
                if (not models or family_selected or name in models or OWNER[name]["name"] in models)
                and (not cases or name in cases)]
    named_case = any(name.startswith("fuyu-8b-") for name in (models or cases))
    if (family_selected or named_case) and not selected:
        raise pytest.UsageError("Fuyu selection matched no testcase")
    if not models and not cases:
        selected = [pytest.param(None, marks=pytest.mark.skip(reason="Select a Fuyu E2E case"))]
    elif cases and not models and not selected:
        selected = [None]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


@pytest.fixture(scope="session")
def bundles(checkpoint, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            assert (manifest["hf_id"], manifest["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
            output = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=checkpoint, output_path=output, family=manifest["family"],
                                   task=manifest["task"], precision=manifest["precision"],
                                   quantization=manifest.get("quantization"),
                                   max_sequence_length=manifest["max_sequence_length"],
                                   tensor_parallel_size=manifest["tensor_parallel_size"]))
            built[manifest["name"]] = output
        return built[manifest["name"]]

    return bundle


def _reference(checkpoint, path, case, forced=None):
    """Transformers FP32 greedy answer; with ``forced`` native tokens also their logit gaps and
    the teacher-forced continuation of ``teacher_forced_prompt`` with its log-probabilities.

    The gap of a token is the top logit minus its logit, the model forced through the preceding
    native tokens.
    """
    import torch
    from transformers import FuyuConfig, FuyuForCausalLM, FuyuProcessor

    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "fp32"
    processor = FuyuProcessor.from_pretrained(checkpoint, local_files_only=True)

    # The old checkpoint declares theta at the root. Transformers 5.2 creates
    # the nested Persimmon config with a generic theta of 10000 when the legacy
    # value is absent there. Keep the original Persimmon config from the Hub.
    config = FuyuConfig.from_pretrained(checkpoint, local_files_only=True)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config.text_config.rope_parameters["rope_theta"] = raw["rope_theta"]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    model = None
    try:
        model, info = FuyuForCausalLM.from_pretrained(
            checkpoint, config=config, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True,
        )
        assert not any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
        model = model.eval().to("cuda")
        with Image.open(path) as image:
            inputs = processor(images=image.convert("RGB"), text=case["prompt"], return_tensors="pt")
        inputs.pop("mm_token_type_ids", None)
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=case["max_new_tokens"], do_sample=False,
            )
        token_ids = generated[0, inputs.input_ids.shape[1]:].cpu().tolist()
        result = {
            "reference_ids": token_ids,
            "reference_text": processor.tokenizer.decode(token_ids, skip_special_tokens=True),
        }
        if forced is None:
            return result

        def forced_logits(model, source, tokens):
            count = source.input_ids.shape[1]
            sequence = torch.cat([source.input_ids, torch.tensor([tokens], device="cuda")], 1)
            with torch.inference_mode():
                logits = model(input_ids=sequence, image_patches=source.image_patches,
                               attention_mask=torch.ones_like(sequence)).logits[0]
            return logits[count - 1:count - 1 + len(tokens)].float()

        logits = forced_logits(model, inputs, forced)
        chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
        result["gaps"] = (logits.max(-1).values - chosen).tolist()
        with Image.open(path) as image:
            teacher = processor(images=image.convert("RGB"), text=case["teacher_forced_prompt"],
                                return_tensors="pt")
        teacher.pop("mm_token_type_ids", None)
        teacher = teacher.to("cuda")
        count = case["teacher_forced_tokens"]
        with torch.inference_mode():
            generated = model.generate(**teacher, max_new_tokens=count, min_new_tokens=count,
                                       do_sample=False)
        tokens = generated[0, teacher.input_ids.shape[1]:].cpu().tolist()
        result["teacher"] = {
            "prompt_ids": teacher.input_ids[0].cpu().tolist(),
            "patches": teacher.image_patches.reshape(-1, teacher.image_patches.shape[-1]).float().cpu(),
            "tokens": tokens,
            "log_probs": torch.log_softmax(forced_logits(model, teacher, tokens), -1).cpu(),
        }
        return result
    finally:
        del model
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(previous)


def _required_path(name):
    setting = os.environ.get(name)
    assert setting and Path(setting).exists(), f"Fuyu E2E requires {name}"
    return Path(setting)


def _image(path):
    image = Image.new("RGB", (480, 360), "white")
    draw = ImageDraw.Draw(image)
    shape = [(175, 40), (305, 40), (385, 120), (385, 240),
             (305, 320), (175, 320), (95, 240), (95, 120)]
    draw.polygon(shape, fill=(202, 26, 32))
    draw.text((240, 180), "STOP", fill="white", anchor="mm", font=ImageFont.load_default(size=94))
    image.save(path)


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, teacher):
    """Mean KL(Transformers FP32 || engine) along the teacher-forced continuation.

    The bundle's engine runs like the native runtime: token ids with the patch rows of the
    image tokens, RoPE tables and the causal mask per launch, prompt chunks of
    ``prefill_rows``, and the new K/V rows copied behind the cache.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "decoder.plan"))
    heads, head_dim, rotary = config["heads"], config["head_dim"], config["rotary"]
    capacity, rows = config["capacity"], config["prefill_rows"]
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    caches = {
        f"cache_{kind}_{layer}": torch.zeros(heads, capacity, head_dim, dtype=torch.bfloat16, device="cuda")
        for layer in range(config["layers"]) for kind in ("k", "v")
    }
    frequencies = 1.0 / config["theta"] ** (torch.arange(0, rotary // 2, dtype=torch.float32) * 2 / rotary)
    logits = torch.empty(1, config["vocab"], dtype=torch.float32, device="cuda")
    patches = teacher["patches"]
    width = patches.shape[1]
    position = 0

    def step(ids, values):
        nonlocal position
        count = len(ids)
        phase = torch.arange(position, position + count, dtype=torch.float32)[:, None] * frequencies[None, :]
        mask = torch.zeros(1, count, capacity + count, dtype=torch.int32)
        mask[0, :, :position] = 1
        mask[0, :, capacity:] = torch.tril(torch.ones(count, count, dtype=torch.int32))
        ids = torch.tensor(ids, dtype=torch.int32)
        tensors = {
            "input_ids": ids.cuda(),
            "patch_values": values.cuda().contiguous(),
            "is_patch": (ids == config["image"]).to(torch.int32)[:, None].cuda(),
            "rope_cos": torch.cat([phase.cos(), phase.cos()], 1).cuda(),
            "rope_sin": torch.cat([phase.sin(), phase.sin()], 1).cuda(),
            "causal_mask": mask.cuda(),
        }
        presents = {
            f"present_{name[len('cache_'):]}": torch.empty(heads, count, head_dim, dtype=torch.bfloat16, device="cuda")
            for name in caches
        }
        for name, tensor in tensors.items():
            context.set_input_shape(name, tuple(tensor.shape))
        for name, tensor in {**tensors, **caches, **presents, "logits": logits}.items():
            context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        for name, cache in caches.items():
            cache[:, position:position + count] = presents[f"present_{name[len('cache_'):]}"]
        position += count
        return torch.log_softmax(logits.reshape(-1), -1)

    prompt, tokens = teacher["prompt_ids"], teacher["tokens"]
    image = torch.tensor(prompt) == config["image"]
    values = torch.zeros(len(prompt), width, dtype=torch.float32)
    values[image] = patches
    for start in range(0, len(prompt), rows):
        log_probs = [step(prompt[start:start + rows], values[start:start + rows])]
    blank = torch.zeros(1, width, dtype=torch.float32)
    for token in tokens[:-1]:
        log_probs.append(step([token], blank))
    actual = torch.stack(log_probs)
    expected = teacher["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, request, tmp_path):
    if case_name is None:
        pytest.skip("The selection belongs to another collected family")
    case = CASES[case_name]
    manifest = OWNER[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    checkpoint = request.getfixturevalue("checkpoint")
    bundle = request.getfixturevalue("bundles")(manifest)
    assert case["oracle"] == ("teacher_forced_kl" if quantized else "greedy_tokens")
    path = tmp_path / "stop-sign.png"
    _image(path)
    record_evidence("inputs", {"image": path, "prompt": case["prompt"]})

    binary, runtime = _required_path("TRTMC_BINARY"), _required_path("TRTMC_RUNTIME_ROOT")
    with evidence_stage("native"):
        completed = subprocess.run(
            [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
             "--image", str(path), "--prompt", case["prompt"],
             "--max-new-tokens", str(case["max_new_tokens"])],
            capture_output=True, text=True, timeout=1800,
        )
        assert completed.returncode == 0, completed.stderr
        native = json.loads(completed.stdout)
    record_evidence("native", native)
    if quantized:
        _check_quantized(case_name, case, checkpoint, path, bundle, native, tmp_path)
        return
    with evidence_stage("reference"):
        reference = _reference(checkpoint, path, case)
    record_evidence("reference", reference)

    native_ids, reference_ids = native["token_ids"], reference["reference_ids"]
    native_text, reference_text = native["text"], reference["reference_text"]
    expected_word = case["expected_word"]
    mismatches = sum(actual != expected for actual, expected in zip(native_ids, reference_ids))
    mismatches += abs(len(native_ids) - len(reference_ids))
    semantic_failures = sum(
        not _answer_matches(expected_word, answer) for answer in (native_text, reference_text)
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    record_evidence("reference_comparison", {
        "label": case_name,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            _exact_check("token_mismatches", "Greedy token mismatches", mismatches),
            _exact_check("text_mismatches", "Decoded text mismatches", int(native_text != reference_text)),
            _exact_check("semantic_failures", f"Answers inconsistent with the {expected_word} fixture", semantic_failures),
        ],
    })
    assert 0 < len(native_ids) <= case["max_new_tokens"]
    assert native_ids == reference_ids
    assert native_text == reference_text
    for answer in (native_text, reference_text):
        _assert_semantic_answer(expected_word, answer)


def _check_quantized(case_name, case, checkpoint, path, bundle, native, tmp_path):
    thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
    with evidence_stage("reference"):
        reference = _reference(checkpoint, path, case, native["token_ids"])
    with evidence_stage("compare"):
        kl = _engine_kl(bundle, reference["teacher"])
    teacher = reference.pop("teacher")
    record_evidence("reference", {**reference, "teacher_forced_ids": teacher["tokens"]})
    record_evidence("teacher_forced", {"kl_mean": kl, "gaps": reference["gaps"]})
    largest_gap = max(reference["gaps"]) if reference["gaps"] else float("inf")
    answered = _answer_matches(case["expected_word"], native["text"])
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    tolerance, limit = thresholds["near_tie_logit_tolerance"], thresholds["teacher_forced_kl_mean"]
    record_evidence("reference_comparison", {
        "label": case_name,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            _exact_check("semantic_failures", f"Answers inconsistent with the {case['expected_word']} fixture",
                         int(not answered)),
            {"name": "largest_gap", "label": "Largest FP32 logit gap of a native token",
             "scope": "independent_reference", "actual": largest_gap, "operator": "<=",
             "expected": tolerance, "passed": largest_gap <= tolerance},
            {"name": "teacher_forced_kl", "label": "Mean teacher-forced KL against Transformers FP32",
             "scope": "independent_reference", "actual": kl, "operator": "<=",
             "expected": limit, "passed": kl <= limit},
        ],
    })
    assert 0 < len(native["token_ids"]) <= case["max_new_tokens"]
    _assert_semantic_answer(case["expected_word"], native["text"])
    assert largest_gap <= tolerance, reference["gaps"]
    assert kl <= limit, kl


def _exact_check(name, label, count):
    return {
        "name": name, "label": label, "scope": "independent_reference",
        "actual": count, "operator": "==", "expected": 0, "passed": count == 0,
    }


def _answer_matches(expected_word, answer):
    allowed = {
        "stop": {'stop', 'stop.', 'the word "stop" is written on the sign.'},
        "red": {'red', 'red.', 'the sign is red.', 'it is red.'},
    }
    normalized = " ".join(answer.casefold().split())
    return normalized in allowed[expected_word]


def _assert_semantic_answer(expected_word, answer):
    assert _answer_matches(expected_word, answer), f"Unexpected Fuyu answer: {answer!r}"
