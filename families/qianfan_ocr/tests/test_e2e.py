# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public native Task with the pinned Transformers Qianfan-OCR model.

The BF16 bundle must reproduce the Transformers FP32 greedy tokens exactly. The
FP8 bundle (``quantization`` in its manifest) must read the visible text, the
Transformers model forced through the native tokens must rank each native token
within ``near_tie_logit_tolerance`` (``thresholds/<case>.json``) of its top logit,
and the decoder engines must stay within ``teacher_forced_kl_mean`` of the
Transformers distribution along a teacher-forced image description.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "qianfan_ocr"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((TEST_ROOT / "manifests").glob("*.json"))]
MANIFEST = json.loads((TEST_ROOT / "manifests/qianfan-ocr-bf16.json").read_text())
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len({(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}) == 1


def _options(config, option: str) -> set[str]:
    return {name.strip() for raw in config.getoption(option) or []
            for name in raw.split(",") if name.strip()}


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(line.strip() for line in Path(selection_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    cases = _options(config, "--e2e-testcase")
    if not models and not cases:
        selected = [pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
                    for name in CASES]
    else:
        family_selected = FAMILY in models
        manifests = models.intersection(manifest["name"] for manifest in MANIFESTS)
        selected = [name for name, (manifest, _) in CASES.items()
                    if (not models or family_selected or manifest["name"] in manifests or name in models)
                    and (not cases or name in cases)]
        family_selected = family_selected or bool(manifests)
        named_family_case = any(name.startswith("qianfan-ocr-") for name in (models | cases))
        if (family_selected or named_family_case) and not selected:
            raise pytest.UsageError(f"{FAMILY} selection matched no testcase")
    metafunc.parametrize("case_name", selected)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _check_rejects_padded_eos(binary, runtime_root, model_dir, image_path, directory):
    from tensorrt_model_connect.bundle_writer import BundleWriter

    from families.qianfan_ocr.checkpoint import load_config, validate_tokenizer
    from families.qianfan_ocr.model import _runtime_contract

    config = load_config(model_dir)
    payload, tokenizer = validate_tokenizer(model_dir / "tokenizer.json", config)
    padded_id = tokenizer.get_vocab_size()
    assert padded_id < config.text.vocab_size
    contract = _runtime_contract(config, MANIFEST["precision"], MANIFEST["max_sequence_length"])
    contract["eos_token_ids"] = [padded_id]
    # Not named *.bundle: the nightly perf step runs the bundles a passing
    # case leaves behind, and this one is invalid on purpose.
    invalid = directory / "padded-eos.invalid"
    writer = BundleWriter(invalid)
    writer.set_header(family=FAMILY, task=MANIFEST["task"], backend="trt")
    writer.add_json("runtime.json", contract)
    writer.add_bytes("tokenizer.json", payload)
    writer.finish()
    result = subprocess.run([str(binary), "run", str(invalid), "--runtime-root", str(runtime_root),
                             "--image", str(image_path), "--prompt", "Read the text."],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "stop token is outside the tokenizer vocabulary" in result.stderr


@pytest.fixture(scope="session")
def model_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
                                  local_files_only=True))


@pytest.fixture(scope="session")
def bundles(model_dir, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def bundle(manifest: dict) -> Path:
        name = manifest["name"]
        if name not in built:
            target = tmp_path_factory.mktemp(name) / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(
                    model_dir=model_dir, output_path=target, family=FAMILY, task=manifest["task"],
                    precision=manifest["precision"], quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                ))
            built[name] = target
        return built[name]

    return bundle


def _run_json(argv: list[str]) -> dict:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise AssertionError(f"{argv[0]} exited {result.returncode}\n{result.stderr[-4000:]}")
    for line in reversed(result.stdout.splitlines()):
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    raise AssertionError(f"command produced no JSON: {argv[0]}\n{result.stdout[-2000:]}")


@lru_cache(maxsize=1)
def _processor(model_dir: Path):
    from transformers import QianfanOCRProcessor

    return QianfanOCRProcessor.from_pretrained(model_dir, local_files_only=True)


def _reference_inputs(processor, image, prompt: str):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt},
    ]}]
    return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")


def _compare_preprocessing(probe: Path, model_dir: Path, image, prompt: str, reference, directory: Path):
    import numpy as np

    rgb, text, patch_file = (directory / name for name in ("pixels.rgb", "prompt.txt", "patches.f32"))
    rgb.write_bytes(image.tobytes())
    text.write_text(prompt, encoding="utf-8")
    native = _run_json([str(probe), "prepare", str(model_dir / "tokenizer.json"), str(rgb),
                        str(image.height), str(image.width), str(text), str(patch_file)])
    assert native["ids"] == reference["input_ids"][0].tolist()
    tiles = reference["pixel_values"].numpy()
    count, channels, height, width = tiles.shape
    assert native["tiles"] == count
    patch_size = 14
    patches = tiles.reshape(count, channels, height // patch_size, patch_size,
                            width // patch_size, patch_size).transpose(0, 2, 4, 1, 3, 5)
    expected = patches.reshape(count, (height // patch_size) * (width // patch_size), -1)
    actual = np.fromfile(patch_file, dtype=np.float32).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=0)


def _compare_tokenizer(probe: Path, model_dir: Path, directory: Path) -> None:
    from tokenizers import Tokenizer

    tokenizer_path = model_dir / "tokenizer.json"
    texts = ["Café / Cafe\u0301", "他是<IMG_CONTEXT>사람🙂", "He'S 'ſ WE'VE 012345",
             "A\vB\u0085C\u00a0\r\n", "数字1２Ⅳ𐄇", "<quad>你<|im_end|>"]
    data = directory / "tokenizer-texts.json"
    data.write_text(json.dumps(texts), encoding="utf-8")
    command = [str(probe), "tokenize", str(tokenizer_path), str(data)]
    actual = json.loads(subprocess.check_output(command, text=True, timeout=30))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = [tokenizer.encode(text).ids for text in texts]
    expected = [{"ids": tokens, "text": tokenizer.decode(tokens)} for tokens in ids]
    assert actual == expected

    invalid = directory / "malformed-utf8.txt"
    invalid.write_bytes(b"\xff")
    result = subprocess.run([str(probe), "tokenize-invalid", str(tokenizer_path), str(invalid)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "not valid UTF-8" in result.stderr


@lru_cache(maxsize=1)
def _reference_model(model_dir: Path):
    import torch
    from transformers import QianfanOCRForConditionalGeneration

    # Eager FP32 supplies an independent oracle and avoids backend-dependent BF16 rounding.
    model, info = QianfanOCRForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info
    return model.to("cuda").eval()


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        section = json.loads(built.read(header_size))["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _teacher_forced(model, processor, image, case):
    """The FP32 greedy description of ``image``, its log-probabilities and decoder input rows."""
    import torch

    inputs = _reference_inputs(processor, image, case["teacher_forced_prompt"]).to("cuda")
    length = inputs["input_ids"].shape[-1]
    language_model = next(module for name, module in model.named_modules()
                          if name.endswith("language_model") and hasattr(module, "layers"))
    captured = {}

    def capture(module, args, kwargs):
        captured["rows"] = kwargs["inputs_embeds"][0].float()

    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, use_cache=True,
                                max_new_tokens=case["teacher_forced_tokens"])
        tokens = output[0, length:].tolist()
        sequence = torch.tensor([inputs["input_ids"][0].tolist() + tokens], device="cuda")
        extra = {key: value for key, value in inputs.items() if key not in ("input_ids", "attention_mask")}
        hook = language_model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            logits = model(input_ids=sequence, attention_mask=torch.ones_like(sequence), **extra).logits
        finally:
            hook.remove()
    return {
        "rows": captured["rows"][:length].contiguous(),
        "tokens": tokens,
        "log_probs": torch.log_softmax(logits[0, length - 1:length - 1 + len(tokens)].float(), -1),
        "embedding": language_model.embed_tokens.weight,
    }


def _forced_gaps(model, inputs, native_ids: list[int]) -> list[float]:
    """Top logit minus the logit of each native token when forced through the earlier ones."""
    import torch

    length = inputs["input_ids"].shape[-1]
    sequence = torch.tensor([inputs["input_ids"][0].tolist() + native_ids], device="cuda")
    extra = {key: value for key, value in inputs.items() if key not in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        logits = model(input_ids=sequence, attention_mask=torch.ones_like(sequence), **extra).logits
    logits = logits[0, length - 1:length - 1 + len(native_ids)].float()
    chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
    return (logits.max(-1).values - chosen).tolist()


def _engine_kl(bundle: Path, reference: dict) -> float:
    """Mean KL(Transformers FP32 || decoder engines) along the teacher-forced answer.

    The prefill and decode plans run like the native runtime (sequence-major
    BF16 cache, new rows written behind the cached ones), with the Transformers
    decoder input rows as image features, so only the language model is compared.
    """
    import tensorrt as trt
    import torch

    contract = json.loads(_read_section(bundle, "runtime.json"))
    text = contract["text"]
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {kind: runtime.deserialize_cuda_engine(_read_section(bundle, f"{kind}.plan"))
               for kind in ("prefill", "decode")}
    contexts = {kind: engine.create_execution_context() for kind, engine in engines.items()}
    rows, tokens = reference["rows"], reference["tokens"]
    total = rows.shape[0] + len(tokens)
    layers, kv_heads, head_dim = text["num_layers"], text["num_key_value_heads"], text["head_dim"]
    caches = [torch.zeros(total, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
              for _ in range(2 * layers)]
    half = head_dim // 2
    frequency = 1.0 / torch.pow(torch.tensor(float(text["rope_theta"])),
                                torch.arange(half, dtype=torch.float32) / half).cuda()
    logits = torch.empty(1, text["vocab_size"], device="cuda")
    stream = torch.cuda.Stream()

    def step(kind: str, embeds, position: int):
        count = embeds.shape[0]
        angles = torch.arange(position, position + count, dtype=torch.float32, device="cuda")[:, None] * frequency
        tensors = {"inputs_embeds": embeds, "rotary_cos": torch.cos(angles).contiguous(),
                   "rotary_sin": torch.sin(angles).contiguous(), "logits": logits}
        for layer in range(layers):
            for index, name in enumerate(("key", "value")):
                cache = caches[2 * layer + index]
                tensors[f"present_{name}_{layer}"] = cache[position:position + count]
                if kind == "decode":
                    tensors[f"past_{name}_{layer}"] = cache[:position]
        engine, context = engines[kind], contexts[kind]
        for name, tensor in tensors.items():
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return torch.log_softmax(logits[0], -1)

    embedding = reference["embedding"]
    actual = [step("prefill", rows, 0)]
    for index, token in enumerate(tokens[:-1]):
        actual.append(step("decode", embedding[token:token + 1].float().contiguous(), rows.shape[0] + index))
    actual = torch.stack(actual)
    assert torch.isfinite(actual).all()
    expected = reference["log_probs"]
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


@pytest.fixture
def fp32_reference_math():
    import torch

    matmul = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def test_e2e(case_name: str, model_dir: Path, bundles, tmp_path: Path, fp32_reference_math):
    import numpy as np
    import torch
    from PIL import Image

    manifest, case = CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    bundle = bundles(manifest)
    image_path = TEST_ROOT / case["image"]
    processor = _processor(model_dir)
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    probe = _required_path(str(build_root / f"test_{FAMILY}_runtime"), f"test_{FAMILY}_runtime")
    record_evidence("checkpoint", {name: manifest.get(name) for name in
                                   ("hf_id", "hf_revision", "precision", "quantization")})
    record_evidence("inputs", {"image": image_path, "prompt": case["prompt"],
                               "visible_text": case["visible_text"]})
    record_evidence("reproduction", {"command": ["trtmc", "run", manifest["bundle"], "--image",
                                                 case["image"], "--prompt", case["prompt"],
                                                 "--max-new-tokens", str(case["max_new_tokens"])]})

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    inputs = _reference_inputs(processor, image, case["prompt"])
    with evidence_stage("preprocess"):
        _compare_preprocessing(probe, model_dir, image, case["prompt"], inputs, tmp_path)
        _compare_tokenizer(probe, model_dir, tmp_path)

    with evidence_stage("native"):
        _check_rejects_padded_eos(binary, runtime_root, model_dir, image_path, tmp_path)
        native = _run_json([str(binary), "run", str(bundle), "--runtime-root", str(runtime_root),
                            "--image", str(image_path), "--prompt", case["prompt"],
                            "--max-new-tokens", str(case["max_new_tokens"])])
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"]})

    with evidence_stage("reference"):
        model = _reference_model(model_dir)
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, use_cache=True,
                                    max_new_tokens=case["max_new_tokens"])
        reference_ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
        reference_text = processor.decode(reference_ids, skip_special_tokens=True)
    description = "Transformers QianfanOCRForConditionalGeneration FP32 eager greedy generation"
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids,
                                  "source": description})

    native_ids, native_text = native["token_ids"], native["text"]
    native_file = tmp_path / "native_ids.npy"
    reference_file = tmp_path / "reference_ids.npy"
    np.save(native_file, np.asarray(native_ids, dtype=np.int64))
    np.save(reference_file, np.asarray(reference_ids, dtype=np.int64))
    stop_ids = model.generation_config.eos_token_id
    stop_ids = {stop_ids} if type(stop_ids) is int else set(stop_ids)

    def normalized(text: str) -> str:
        return " ".join(text.casefold().split())

    if quantized:
        thresholds = json.loads((TEST_ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"]
        tolerance = thresholds["near_tie_logit_tolerance"]
        kl_bound = thresholds["teacher_forced_kl_mean"]
        with evidence_stage("reference"):
            gaps = _forced_gaps(model, inputs, native_ids)
            kl = _engine_kl(bundle, _teacher_forced(model, processor, image, case))
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        largest_gap = max(gaps) if gaps else float("inf")
        text_error = int(normalized(native_text) != normalized(case["visible_text"]))
        checks = [
            ("visible_text_mismatch", "Native text differs from the visible text", text_error, "==", 0),
            ("largest_gap", "Largest FP32 logit gap of a native token", largest_gap, "<=", tolerance),
            ("teacher_forced_kl", "Decoder KL to FP32 on a teacher-forced description", kl, "<=", kl_bound),
        ]
    else:
        token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
            left != right for left, right in zip(native_ids, reference_ids, strict=False))
        checks = [("token_mismatches", "Greedy token mismatches", token_mismatches, "==", 0)]
    record_evidence("reference_comparison", {
        "label": description,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_file,
        "reference": reference_file,
        "checks": [
            {"name": name, "label": label, "scope": "independent_reference", "actual": actual,
             "expected": expected, "operator": operator,
             "passed": actual == expected if operator == "==" else actual <= expected}
            for name, label, actual, operator, expected in checks
        ],
    })

    with evidence_stage("compare"):
        assert normalized(reference_text) == normalized(case["visible_text"])
        if quantized:
            assert 0 < len(native_ids) <= case["max_new_tokens"]
            assert largest_gap <= tolerance, {"gaps": gaps, "tolerance": tolerance}
            assert kl <= kl_bound, {"teacher_forced_kl_mean": kl, "bound": kl_bound}
            assert not text_error, {"native": native_text, "visible": case["visible_text"]}
        else:
            assert native_ids == reference_ids
            assert native_text == reference_text
            assert normalized(native_text) == normalized(case["visible_text"])
            assert 0 < len(reference_ids) <= case["max_new_tokens"]
            assert len(reference_ids) == case["max_new_tokens"] or reference_ids[-1] in stop_ids
