# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent offline Transformers comparison for the native LLaVA-NeXT task.

The FP16 bundle must reproduce the Transformers FP16 greedy tokens exactly. The
FP8 bundle (``quantization`` in its manifest) must give the expected answer,
and the Transformers FP16 model, forced through the native tokens, must rank
each native token within ``near_tie_logit_tolerance`` (``thresholds/<case>.json``)
of its top logit: FP8 may leave the FP16 text after a near tie, but not for a
clearly worse token.
"""

import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from .reference_inputs import check_inputs

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

ROOT = Path(__file__).resolve().parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = MANIFESTS[0]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
FAMILY = MANIFEST["family"]
assert len({(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}) == 1


def _name_set(values):
    return {name.strip() for value in values or () for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _name_set(config.getoption("--e2e-model"))
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models |= {
            line.strip()
            for line in Path(model_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    requested = _name_set(config.getoption("--e2e-testcase"))
    family_selected = FAMILY in models
    manifests = {manifest["name"] for manifest in MANIFESTS} & models
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or family_selected or manifest["name"] in manifests or name in models)
        and (not requested or name in requested)
    ]
    if (family_selected or manifests or models & CASES.keys()) and not selected:
        raise pytest.UsageError("The selected LLaVA-NeXT model and testcase filters do not overlap")
    if models or requested:
        metafunc.parametrize("case_name", selected or [None])
    else:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(
                    name, marks=pytest.mark.skip(reason="Select a model or testcase for E2E")
                )
                for name in CASES
            ],
        )


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def bundles(checkpoint, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    import torch

    assert torch.cuda.is_available(), "LLaVA-NeXT E2E requires CUDA"
    built = {}

    def bundle(manifest):
        name = manifest["name"]
        if name not in built:
            path = tmp_path_factory.mktemp(name) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=path,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            built[name] = path
        return built[name]

    return bundle


def _required_path(env_name):
    raw = os.environ.get(env_name)
    assert raw and Path(raw).exists(), f"LLaVA-NeXT E2E requires {env_name}"
    return Path(raw).absolute()


@pytest.fixture(scope="session")
def input_probe():
    directory = _required_path("TRTMC_NATIVE_BUILD_DIR")
    name = "test_llava_next_input_probe"
    subprocess.run(
        ["cmake", "--build", str(directory), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return directory / name


def _inputs(processor, image_file, question):
    import torch
    from PIL import Image

    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    with Image.open(image_file) as image:
        inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
    return inputs.to("cuda", dtype=torch.float16)


def _reference(directory, image_file, case, forced=None):
    """Transformers FP16 greedy ids and text of ``case``, and for FP8 cases the reference data.

    With ``forced`` ids the result has their logit gaps: the top logit minus the
    logit of each forced token when the model is forced through the preceding
    ones. A case with ``teacher_forced_tokens`` also gets the greedy answer to
    ``teacher_forced_prompt``, its log-probabilities and the decoder input rows
    of that prompt, for the engine comparison in ``_engine_kl``.
    """
    import torch
    from transformers import AutoProcessor, LlavaNextForConditionalGeneration

    processor = AutoProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    inputs = _inputs(processor, image_file, case["prompt"])
    model = (
        LlavaNextForConditionalGeneration.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    captured = {}

    def capture(module, args, kwargs):
        captured["rows"] = kwargs["inputs_embeds"][0].float().cpu()

    def forced_logits(prompt_inputs, tokens):
        length = prompt_inputs.input_ids.shape[1]
        sequence = torch.tensor([prompt_inputs.input_ids[0].tolist() + tokens], device="cuda")
        return (
            model(
                input_ids=sequence,
                attention_mask=torch.ones_like(sequence),
                pixel_values=prompt_inputs.pixel_values,
                image_sizes=prompt_inputs.image_sizes,
            )
            .logits[0, length - 1 : length - 1 + len(tokens)]
            .float()
        )

    hook = model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=case["max_new_tokens"], do_sample=False
            )
            ids = output[0, inputs.input_ids.shape[1] :].tolist()
            result = {"ids": ids, "text": processor.decode(ids, skip_special_tokens=True)}
            if forced:
                logits = forced_logits(inputs, forced)
                chosen = logits.gather(1, torch.tensor(forced, device="cuda")[:, None])[:, 0]
                result["gaps"] = (logits.max(-1).values - chosen).tolist()
            if case.get("teacher_forced_tokens"):
                described = _inputs(processor, image_file, case["teacher_forced_prompt"])
                output = model.generate(
                    **described, max_new_tokens=case["teacher_forced_tokens"], do_sample=False
                )
                tokens = output[0, described.input_ids.shape[1] :].tolist()
                result["teacher_forced"] = {
                    "prompt_ids": described.input_ids[0].tolist(),
                    "tokens": tokens,
                    "log_probs": torch.log_softmax(forced_logits(described, tokens), -1).cpu(),
                    "rows": captured["rows"][: described.input_ids.shape[1]],
                }
        return result
    finally:
        hook.remove()
        model = inputs = None
        torch.cuda.empty_cache()


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle_path, reference):
    """Mean KL(Transformers FP16 || decoder engine) along the teacher-forced answer.

    The bundle's decoder plan runs like the native runtime (cache rows equal
    to the position, the new rows written behind them), with the Transformers
    decoder input rows as image features, so only the decoder is compared.
    """
    import tensorrt as trt
    import torch

    runtime_config = json.loads(_read_section(bundle_path, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle_path, "decoder.plan")
    )
    context = engine.create_execution_context()
    length, width = runtime_config["length"], runtime_config["kv_width"]
    layers, image = runtime_config["layers"], runtime_config["image"]
    caches = [
        torch.zeros(length + 1, width, dtype=torch.float16, device="cuda")
        for _ in range(2 * layers)
    ]
    logits = torch.empty(1, runtime_config["vocab"], device="cuda")
    stream = torch.cuda.Stream()

    def step(ids, rows, position):
        count = len(ids)
        cache_rows = max(1, position)
        mask = torch.full((count, cache_rows + count), float("-inf"), device="cuda")
        mask[:, :position] = 0
        mask[:, cache_rows:] = torch.triu(
            torch.full((count, count), float("-inf"), device="cuda"), 1
        )
        token_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
        tensors = {
            "ids": token_ids,
            "positions": torch.arange(position, position + count, dtype=torch.int32, device="cuda"),
            "attention_mask": mask,
            "image_rows": rows,
            "image_mask": (token_ids == image).to(torch.int32)[:, None].contiguous(),
        }
        for layer in range(layers):
            for index, kind in enumerate(("k", "v")):
                cache = caches[2 * layer + index]
                tensors[f"cache_{kind}_{layer}"] = (
                    cache[:cache_rows] if position else cache[length : length + 1]
                )
                tensors[f"present_{kind}_{layer}"] = cache[position : position + count]
        tensors["logits"] = logits
        for name, tensor in tensors.items():
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, tensor.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return torch.log_softmax(logits[0], -1)

    prompt, tokens = reference["prompt_ids"], reference["tokens"]
    rows = reference["rows"].cuda().contiguous()
    log_probs = [step(prompt, rows, 0)]
    blank = torch.zeros(1, rows.shape[1], device="cuda")
    for index, token in enumerate(tokens[:-1]):
        log_probs.append(step([token], blank, len(prompt) + index))
    actual = torch.stack(log_probs)
    expected = reference["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _native(bundle_path, image_file, manifest, case):
    binary = _required_path("TRTMC_BINARY")
    root = _required_path("TRTMC_RUNTIME_ROOT")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(root), env.get("LD_LIBRARY_PATH"))))
    result = subprocess.run(
        [
            str(binary),
            "run",
            str(bundle_path),
            "--runtime-root",
            str(root),
            "--task",
            manifest["task"],
            "--image",
            str(image_file),
            "--prompt",
            case["prompt"],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    payloads = [
        json.loads(line)
        for line in result.stdout.splitlines()
        if line.startswith("{") and line.endswith("}")
    ]
    assert len(payloads) == 1, result.stdout
    return payloads[0]


def test_checkpoint_e2e(case_name, request, tmp_path):
    if case_name is None:
        selected = _name_set(request.config.getoption("--e2e-testcase"))
        known = {
            other.callspec.params["case_name"]
            for other in request.session.items
            if hasattr(other, "callspec") and "case_name" in other.callspec.params
        }
        if selected and not selected & known:
            pytest.fail(f"No collected E2E case matches {sorted(selected)}")
        pytest.skip("Selected testcase belongs to another model")
    directory = request.getfixturevalue("checkpoint")
    manifest, case = CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    image_file = ROOT / case["test_image"]
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "quantization": manifest.get("quantization"),
        },
    )
    record_evidence("inputs", {"image": image_file, "prompt": case["prompt"]})

    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    with Image.open(image_file) as image:
        preprocessing = check_inputs(
            processor,
            image.convert("RGB"),
            directory,
            request.getfixturevalue("input_probe"),
            tmp_path,
            case["prompt"],
        )
    record_evidence("preprocessing", preprocessing)
    bundle_path = request.getfixturevalue("bundles")(manifest)
    actual = _native(bundle_path, image_file, manifest, case)
    native_ids, native_text = actual["token_ids"], actual["text"]
    reference = _reference(directory, image_file, case, forced=native_ids if quantized else None)
    reference_ids, reference_text = reference["ids"], reference["text"]
    record_evidence("native", {"token_ids": native_ids, "text": native_text})
    record_evidence("reference", {"reference_ids": reference_ids, "reference_text": reference_text})
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    for path, ids, text in (
        (native_path, native_ids, native_text),
        (reference_path, reference_ids, reference_text),
    ):
        path.write_text(json.dumps({"token_ids": ids, "text": text}, ensure_ascii=False))
    answer_error = int(
        _normalized_answer(native_text) != _normalized_answer(case["expected_answer"])
    )
    if quantized:
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
            "threshold_overrides"
        ]
        tolerance = thresholds["near_tie_logit_tolerance"]
        gaps = reference["gaps"]
        largest_gap = max(gaps) if gaps else float("inf")
        kl_bound = thresholds["teacher_forced_kl_mean"]
        kl = _engine_kl(bundle_path, reference["teacher_forced"])
        record_evidence("teacher_forced", {"kl_mean": kl, "gaps": gaps})
        checks = [
            (
                "answer_mismatch",
                "Native answer differs from the expected answer",
                answer_error,
                "==",
                0,
            ),
            (
                "largest_gap",
                "Largest FP16 logit gap of a native token",
                largest_gap,
                "<=",
                tolerance,
            ),
            (
                "teacher_forced_kl",
                "Decoder KL to FP16 on a teacher-forced answer",
                kl,
                "<=",
                kl_bound,
            ),
        ]
    else:
        mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
            a != b for a, b in zip(native_ids, reference_ids)
        )
        checks = [
            ("token_mismatches", "Generated token mismatches", mismatches, "==", 0),
            ("text_mismatch", "Decoded text mismatch", int(native_text != reference_text), "==", 0),
        ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy Transformers generation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": operator,
                    "expected": expected,
                    "passed": value == expected if operator == "==" else value <= expected,
                }
                for name, label, value, operator, expected in checks
            ],
        },
    )
    assert _normalized_answer(reference_text) == _normalized_answer(case["expected_answer"])
    if quantized:
        assert gaps and max(gaps) <= tolerance, {"gaps": gaps, "tolerance": tolerance}
        assert kl <= kl_bound, {"teacher_forced_kl_mean": kl, "bound": kl_bound}
        assert not answer_error, {"native": native_text, "expected": case["expected_answer"]}
    else:
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert not answer_error


def _normalized_answer(text):
    return " ".join(text.strip().rstrip(".").casefold().split())
