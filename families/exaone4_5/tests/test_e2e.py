# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public native image Task and the official EXAONE 4.5 model."""

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "exaone4_5"
HERE = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text()) for path in sorted((HERE / "manifests").glob("*.json"))
}
MANIFEST = MANIFESTS["exaone-4-5-33b-bf16"]
CASES = {case["name"]: case for manifest in MANIFESTS.values() for case in manifest["testcases"]}
OWNER = {
    case["name"]: manifest for manifest in MANIFESTS.values() for case in manifest["testcases"]
}


def _options(config, name):
    return {
        item.strip()
        for raw in config.getoption(name) or []
        for item in raw.split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line.strip()
            for line in Path(selection_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _options(config, "--e2e-testcase")
    family_selected = FAMILY in models
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models or OWNER[name]["name"] in models)
        and (not cases or name in cases)
    ]
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    elif not selected and (
        family_selected or any(name.startswith("exaone-4-5-") for name in cases | models)
    ):
        raise pytest.UsageError("EXAONE 4.5 selection matched no testcase")
    elif not models and not selected:
        # Another family may own the selection. Inspect the session after collection.
        selected = [None]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    if {(item["hf_id"], item["hf_revision"]) for item in MANIFESTS.values()} != {
        (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    }:
        raise ValueError("EXAONE 4.5 manifests must pin one checkpoint revision")
    repo_id, revision = MANIFEST["hf_id"], MANIFEST["hf_revision"]
    return Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def reference_python():
    environment = MANIFEST["reference_environment"]
    if any(item["reference_environment"] != environment for item in MANIFESTS.values()):
        raise ValueError("EXAONE 4.5 manifests must share one reference environment")
    if environment != "isolated":
        raise ValueError(
            f"EXAONE 4.5 requires an isolated reference environment, got {environment!r}"
        )
    return prepared_python(HERE.parents[2], FAMILY, dict(os.environ))


@pytest.fixture(scope="session")
def bundles(checkpoint, reference_python, tmp_path_factory):
    """Build each manifest's bundle once per session, on first use."""
    assert reference_python.is_file()
    built = {}

    def get(manifest):
        name = manifest["name"]
        if name not in built:
            target = tmp_path_factory.mktemp("exaone") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=target,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            assert target.is_file() and target.stat().st_size > 0
            built[name] = target
        return built[name]

    return get


def _visible(case):
    return " ".join(case["lines"]) if "lines" in case else case["visible_text"]


def _normalized(text):
    return " ".join(text.split()).casefold()


def _asset(case, tmp_path):
    from PIL import Image, ImageDraw, ImageFont

    path = tmp_path / "sign.png"
    if "lines" in case:
        canvas = Image.new("RGB", tuple(case["size"]), "#fbfaf4")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=40)
        for row, line in enumerate(case["lines"]):
            draw.text((40, 40 + 80 * row), line, font=font, fill="#111111")
        canvas.save(path)
        return path
    canvas = Image.new("RGB", tuple(case["size"]), "#faf9f3")
    draw = ImageDraw.Draw(canvas)
    center = (canvas.width / 2, canvas.height / 2)
    draw.rectangle((12, 12, canvas.width - 13, canvas.height - 13), outline="#243046", width=4)
    draw.text(
        center,
        case["visible_text"],
        anchor="mm",
        font=ImageFont.load_default(size=64),
        fill="#111111",
    )
    canvas.save(path)
    return path


def _run(argv, label):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, f"{label} failed: {result.stderr[-4000:]}"
    for line in reversed(result.stdout.splitlines()):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise AssertionError(f"{label} did not produce JSON")


def _required_env(name):
    value = os.environ.get(name)
    assert value and Path(value).exists(), f"EXAONE 4.5 E2E requires {name}"
    return value


def _require_selected(case_name, request):
    cases = _options(request.config, "--e2e-testcase")
    if cases:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if re.fullmatch(r"test_.*e2e\[.+\]", item.name)
            and hasattr(item, "callspec")
            and isinstance(item.callspec.params.get("case_name"), str)
        }
        if unknown := cases - collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(unknown)}")
    if case_name is None:
        pytest.skip("another family owns the testcase selection")


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, sequences):
    """The bundle's decoder fed ``prompt + forced[:-1]`` like the native runtime.

    The prompt goes in prefill chunks, then one row per forced token; the KV cache is
    updated in place. Returns the logits rows from the last prompt row on.
    """
    import gc

    import tensorrt as trt
    import torch

    runtime = json.loads(_read_section(bundle, "runtime.json"))
    capacity, chunk = runtime["capacity"], runtime["chunk"]
    table = np.frombuffer(_read_section(bundle, "embedding.bf16"), dtype=np.int16)
    embedding = torch.from_numpy(table.copy()).cuda().view(torch.bfloat16)
    embedding = embedding.view(runtime["vocab_size"], runtime["hidden_size"])
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "decoder.plan")
    )
    context = engine.create_execution_context()
    shape = (1, runtime["kv_heads"], capacity, runtime["head_dim"])
    caches = []
    for layer in range(runtime["layers"]):
        for stem in ("k", "v"):
            cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
            caches.append(cache)
            context.set_tensor_address(f"cache_{stem}_{layer}", cache.data_ptr())
            context.set_tensor_address(f"present_{stem}_{layer}", cache.data_ptr())
    logits = torch.empty((1, runtime["vocab_size"]), dtype=torch.float32, device="cuda")
    context.set_tensor_address("logits", logits.data_ptr())
    positions = torch.arange(capacity, dtype=torch.int32, device="cuda")
    context.set_tensor_address("key_positions", positions.data_ptr())
    write, valid = (torch.zeros(1, dtype=torch.int32, device="cuda") for _ in range(2))
    context.set_tensor_address("cache_write_indices", write.data_ptr())
    context.set_tensor_address("key_value_lengths", valid.data_ptr())
    stream = torch.cuda.current_stream()
    result = []
    for prompt_ids, forced in sequences:
        for cache in caches:
            cache.zero_()
        ids = torch.tensor(prompt_ids + forced[:-1], dtype=torch.int64, device="cuda")
        steps = [
            (start, min(chunk, len(prompt_ids) - start))
            for start in range(0, len(prompt_ids), chunk)
        ]
        steps += [(start, 1) for start in range(len(prompt_ids), len(ids))]
        rows = []
        for start, count in steps:
            rows_in = embedding[ids[start : start + count]].contiguous()
            write.fill_(start)
            valid.fill_(start + count)
            context.set_input_shape("inputs_embeds", tuple(rows_in.shape))
            context.set_input_shape("position_id", (count,))
            context.set_input_shape(
                "key_positions", (min(-(-(start + count) // 32) * 32, capacity),)
            )
            context.set_tensor_address("inputs_embeds", rows_in.data_ptr())
            context.set_tensor_address("position_id", positions[start:].data_ptr())
            assert context.execute_async_v3(stream.cuda_stream)
            if start + count >= len(prompt_ids):
                rows.append(logits.reshape(-1).clone())
        stream.synchronize()
        result.append(torch.stack(rows).cpu())
    del context, engine, caches, embedding
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _check_teacher_forced(case, manifest, checkpoint, bundle, reference_python, tmp_path):
    """Score the engine on the Transformers BF16 greedy tokens of text prompts."""
    import torch

    thresholds = {
        key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")
    }
    record_evidence("thresholds", thresholds)
    output = tmp_path / "reference.npz"
    with evidence_stage("reference"):
        _run(
            [
                str(reference_python),
                str(HERE / "reference/exaone.py"),
                "teacher-forced",
                str(checkpoint),
                str(output),
                str(case["max_new_tokens"]),
                *case["teacher_forced_prompts"],
            ],
            "official Transformers EXAONE 4.5 teacher forcing",
        )
        stored = np.load(output)
        references = [
            (
                stored[f"prompt_{index}"].tolist(),
                stored[f"tokens_{index}"].tolist(),
                torch.from_numpy(stored[f"logits_{index}"]),
            )
            for index in range(len(case["teacher_forced_prompts"]))
        ]
    with evidence_stage("native"):
        engine_rows = _engine_logits(bundle, [(ids, tokens) for ids, tokens, _ in references])
    agree, kl = [], []
    for prompt, (_, tokens, expected), actual in zip(
        case["teacher_forced_prompts"], references, engine_rows, strict=True
    ):
        assert actual.shape == expected.shape and torch.isfinite(actual).all()
        target = torch.log_softmax(expected.double(), -1)
        step_kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1)
        step_agree = actual.argmax(-1) == expected.argmax(-1)
        record_evidence(
            "reference",
            {
                "mode": "transformers_bf16_teacher_forced",
                "prompt": prompt,
                "token_ids": tokens,
                "source": "Transformers 5.14.1 EXAONE 4.5 BF16 greedy",
            },
        )
        record_evidence(
            "native", {"prompt": prompt, "top1": step_agree.tolist(), "kl": step_kl.tolist()}
        )
        agree += step_agree.tolist()
        kl += step_kl.tolist()
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    label = manifest.get("quantization") or manifest["precision"]
    record_evidence(
        "reference_comparison",
        {
            "label": f"Teacher-forced {label} engine against Transformers 5.14.1 BF16",
            "scope": "independent_reference",
            "enforced": True,
            "checks": [
                {
                    "name": "teacher_forced_top1",
                    "label": "Top-1 agreement over forced steps",
                    "scope": "independent_reference",
                    "actual": top1,
                    "operator": ">=",
                    "expected": thresholds["teacher_forced_top1_min"],
                    "passed": top1 >= thresholds["teacher_forced_top1_min"],
                },
                {
                    "name": "teacher_forced_kl_mean",
                    "label": "Mean KL(reference || engine) over forced steps",
                    "scope": "independent_reference",
                    "actual": kl_mean,
                    "operator": "<=",
                    "expected": thresholds["teacher_forced_kl_mean"],
                    "passed": kl_mean <= thresholds["teacher_forced_kl_mean"],
                },
            ],
        },
    )
    assert top1 >= thresholds["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= thresholds["teacher_forced_kl_mean"], f"KL mean {kl_mean:.5f}"


def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    checkpoint = request.getfixturevalue("checkpoint")
    manifest = OWNER[case_name]
    bundle = request.getfixturevalue("bundles")(manifest)
    reference_python = request.getfixturevalue("reference_python")
    case = CASES[case_name]
    if "teacher_forced_prompts" in case:
        record_evidence(
            "checkpoint",
            {
                **{key: manifest[key] for key in ("hf_id", "hf_revision", "precision")},
                "quantization": manifest.get("quantization") or "none",
            },
        )
        _check_teacher_forced(case, manifest, checkpoint, bundle, reference_python, tmp_path)
        return
    image = _asset(case, tmp_path)
    prompt = case["prompt"]
    max_new_tokens = str(case["max_new_tokens"])
    record_evidence(
        "checkpoint",
        {
            **{key: manifest[key] for key in ("hf_id", "hf_revision", "precision")},
            "quantization": manifest.get("quantization") or "none",
        },
    )
    record_evidence("inputs", {"image": image, "prompt": prompt, "visible_text": _visible(case)})
    native_args = [
        _required_env("TRTMC_BINARY"),
        "run",
        str(bundle),
        "--runtime-root",
        _required_env("TRTMC_RUNTIME_ROOT"),
        "--image",
        str(image),
        "--prompt",
        prompt,
        "--max-new-tokens",
        max_new_tokens,
    ]
    with evidence_stage("native"):
        native = _run(native_args, "EXAONE 4.5 native")
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"]})

    reference_args = [
        str(reference_python),
        str(HERE / "reference/exaone.py"),
        str(checkpoint),
        str(image),
        prompt,
        max_new_tokens,
    ]
    with evidence_stage("reference"):
        reference = _run(reference_args, "official Transformers EXAONE 4.5")
    record_evidence(
        "reference",
        {
            "reference_text": reference["text"],
            "reference_ids": reference["token_ids"],
            "source": "Transformers 5.14.1 EXAONE 4.5 BF16 greedy",
        },
    )

    native_ids, reference_ids = native["token_ids"], reference["token_ids"]
    native_text, reference_text = native["text"], reference["text"]
    expected = _normalized(_visible(case))
    normalized_native = _normalized(native_text)
    normalized_reference = _normalized(reference_text)
    native_file, reference_file = tmp_path / "native_ids.npy", tmp_path / "reference_ids.npy"
    np.save(native_file, np.asarray(native_ids, dtype=np.int64))
    np.save(reference_file, np.asarray(reference_ids, dtype=np.int64))
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        a != b for a, b in zip(native_ids, reference_ids, strict=False)
    )
    allowed = case.get("max_token_mismatches", 0)
    checks = (
        (
            "token_mismatches",
            "Greedy token mismatches",
            "independent_reference",
            token_mismatches,
            allowed,
        ),
        (
            "text_mismatch",
            "Normalized OCR text mismatch",
            "independent_reference",
            int(normalized_native != normalized_reference),
            0,
        ),
        (
            "native_visible_text",
            "Native output matches text in the image",
            "contract",
            int(normalized_native != expected),
            0,
        ),
        (
            "reference_visible_text",
            "Reference output matches text in the image",
            "contract",
            int(normalized_reference != expected),
            0,
        ),
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy comparison with Transformers 5.14.1",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": scope,
                    "actual": count,
                    "operator": "==" if limit == 0 else "<=",
                    "expected": limit,
                    "passed": count <= limit,
                }
                for name, label, scope, count, limit in checks
            ],
        },
    )
    assert token_mismatches <= allowed, (native_ids, reference_ids)
    assert normalized_native == normalized_reference == expected
