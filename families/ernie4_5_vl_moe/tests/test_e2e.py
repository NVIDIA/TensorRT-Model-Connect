# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the public C++ Task with the same real media used by Transformers."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from families.ernie4_5_vl_moe.tests.reference import generate, load_model
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "ernie4_5_vl_moe"
MANIFESTS = {
    path.stem: json.loads(path.read_text())
    for path in sorted(Path(__file__).with_name("manifests").glob("*.json"))
}
UNQUANTIZED = sorted(name for name, manifest in MANIFESTS.items() if "quantization" not in manifest)
QUANTIZED = sorted(name for name, manifest in MANIFESTS.items() if "quantization" in manifest)
_SNAPSHOT_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.model",
    "added_tokens.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
)


def _collected_cases(items, models):
    cases = set()
    for item in items:
        name = getattr(item, "originalname", None)
        if not name or not name.startswith("test_") or not name.endswith("e2e"):
            continue
        if not hasattr(item, "callspec"):
            continue
        case = item.callspec.params.get("case_name")
        parts = Path(item.nodeid.split("::", 1)[0]).parts
        family = parts[1] if len(parts) > 1 and parts[0] == "families" else None
        if case and (not models or case in models or family in models):
            cases.add(case)
    return cases


def _selected(request, name):
    def values(option):
        entries = request.config.getoption(option, default=[]) or []
        return {part.strip() for entry in entries for part in entry.split(",") if part.strip()}

    models = values("--e2e-model")
    model_file = request.config.getoption("--e2e-models-file", default=None)
    if model_file:
        models.update(
            line.strip()
            for line in Path(model_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = values("--e2e-testcase")
    eligible = set(MANIFESTS) if not models or FAMILY in models else MANIFESTS.keys() & models
    if models and not eligible:
        pytest.skip("Another model family was selected")
    if cases:
        missing = cases - _collected_cases(request.session.items, models)
        if missing:
            pytest.fail(f"Requested testcases were not collected: {sorted(missing)}")
        eligible &= cases
    if name not in eligible:
        pytest.skip("Another testcase was selected")
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Select a real checkpoint testcase explicitly")


def _snapshot_complete(snapshot):
    if any(not (snapshot / name).is_file() for name in _SNAPSHOT_FILES):
        return False
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    return bool(shards) and all(
        Path(name).name == name and name.endswith(".safetensors") and (snapshot / name).is_file()
        for name in shards
    )


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = manifest["hf_id"]
    revision = manifest["hf_revision"]
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    try:
        cached = Path(snapshot_download(model, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if offline:
            raise
    else:
        if _snapshot_complete(cached):
            return cached
        if offline:
            raise FileNotFoundError(f"Incomplete offline snapshot for {model} at {revision}")
    snapshot = Path(
        snapshot_download(
            model, revision=revision, allow_patterns=["*.safetensors", "*.json", "tokenizer.model"]
        )
    )
    if not _snapshot_complete(snapshot):
        raise FileNotFoundError(f"Incomplete downloaded snapshot for {model} at {revision}")
    return snapshot


def _media_file(directory, *, video):
    from PIL import Image, ImageDraw, ImageFont

    if video:
        path = directory / "moving-red-square.gif"
        frames = []
        for x in (42, 154):
            frame = Image.new("RGB", (336, 252), "white")
            ImageDraw.Draw(frame).rectangle((x, 70, x + 111, 181), fill="red")
            frames.append(frame)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=500, loop=0)
    else:
        path = directory / "open-sign.png"
        frame = Image.new("RGB", (392, 224), "white")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((16, 16, 375, 207), outline="black", width=5)
        draw.text(
            (196, 111), "OPEN", fill="black", font=ImageFont.load_default(size=88), anchor="mm"
        )
        frame.save(path)
    return path


def _video_cli(bundle, frame_paths, prompt, tokens):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ.get("TRTMC_BINARY", str(runtime / "trtmc")))
    args = [
        binary,
        FAMILY,
        "video-to-text",
        bundle,
        "--runtime-root",
        runtime,
        "--prompt",
        prompt,
        "--thinking",
        "false",
        "--max-new-tokens",
        str(tokens),
    ]
    for path in frame_paths:
        args.extend(("--frame", path))
    result = subprocess.run(args, text=True, capture_output=True, timeout=1800, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _native(bundle, frames, prompt, directory, *, tokens):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    runner = build_dir / "families" / FAMILY / f"test_{FAMILY}_sdk_cpp"
    if not runner.is_file():
        raise FileNotFoundError(f"Build the family-owned Task runner: {runner}")
    frame_records = []
    for i, frame in enumerate(frames):
        path = directory / f"frame-{i}.rgb"
        path.write_bytes(frame.tobytes())
        frame_records.append({"path": str(path), "height": frame.height, "width": frame.width})
    payload = {
        "frames": frame_records,
        "prompt": prompt,
        "video": False,
        "thinking": False,
        "max_new_tokens": tokens,
    }
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    result = subprocess.run(
        [runner, bundle, runtime],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        timeout=1800,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.gpu
@covers_variant(precision="bf16")
@pytest.mark.parametrize("case_name", UNQUANTIZED)
def test_e2e(case_name, request, tmp_path):
    _selected(request, case_name)
    from PIL import Image, ImageSequence

    manifest = MANIFESTS[case_name]
    (case,) = manifest["testcases"]
    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "bf16"
    assert case["oracle"] == "token_exact"
    video = manifest["task"] == "video_text_to_text"
    path = _media_file(tmp_path, video=video)
    with Image.open(path) as source:
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(source)]
    prompt = case["prompt"]
    frame_paths = []
    if video:
        for index, frame in enumerate(frames):
            frame_path = tmp_path / f"frame-{index}.png"
            frame.save(frame_path)
            frame_paths.append(frame_path)
        frames = []
        for frame_path in frame_paths:
            with Image.open(frame_path) as frame:
                frames.append(frame.convert("RGB"))
        record_evidence("inputs", {"prompt": prompt, "frames": frame_paths})
    else:
        record_evidence("inputs", {"prompt": prompt, "image": path})
    checkpoint = _checkpoint(manifest)
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                checkpoint,
                bundle,
                FAMILY,
                manifest["task"],
                manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    tokens = case["max_new_tokens"]
    with evidence_stage("native"):
        native = (
            _video_cli(bundle, frame_paths, prompt, tokens)
            if video
            else _native(bundle, frames, prompt, tmp_path, tokens=tokens)
        )
        record_evidence("native", native)
    with evidence_stage("reference"):
        import torch

        model = load_model(checkpoint, "cuda:0")
        try:
            reference = generate(
                checkpoint, frames, prompt, video=video, tokens=tokens, model=model
            )
        finally:
            del model
            torch.cuda.empty_cache()
        record_evidence("reference", reference)
    native_ids, reference_ids = native["token_ids"], reference["reference_ids"]
    answer = case["expected_answer"]
    assert native["text"].strip().removesuffix(".").casefold() == answer
    assert reference["reference_text"].strip().removesuffix(".").casefold() == answer
    assert native_ids == reference_ids


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
@pytest.mark.parametrize("case_name", QUANTIZED)
def test_quantized_e2e(case_name, request, tmp_path):
    """FP8 bundle: the native answer, then teacher-forced scores against Transformers BF16.

    The Transformers BF16 greedy tokens of the image prompt and the text prompts are fed
    through the bundle's decoder plans one step at a time, with the same input embeddings and
    rotary positions. Every step is scored by top-1 agreement and KL(Transformers || engine).
    """
    _selected(request, case_name)
    from PIL import Image

    from families.ernie4_5_vl_moe.tests.reference import teacher_forced_reference
    from families.ernie4_5_vl_moe.tests.teacher_forced import DecoderPlans, scores

    manifest = MANIFESTS[case_name]
    (case,) = manifest["testcases"]
    assert manifest["task"] == "images_text_to_text"
    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "bf16"
    assert case["oracle"] == "teacher_forced"
    path = _media_file(tmp_path, video=False)
    with Image.open(path) as source:
        frames = [source.convert("RGB")]
    prompt = case["prompt"]
    record_evidence("inputs", {"prompt": prompt, "image": path})
    checkpoint = _checkpoint(manifest)
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                checkpoint,
                bundle,
                FAMILY,
                manifest["task"],
                manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest["quantization"],
            )
        )
    with evidence_stage("native"):
        native = _native(bundle, frames, prompt, tmp_path, tokens=case["max_new_tokens"])
        record_evidence("native", native)
    assert native["text"].strip().removesuffix(".").casefold() == case["expected_answer"]

    with evidence_stage("reference"):
        import torch

        model = load_model(checkpoint, "cuda:0")
        try:
            tokens = case["teacher_forced_tokens"]
            references = [
                teacher_forced_reference(checkpoint, model, frames, prompt, tokens=tokens)
            ]
            references += [
                teacher_forced_reference(checkpoint, model, [], text, tokens=tokens)
                for text in case["teacher_forced_prompts"]
            ]
        finally:
            del model
            torch.cuda.empty_cache()
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers_bf16",
                "prompts": [prompt, *case["teacher_forced_prompts"]],
                "greedy_token_ids": [
                    reference["ids"][reference["start"] :] for reference in references
                ],
            },
        )
    with evidence_stage("teacher_forced"):
        plans = DecoderPlans(bundle)
        agree, kl, finite = [], [], True
        for reference in references:
            step_agree, step_kl, step_finite = scores(reference["logits"], plans.run(reference))
            agree += step_agree
            kl += step_kl
            finite = finite and step_finite
        del plans
    top1 = sum(agree) / len(agree)
    kl_mean = sum(kl) / len(kl)
    record_evidence(
        "teacher_forced",
        {"steps": len(kl), "top1": top1, "kl_mean": kl_mean, "finite": finite},
    )
    print(
        f"ERNIE VL fp8 teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, KL mean {kl_mean:.5f}"
    )
    assert finite, "the FP8 engine produced non-finite logits"
    assert top1 >= case["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= case["teacher_forced_kl_mean"], f"KL mean {kl_mean:.5f}"
