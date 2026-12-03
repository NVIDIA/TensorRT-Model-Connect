# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation for the Aria multimodal MoE family."""

from __future__ import annotations

import json
import os
import subprocess
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "aria"
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}


def _list_option(config, name: str) -> set[str]:
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in value.split(",")
        if item.strip()
    }


def _check_selection(request, name: str) -> None:
    config = request.config
    families = _list_option(config, "--e2e-model")
    names_file = config.getoption("--e2e-models-file", default=None)
    if names_file:
        families.update(
            line.strip()
            for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _list_option(config, "--e2e-testcase")
    if cases and not families:
        all_cases = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and item.originalname.startswith("test_")
            and item.originalname.endswith("e2e")
        }
        if cases - all_cases:
            pytest.fail(f"Requested testcases were not collected: {sorted(cases - all_cases)}")
    if families and not families.intersection({FAMILY, *MANIFESTS}):
        pytest.skip("Another model family was selected")
    eligible = (
        set(MANIFESTS) if not families or FAMILY in families else families.intersection(MANIFESTS)
    )
    if cases:
        eligible &= cases
    if families and not eligible:
        pytest.fail("No Aria case matches both --e2e-model and --e2e-testcase")
    if name not in eligible:
        pytest.skip("Another testcase was selected")
    if not families and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Select a real checkpoint testcase explicitly")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = manifest["hf_id"]
    revision = manifest["hf_revision"]
    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise
        return Path(snapshot_download(model, revision=revision))


def _check_preprocess_parity(build_dir: Path, checkpoint: Path, image_path: Path, tmp_path: Path) -> None:
    import torch
    from PIL import Image
    from transformers import AriaImageProcessor, AutoTokenizer

    probe = build_dir / "aria_preprocess_probe"
    assert probe.is_file(), f"Missing host parity probe: {probe}"

    # 1. Tokenizer parity across chat template, digits, special tokens, CJK, emoji, whitespace.
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    texts = [
        "<|im_start|>user\n<fim_prefix><|img|><fim_suffix>What type of vehicle is shown? Answer with one word.<|im_end|>\n<|im_start|>assistant\n",
        "Hello world! 12345 ０１２３ [INST] test [/INST]",
        "a<|img|>b  c\n\nd",
        "你好世界 🚀 café",
        "",
    ]
    req_path = tmp_path / "tok_in.json"
    out_path = tmp_path / "tok_out.json"
    req_path.write_text(json.dumps({"texts": texts}, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [str(probe), "tokenize", str(checkpoint / "tokenizer.json"), str(req_path), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    actual_list = json.loads(out_path.read_text(encoding="utf-8"))
    for text, actual in zip(texts, actual_list, strict=True):
        expected_ids = tok.encode(text, add_special_tokens=False)
        assert actual["ids"] == expected_ids, (text, actual["ids"], expected_ids)
        assert actual["decoded_skip"] == tok.decode(expected_ids, skip_special_tokens=True)

    # 2. Image preprocessing and Idefics3VisionEmbeddings position_ids parity (BF16 coords).
    img_proc = AriaImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        rgb_bytes = rgb.tobytes()
        h, w = rgb.height, rgb.width
        ref_out = img_proc(rgb, return_tensors="pt")

    raw_rgb = tmp_path / "parity.rgb"
    raw_rgb.write_bytes(rgb_bytes)
    prefix = tmp_path / "img_parity"
    proc = subprocess.run(
        [
            str(probe),
            "image",
            str(raw_rgb),
            str(h),
            str(w),
            "980",
            "336",
            "14",
            "70",
            "1",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    actual_pv = np.fromfile(f"{prefix}.pixels.f32", dtype=np.float32).reshape(1, 3, 980, 980)
    ref_pv = ref_out["pixel_values"].numpy()
    max_px_diff = float(np.max(np.abs(actual_pv - ref_pv)))
    assert max_px_diff <= 1e-6, f"Image preprocessing pixel mismatch: {max_px_diff}"

    # Verify patch attention mask and bucketized position_ids against Idefics3VisionEmbeddings.
    pixel_mask = ref_out["pixel_mask"]
    patches = pixel_mask.unfold(1, 14, 14).unfold(2, 14, 14)
    patch_attn_mask = (patches.sum(dim=(-1, -2)) > 0).bool()
    nb_h = patch_attn_mask[:, :, 0].sum(dim=1)
    nb_w = patch_attn_mask[:, 0, :].sum(dim=1)
    boundaries = torch.arange(1 / 70, 1.0, 1 / 70)
    fh = torch.clamp(torch.arange(70, dtype=torch.float32)[None, :] * (1.0 / nb_h)[:, None], max=1.0 - 1e-6).to(torch.bfloat16)
    fw = torch.clamp(torch.arange(70, dtype=torch.float32)[None, :] * (1.0 / nb_w)[:, None], max=1.0 - 1e-6).to(torch.bfloat16)
    bh = torch.bucketize(fh, boundaries, right=True)
    bw = torch.bucketize(fw, boundaries, right=True)
    pos_grid = (bh[:, :, None] * 70 + bw[:, None, :]).reshape(1, -1)
    expected_pos = torch.zeros_like(pos_grid)
    flat_mask = patch_attn_mask.view(1, -1)
    expected_pos[flat_mask] = pos_grid[flat_mask]

    actual_pos = np.fromfile(f"{prefix}.pos.i32", dtype=np.int32)
    actual_mask = np.fromfile(f"{prefix}.mask.f32", dtype=np.float32)
    assert np.array_equal(actual_pos, expected_pos[0].numpy().astype(np.int32))
    assert np.array_equal(actual_mask == 0.0, flat_mask[0].numpy())


def _run_cli(binary: Path, runtime: Path, bundle: Path, image_path: Path, prompt: str, max_new: int) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    # Verify invalid sampling config is rejected cleanly before inference.
    rejected = subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image_path),
            "--prompt",
            prompt,
            "--set",
            "top_p=0.0",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert rejected.returncode != 0

    proc = subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--image",
            str(image_path),
            "--prompt",
            prompt,
            "--set",
            f"max_new_tokens={max_new}",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _run_sdk(exe: Path, runtime: Path, bundle: Path, image_path: Path, prompt: str, max_new: int, tmp_path: Path) -> dict:
    from PIL import Image

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        raw = tmp_path / f"{exe.name}_input.rgb"
        raw.write_bytes(rgb.tobytes())
        h, w = rgb.height, rgb.width
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(
        [str(exe), str(bundle), str(runtime), str(max_new), prompt, str(raw), str(h), str(w)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _run_reference(checkpoint: Path, image_path: Path, prompt: str, max_new: int) -> dict:
    import gc
    import torch
    from PIL import Image
    from transformers import AriaForConditionalGeneration, AriaImageProcessor, AriaProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    image_processor = AriaImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    chat_template = json.loads((checkpoint / "chat_template.json").read_text(encoding="utf-8"))["chat_template"]
    size_conv = json.loads((checkpoint / "processor_config.json").read_text(encoding="utf-8"))["size_conversion"]
    processor = AriaProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=chat_template,
        size_conversion=size_conv,
    )
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt")
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    model = AriaForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval().to("cuda")
    try:
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                stop_strings=["<|im_end|>"],
                tokenizer=tokenizer,
            )
        ids = output[0, inputs["input_ids"].shape[1] :].tolist()
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        stop_pos = decoded.find("<|im_end|>")
        if stop_pos != -1:
            decoded = decoded[:stop_pos]
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return {"reference_ids": ids, "reference_text": decoded}


@pytest.mark.gpu
@covers_variant(precision="bf16")
@pytest.mark.parametrize("case_name", sorted(MANIFESTS))
def test_e2e(case_name: str, request, tmp_path: Path):
    _check_selection(request, case_name)
    manifest = MANIFESTS[case_name]
    (case,) = manifest["testcases"]
    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "bf16"
    assert case["oracle"] == "token_exact"

    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    checkpoint = _checkpoint(manifest)
    image_path = ROOT / case["test_image"]
    prompt = case["prompt"]
    max_new = int(case["max_new_tokens"])
    expected_answer = case["expected_answer"].strip().casefold()

    _check_preprocess_parity(build_dir, checkpoint, image_path, tmp_path)

    record_evidence("inputs", {"prompt": prompt, "image": image_path})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )

    with evidence_stage("native"):
        cli_out = _run_cli(binary, runtime, bundle, image_path, prompt, max_new)
        sdk_c = _run_sdk(build_dir / "test_aria_sdk_c", runtime, bundle, image_path, prompt, max_new, tmp_path)
        sdk_cpp = _run_sdk(build_dir / "test_aria_sdk_cpp", runtime, bundle, image_path, prompt, max_new, tmp_path)
        assert sdk_c["token_ids"] == cli_out["token_ids"] and sdk_c["text"] == cli_out["text"]
        assert sdk_cpp["token_ids"] == cli_out["token_ids"] and sdk_cpp["text"] == cli_out["text"]
        native = {"text": cli_out["text"], "token_ids": cli_out["token_ids"]}
        record_evidence("native", native)

    with evidence_stage("reference"):
        reference = _run_reference(checkpoint, image_path, prompt, max_new)
        record_evidence("reference", reference)

    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")

    native_ids = native["token_ids"]
    reference_ids = reference["reference_ids"]
    mismatches = sum(a != b for a, b in zip_longest(native_ids, reference_ids))
    native_clean = native["text"].strip().removesuffix(".").casefold()
    reference_clean = reference["reference_text"].strip().removesuffix(".").casefold()
    native_ok = native_clean == expected_answer
    reference_ok = reference_clean == expected_answer

    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy generation on rhymes-ai/Aria (BF16)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_mismatches",
                    "label": "Generated token ID mismatches",
                    "scope": "independent_reference",
                    "actual": mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": mismatches == 0,
                },
                {
                    "name": "native_answer",
                    "label": "Native answer matches image content",
                    "scope": "contract",
                    "actual": native_ok,
                    "operator": "==",
                    "expected": True,
                    "passed": native_ok,
                },
                {
                    "name": "reference_answer",
                    "label": "Reference answer matches image content",
                    "scope": "contract",
                    "actual": reference_ok,
                    "operator": "==",
                    "expected": True,
                    "passed": reference_ok,
                },
            ],
        },
    )
    assert native_ids and reference_ids
    assert native_ok and reference_ok, (native["text"], reference["reference_text"], expected_answer)
    assert native_ids == reference_ids
