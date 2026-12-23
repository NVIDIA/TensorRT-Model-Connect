# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and diffusers-reference E2E for stable_diffusion_3.

The native CLI and the official ``StableDiffusion3Pipeline`` start from the same
initial latents and the same sampling settings, and the reference is the
official pipeline at the bundle's precision. An FP32 bundle is held to
near-identity with the FP32 pipeline (TF32 off). A sampler amplifies BF16
rounding into drift that depends on the seed, the kernels and, for FP16-stored
weights, their rounding to BF16, which both BF16 runs share; a BF16 bundle is
held to floors set below the observed distance between the two BF16 runs.
Each case also checks that its floors reject the official pipeline run without
classifier-free guidance.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import (
    evidence_enabled,
    record_evidence,
    record_reference_comparison,
)

from families.stable_diffusion_3.tests.conftest import requested_testcases

FAMILY = "stable_diffusion_3"
TASKS = frozenset({"text_to_image"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = requested_testcases(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    model_cases = {
        name for name, (_, manifest, _) in CASES.items()
        if not model_filters or model_filters.intersection((FAMILY, name, manifest["name"]))
    }
    selected = model_cases & testcase_filters if testcase_filters else model_cases
    return sorted(selected), True


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root


def _thresholds(case_name: str) -> dict:
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )


def _initial_latents(manifest: dict, case: dict):
    """Seeded standard-normal latents, shared by both sides through a raw file."""
    import torch

    generator = torch.Generator().manual_seed(int(case["seed"]))
    shape = (1, 16, int(manifest["image_height"]) // 8, int(manifest["image_width"]) // 8)
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def _process_output(completed: subprocess.CompletedProcess[str]) -> str:
    return (
        f"{completed.args[0]} exited with {completed.returncode}\n"
        f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
    )


def _native(binary: Path, runtime_root: Path, bundle: Path, case: dict, latents: Path,
            destination: Path):
    import numpy as np
    from PIL import Image

    invocation = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime_root),
        "--prompt", str(case["prompt"]), "--num-steps", str(case["num_steps"]),
        "--guidance-scale", str(case["guidance_scale"]),
        "--initial-latents-raw", str(latents), "--output", str(destination),
    ]
    if case["negative_prompt"]:
        invocation += ["--negative-prompt", str(case["negative_prompt"])]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(
        invocation, capture_output=True, text=True, env=env, timeout=3600
    )
    assert completed.returncode == 0, _process_output(completed)
    assert destination.is_file(), f"native {FAMILY} wrote no image: {_process_output(completed)}"
    return np.asarray(Image.open(destination).convert("RGB"), dtype=np.float32) / 255.0


def _assert_sdk_consumers(runtime_root: Path, bundle: Path, manifest: dict) -> None:
    """The family-owned C and C++ consumers drive text_to_image through the public SDK."""
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    shape = f"{manifest['image_height']}x{manifest['image_width']}"
    for language, expected in (("c", f"text_to_image: {shape} channels=3"), ("cpp", f"run 0: {shape}")):
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [str(consumer), str(bundle), str(runtime_root)],
            capture_output=True, text=True, env=env, timeout=1800,
        )
        assert completed.returncode == 0, _process_output(completed)
        print(completed.stdout.strip())
        assert expected in completed.stdout, _process_output(completed)
        assert "all checks passed" in completed.stdout, _process_output(completed)


def _official_reference(model_dir: Path, manifest: dict, case: dict, latents):
    """The official pipeline at the bundle's precision (FP32 without TF32, or BF16)."""
    import numpy as np
    import torch
    from diffusers import StableDiffusion3Pipeline

    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[manifest["precision"]]
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        pipeline = StableDiffusion3Pipeline.from_pretrained(str(model_dir), torch_dtype=dtype)
        pipeline.to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        image = pipeline(
            str(case["prompt"]),
            negative_prompt=str(case["negative_prompt"]),
            height=int(manifest["image_height"]),
            width=int(manifest["image_width"]),
            num_inference_steps=int(case["num_steps"]),
            guidance_scale=float(case["guidance_scale"]),
            max_sequence_length=int(manifest["max_sequence_length"]),
            latents=latents.to("cuda"),
            output_type="np",
        ).images[0]
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    del pipeline
    torch.cuda.empty_cache()
    return np.asarray(image, dtype=np.float32)


def _psnr(left, right) -> float:
    import numpy as np

    mse = float(((left - right) ** 2).mean())
    return 99.0 if mse == 0.0 else 10.0 * float(np.log10(1.0 / mse))


def _ssim(left, right) -> float:
    """Global SSIM of the luminance-averaged images."""
    left, right = left.mean(axis=2), right.mean(axis=2)
    mean_left, mean_right = float(left.mean()), float(right.mean())
    covariance = float(((left - mean_left) * (right - mean_right)).mean())
    stabilizer_one, stabilizer_two = 0.01 ** 2, 0.03 ** 2
    return float(
        ((2 * mean_left * mean_right + stabilizer_one) * (2 * covariance + stabilizer_two))
        / ((mean_left ** 2 + mean_right ** 2 + stabilizer_one)
           * (float(left.var()) + float(right.var()) + stabilizer_two))
    )


def _image_metrics(native, reference) -> tuple[float, float]:
    import numpy as np

    assert np.isfinite(native).all(), f"native {FAMILY} image is not finite"
    assert np.isfinite(reference).all(), f"reference {FAMILY} image is not finite"
    assert native.shape == reference.shape, (
        f"image shape mismatch: native={native.shape} reference={reference.shape}"
    )
    return _psnr(native, reference), _ssim(native, reference)


def _assert_parity(native, reference, thresholds: dict) -> tuple[float, float]:
    psnr, ssim = _image_metrics(native, reference)
    std = float(native.std())
    assert std >= float(thresholds["min_pixel_std"]), f"native image is too flat: std {std:.4f}"
    print(f"{FAMILY} parity vs the official pipeline: PSNR {psnr:.2f} dB SSIM {ssim:.5f} "
          f"std {std:.4f}")
    assert psnr >= float(thresholds["psnr"]), f"PSNR {psnr:.2f} is below {thresholds['psnr']}"
    assert ssim >= float(thresholds["ssim"]), f"SSIM {ssim:.5f} is below {thresholds['ssim']}"
    return psnr, ssim


_DECOMPOSED_PROMPT = (
    "café naïve Ångström, decomposed cafe\u0301 and A\u030a"
)

_COMPATIBILITY_PROMPT = (
    "ＦＵＬＬ－ＷＩＤＴＨ ｔｅｘｔ, １２３, ligature ﬁne, ™ ½ ①"
)

_CONTROLS_PROMPT = (
    "controls end graphemes: tab\t\u0301 newline\n\U0001f3fd zero width\u200b\u0308 mark\u200f\u0610, "
    "prepended\u0600e\u0301, joiner e\u200dx\u0308"
)

_CLUSTERS_PROMPT = (
    "cluster ends: \u00b2\uff9f \u00b2\u0e33 \u00aa\u0eb3 \u00b2\u102c \u00bc\u1038, specials absorb white "
    "space: <extra_id_0>\x85x a\u3000<extra_id_5>\u2009 b"
)


# Prompt text the tokenizers must frame exactly as the checkpoint's own tokenizers:
# plain ASCII, whitespace, truncation of both encoders, special tokens in text,
# the Unicode normalization the tokenizer files declare (NFC and lowercase for
# CLIP, the Precompiled NFKC charsmap for T5, applied per grapheme cluster) and
# words whose Unigram segmentations score nearly or exactly alike.
TOKENIZER_PROMPTS = [
    "A capybara holding a sign that reads Hello World",
    "",
    "   leading and trailing spaces   ",
    "multiple    internal     spaces, tabs\tand\nnewlines",
    "UPPER case, punctuation!? (parentheses) \"quotes\" don't 3.14159 e-mail@example.com",
    "a " + "very " * 300 + "long prompt that exceeds every encoder limit",
    _DECOMPOSED_PROMPT,
    "МОСКВА и Москва, ΑΘΗΝΑ και Αθήνα, İzmir, Vietnamese Ơ Ư phở Đà Nẵng",
    _COMPATIBILITY_PROMPT,
    "emoji 🙂🚀, 中文提示词 日本語 한국어, Arabic مرحبا, Devanagari नमस्ते, Thai สวัสดี",
    "<|endoftext|> and </s> and <pad> and <extra_id_0> in text, <|StartOfText|> in any case",
    "near ties: lllllllllllllllllll ooooooooooooooooooo hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh "
    "GUIGUIGUIGUIGUIGUIGUIGUI",
    "a cat noooooooo cute, sooooo goooooood, yessssss, hahahahaha, zzzzzzzzzz",
    _CONTROLS_PROMPT,
    _CLUSTERS_PROMPT,
]


def _t5_reference(path: Path, length: int, pad_id: int):
    """tokenizer.json through the tokenizers library, with exactly parsed scores.

    The library's JSON reader can move a score by one unit in the last place,
    which flips exact ties between segmentations; the scores of the
    checkpoint's SentencePiece model, which the pipeline uses, are the decimal
    values in the file.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import Unigram

    model = json.loads(path.read_text(encoding="utf-8"))["model"]
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.model = Unigram([(piece, float(score)) for piece, score in model["vocab"]],
                              model["unk_id"], model.get("byte_fallback", False))
    tokenizer.enable_truncation(length)
    tokenizer.enable_padding(length=length, pad_id=pad_id)
    return tokenizer


# Transformers 5.2.0 resolves T5TokenizerFast to T5Tokenizer, which drops the
# snapshot's Precompiled charsmap. Each of these prompts must diverge from the
# pipeline's IDs while matching the snapshot's tokenizer.json exactly.
_T5_PIPELINE_DIVERGENCES = {
    _DECOMPOSED_PROMPT,
    _COMPATIBILITY_PROMPT,
    _CONTROLS_PROMPT,
    _CLUSTERS_PROMPT,
}


def test_tokenizers_match_the_checkpoint(case_name: str, tmp_path: Path) -> None:
    """Compare every prompt with the file-backed oracle and the pipeline tokenizer."""
    from transformers import CLIPTokenizer, T5Tokenizer, T5TokenizerFast

    from families.stable_diffusion_3 import prompt_tokenizers

    _, manifest, _ = CASES[case_name]
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    model_dir = _model_dir(manifest)
    t5_config = json.loads((model_dir / "text_encoder_3" / "config.json").read_text(encoding="utf-8"))
    t5_length = int(manifest["max_sequence_length"])
    request = {"clip_length": 77, "t5_length": t5_length, "prompts": TOKENIZER_PROMPTS}
    for component, key, encoder in (("tokenizer", "clip_l", "text_encoder"),
                                    ("tokenizer_2", "clip_g", "text_encoder_2")):
        data, ids = prompt_tokenizers.clip_tokenizer(model_dir, component)
        path = tmp_path / f"{key}.json"
        path.write_bytes(data)
        encoder_config = json.loads((model_dir / encoder / "config.json").read_text(encoding="utf-8"))
        request[key] = {"tokenizer": str(path), **ids, "config_eos": encoder_config["eos_token_id"]}
    t5_path = tmp_path / "t5.json"
    t5_path.write_bytes(prompt_tokenizers.t5_tokenizer(
        model_dir, {"pad_token_id": t5_config["pad_token_id"], "eos_token_id": t5_config["eos_token_id"]}))
    request["t5"] = {"tokenizer": str(t5_path), "eos": t5_config["eos_token_id"],
                     "pad": t5_config["pad_token_id"]}
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    command = [str(native_build / f"test_{FAMILY}_tokenize"), str(request_path)]
    completed = subprocess.run(
        command,
        capture_output=True, text=True, timeout=600,
    )
    assert completed.returncode == 0, _process_output(completed)
    native = json.loads(completed.stdout)

    for component, key in (("tokenizer", "clip_l"), ("tokenizer_2", "clip_g")):
        reference = CLIPTokenizer.from_pretrained(str(model_dir / component))
        for prompt, actual in zip(TOKENIZER_PROMPTS, native[key], strict=True):
            expected = reference(prompt, padding="max_length", max_length=77, truncation=True).input_ids
            assert actual["ids"] == expected, f"{key} ids differ for {prompt!r}"
            assert actual["pool"] == expected.index(max(expected)), f"{key} pooling for {prompt!r}"
    t5_file = _t5_reference(t5_path, t5_length, t5_config["pad_token_id"])
    pipeline_t5 = T5TokenizerFast.from_pretrained(str(model_dir / "tokenizer_3"))
    assert type(pipeline_t5) is T5Tokenizer
    for prompt, actual in zip(TOKENIZER_PROMPTS, native["t5"], strict=True):
        assert actual == t5_file.encode(prompt).ids, f"t5 ids differ for {prompt!r}"
        expected = pipeline_t5(prompt, padding="max_length", max_length=t5_length,
                               truncation=True).input_ids
        assert (actual != expected) == (prompt in _T5_PIPELINE_DIVERGENCES), (
            f"unexpected pipeline T5 parity for {prompt!r}"
        )

    t5_tokenizer = json.loads(t5_path.read_text(encoding="utf-8"))
    pre_tokenizer = t5_tokenizer["pre_tokenizer"]
    stages = pre_tokenizer.get("pretokenizers", [pre_tokenizer])
    metaspace = next(stage for stage in stages if stage["type"] == "Metaspace")
    metaspace["replacement"] = ""
    # Exercise loader validation without entering the Metaspace splitter.
    request["prompts"] = []
    request_path.write_text(json.dumps(request), encoding="utf-8")

    def rejects(path, payload, message):
        original = path.read_bytes()
        path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            rejected = subprocess.run(command, capture_output=True, text=True, timeout=30)
            assert rejected.returncode != 0 and message in rejected.stderr, _process_output(rejected)
        finally:
            path.write_bytes(original)

    rejects(t5_path, t5_tokenizer, "Metaspace replacement must be nonempty")
    for tokenizer_path in (tmp_path / "clip_l.json", t5_path):
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        added = tokenizer.setdefault("added_tokens", [])
        rejects(tokenizer_path, {**tokenizer, "added_tokens": {}}, "added_tokens must be an array")
        rejects(tokenizer_path, {**tokenizer, "added_tokens": [{"id": 0}]}, "content")
        unsupported_id = len(tokenizer["model"]["vocab"]) + len(added) + 1
        for content, token_id in (("", 0), ("extra", -1), ("extra", unsupported_id)):
            payload = {**tokenizer, "added_tokens": [*added, {"content": content, "id": token_id}]}
            rejects(tokenizer_path, payload, "invalid added token")
    for path, cases in [
        (tmp_path / "clip_l.json", [
            ({"vocab": {"a": 0, "b": 0}}, "duplicate BPE vocab ID"),
            ({"vocab": {"a": 0.5}}, "invalid BPE vocab ID"),
            ({"merges": [["x"]]}, "invalid BPE merge pair"),
        ]),
        (t5_path, [
            ({"vocab": []}, "nonempty array"),
            ({"vocab": [["x"]], "unk_id": 0}, "invalid Unigram vocab entry"),
            ({"unk_id": -1}, "invalid Unigram unk_id"),
        ]),
    ]:
        tokenizer = json.loads(path.read_text(encoding="utf-8"))
        for changes, message in cases:
            rejects(path, {**tokenizer, "model": {**tokenizer["model"], **changes}}, message)


def _quantize_reference(image):
    import numpy as np

    assert np.isfinite(image).all(), f"reference {FAMILY} image is not finite"
    # Match the PNG writer's clamp and round-half-up rule.
    return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def test_e2e(case_name: str, tmp_path: Path) -> None:
    import numpy as np

    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {
        "prompt": case["prompt"],
        "negative_prompt": case["negative_prompt"],
        "seed": case["seed"],
        "num_steps": case["num_steps"],
        "guidance_scale": case["guidance_scale"],
        "height": manifest["image_height"],
        "width": manifest["image_width"],
        "precision": manifest["precision"],
    })
    assert manifest["trust_remote_code"] is False
    binary, runtime_root = _runtime()
    model_dir = _model_dir(manifest)
    bundle = tmp_path / manifest["bundle"]

    # The native pipeline seeds with the C++ standard library and the reference
    # with torch, so a shared seed is not a shared starting point. Both are
    # given the same latents instead.
    latents = _initial_latents(manifest, case)
    raw = tmp_path / "latents.f32"
    raw.write_bytes(np.ascontiguousarray(latents.numpy(), dtype=np.float32).tobytes())

    _build(model_dir, bundle, manifest)
    native_path = tmp_path / "native.png"
    native = _native(binary, runtime_root, bundle, case, raw, native_path)
    record_evidence("native", {"image": native_path})
    _assert_sdk_consumers(runtime_root, bundle, manifest)
    reference_pixels = _quantize_reference(_official_reference(model_dir, manifest, case, latents))
    reference = reference_pixels.astype(np.float32) / 255.0
    reference_path = tmp_path / "reference.png"
    if evidence_enabled():
        from PIL import Image

        Image.fromarray(reference_pixels).save(reference_path)
    record_evidence("reference", {"image": reference_path})
    thresholds = record_evidence("thresholds", _thresholds(case_name))
    psnr, ssim = _assert_parity(native, reference, thresholds)
    record_reference_comparison(
        "Prompt with classifier-free guidance",
        native_path,
        reference_path,
        [
            {
                "name": name,
                "label": label,
                "scope": "independent_reference",
                "actual": actual,
                "operator": ">=",
                "expected": float(thresholds[name]),
                "passed": actual >= float(thresholds[name]),
            }
            for name, label, actual in (("psnr", "PSNR (dB)", psnr), ("ssim", "Global SSIM", ssim))
        ],
    )
    # Semantic control: the official pipeline without classifier-free guidance,
    # from the same latents, is a plausible wrong pipeline the oracle must reject.
    unguided_pixels = _quantize_reference(
        _official_reference(model_dir, manifest, {**case, "guidance_scale": 1.0}, latents)
    )
    unguided = unguided_pixels.astype(np.float32) / 255.0
    control_psnr, control_ssim = _image_metrics(unguided, reference)
    psnr_floor = float(thresholds["psnr"])
    ssim_floor = float(thresholds["ssim"])
    record_evidence("no_guidance_control", {
        "psnr": control_psnr, "psnr_floor": psnr_floor,
        "ssim": control_ssim, "ssim_floor": ssim_floor,
    })
    print(f"{FAMILY} no guidance: PSNR {control_psnr:.2f} dB / {psnr_floor:.2f}, "
          f"SSIM {control_ssim:.5f} / {ssim_floor:.5f}")
    assert control_psnr < psnr_floor, f"no-guidance PSNR {control_psnr:.2f} meets {psnr_floor:.2f}"
    assert control_ssim < ssim_floor, f"no-guidance SSIM {control_ssim:.5f} meets {ssim_floor:.5f}"
