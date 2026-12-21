# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate pinned-checkpoint logits through the public C++ Task SDK."""

import json
import os
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).resolve().parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
# The fp32 manifest names the checkpoint; every manifest pins the same one.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "xclip-base-patch16-zero-shot")
assert all((m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
           for m in MANIFESTS)
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}
CASE_MANIFEST = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}
OWNED = {MANIFEST["family"], *(m["name"] for m in MANIFESTS), *CASES}
UNMATCHED = "<unmatched-xclip-testcase>"
# Allow FP32 backend rounding in the independent logit comparison.
MAX_ABSOLUTE_ERROR = 5e-4


def _options(config, name):
    return {part.strip() for value in config.getoption(name) or []
            for part in value.split(",") if part.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _options(metafunc.config, "--e2e-model")
    tests = _options(metafunc.config, "--e2e-testcase")
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(line for raw in Path(models_file).read_text().splitlines()
                      if (line := raw.strip()) and not line.startswith("#"))
    if not models and not tests:
        names = [pytest.param(name, marks=pytest.mark.skip(reason="select the X-CLIP E2E explicitly"))
                 for name in CASES]
    else:
        names = [name for name in CASES
                 if (not models or models & {MANIFEST["family"], CASE_MANIFEST[name]["name"], name})
                 and (not tests or name in tests)]
        if not names and models & OWNED:
            raise pytest.UsageError(f"X-CLIP selection matches no case: {sorted(tests)}")
        if not names and tests and not models:
            names = [UNMATCHED]
    metafunc.parametrize("case_name", names)


def _verify_unmatched(request):
    wanted = _options(request.config, "--e2e-testcase")
    collected = {getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
                 for item in request.session.items
                 if fnmatch(getattr(item, "originalname", None) or item.name, "test_*e2e*")}
    if wanted & collected:
        pytest.skip("Another collected family owns the selected E2E")
    pytest.fail(f"No collected E2E case matches {sorted(wanted)}")


def _checkpoint_source(model_dir):
    if model_dir:
        return {"model_dir": model_dir}
    return {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}


@pytest.fixture(scope="session")
def checkpoint_source():
    return _checkpoint_source(os.environ.get("TRTMC_X_CLIP_MODEL_DIR"))


@pytest.fixture(scope="session")
def snapshot(checkpoint_source):
    if "model_dir" in checkpoint_source:
        return Path(checkpoint_source["model_dir"])

    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=checkpoint_source["hf_id"], revision=checkpoint_source["hf_revision"],
                                  local_files_only=True, allow_patterns=[
                                      "config.json", "preprocessor_config.json", "model.safetensors",
                                      "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
                                      "vocab.json", "merges.txt",
                                  ]))


@pytest.fixture(scope="session")
def frontend_parity(snapshot, tmp_path_factory):
    from tokenizers import Tokenizer

    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    probe = native_build / "test_x_clip_frontend"
    source_tokenizer = snapshot / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(source_tokenizer))
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")
    cases = [
        "", "The car's windows", " Café \tNoe\u0308l ", "東京で車を運転する。", "👩🏾‍🔬 🚗",
        "Σ ΕΛΛΆΔΑ ΔΟΣ İ", "<|ENDofTEXT|> <|STARTOFTEXT|>", "a<|endoftext|>b",
        "a car " * 200,
    ]
    completed = subprocess.run([probe, source_tokenizer, *cases], check=True, text=True,
                               capture_output=True, timeout=30)
    for case, row in zip(cases, completed.stdout.splitlines(), strict=True):
        eos, *actual = map(int, row.split())
        expected = tokenizer.encode(case).ids
        assert actual == expected, case
        assert eos == expected.index(49407), case

    temp = tmp_path_factory.mktemp("xclip-frontend")
    rng = np.random.default_rng(0)
    shapes = [(341, 537), (127, 237), (295, 119), (224, 224), (448, 449),
              (576, 339), (225, 227), (145, 397), (147, 94), (557, 511)]
    for height, width in shapes:
        source = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        _check_image(probe, temp, source, floating=False)
    source = rng.random((157, 439, 3), dtype=np.float32)
    _check_image(probe, temp, source, floating=True)


def _check_image(probe, temp, source, *, floating):
    from PIL import Image

    height, width, _ = source.shape
    raw, normalized = temp / "pixels.rgb", temp / "normalized.bin"
    raw.write_bytes(source.tobytes())
    mode = "--float-pixels" if floating else "--pixels"
    subprocess.run([probe, mode, raw, normalized, str(height), str(width)],
                   check=True, capture_output=True, timeout=30)
    bytes_rgb = np.floor(source * 255 + 0.5).astype(np.uint8) if floating else source
    dst_h, dst_w = 224 * height // min(height, width), 224 * width // min(height, width)
    resized = Image.fromarray(bytes_rgb).resize((dst_w, dst_h), Image.Resampling.BILINEAR)
    x, y = (dst_w - 224) // 2, (dst_h - 224) // 2
    crop = np.asarray(resized.crop((x, y, x + 224, y + 224))).astype(np.float32) / 255
    expected = ((crop - np.asarray([0.485, 0.456, 0.406], dtype=np.float32))
                / np.asarray([0.229, 0.224, 0.225], dtype=np.float32)).transpose(2, 0, 1)
    actual = np.fromfile(normalized, dtype=np.float32).reshape(3, 224, 224)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


@pytest.fixture(scope="session")
def xclip_bundles(snapshot, tmp_path_factory, frontend_parity):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def bundle_for(manifest):
        if manifest["name"] not in built:
            path = tmp_path_factory.mktemp("xclip-bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(BuildRequest(model_dir=snapshot, output_path=path,
                                   family=manifest["family"], task=manifest["task"],
                                   precision=manifest["precision"],
                                   tensor_parallel_size=manifest["tensor_parallel_size"],
                                   quantization=manifest.get("quantization")))
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return bundle_for


@pytest.fixture(scope="session")
def xclip_reference(snapshot):
    from transformers import AutoTokenizer, XCLIPModel

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = XCLIPModel.from_pretrained(snapshot, local_files_only=True, attn_implementation="eager")
    return model.eval(), tokenizer


def _clip(case, path, preview):
    from PIL import Image

    photo = np.asarray(Image.open(ROOT / "data/test_img.jpeg").convert("RGB"))
    y, x = (12, 0) if case.get("coast") else (118, 350)
    clip = np.stack([photo[y+i:y+i+224, x+i:x+i+224] for i in range(32)])
    assert clip.shape == (32, 224, 224, 3)
    np.save(path, clip, allow_pickle=False)
    # APNG preserves the exact sampled RGB frames supplied in the NumPy file.
    frames = [Image.fromarray(frame) for frame in clip]
    frames[0].save(preview, save_all=True, append_images=frames[1:], duration=1000 / 12, loop=0)


def _reference(model, tokenizer, clip, candidates):
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    pixels = ((torch.from_numpy(clip).to(torch.float32) / 255 - mean) / std)
    pixels = pixels.permute(0, 3, 1, 2).unsqueeze(0)
    tokens = tokenizer(candidates, return_tensors="pt", padding=True, truncation=True, max_length=77)
    with torch.inference_mode():
        return model(pixel_values=pixels, **tokens).logits_per_video[0].numpy()


def _top_indices(scores):
    return np.flatnonzero(scores >= np.max(scores) - MAX_ABSOLUTE_ERROR).tolist()


def _table(candidates, scores):
    return "\n".join(f"{index + 1}. {text}: {score:.6f}"
                     for index, (text, score) in enumerate(zip(candidates, scores, strict=True)))


def test_xclip_e2e(case_name, request, tmp_path):
    if case_name == UNMATCHED:
        _verify_unmatched(request)
    case = CASES[case_name]
    candidates = case["candidates"]
    record_evidence("checkpoint", request.getfixturevalue("checkpoint_source"))
    bundle = request.getfixturevalue("xclip_bundles")(CASE_MANIFEST[case_name])
    # A reduced-precision case states its own logit bound; the default is the fp32 bound.
    max_error = float(case.get("max_abs_error", MAX_ABSOLUTE_ERROR))
    model, tokenizer = request.getfixturevalue("xclip_reference")

    path, preview = tmp_path / "input.npy", tmp_path / "input.png"
    _clip(case, path, preview)
    record_evidence("inputs", {"video": preview, "frames_file": path,
                               "prompt": "\n".join(candidates), "frame_rate": 12})
    with evidence_stage("native"):
        executable = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_x_clip_sdk_cpp"
        completed = subprocess.run(
            [executable, bundle, os.environ["TRTMC_RUNTIME_ROOT"], path, *candidates],
            check=True, text=True, capture_output=True, timeout=180,
        )
        native = np.asarray([float(line) for line in completed.stdout.splitlines()], dtype=np.float32)
    with evidence_stage("reference"):
        expected = _reference(model, tokenizer, np.load(path, allow_pickle=False), candidates)
    assert native.shape == expected.shape == (len(candidates),)
    assert np.isfinite(native).all() and np.isfinite(expected).all()

    native_path, reference_path = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_path, native)
    np.save(reference_path, expected)
    error = float(np.max(np.abs(native - expected)))
    native_top = _top_indices(native)
    reference_top = _top_indices(expected)
    top_matches = native_top == reference_top == case["expected_top"]
    record_evidence("native", {"text": _table(candidates, native), "logits": native,
                               "top_candidate_indices": native_top})
    record_evidence("reference", {"reference_text": _table(candidates, expected),
                                  "logits": expected, "top_candidate_indices": reference_top})
    record_evidence("asserted_top_indices", case["expected_top"])
    record_evidence("reference_comparison", {
        "label": "Ordered video–text logits", "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path,
        "checks": [{"name": "max_abs_error", "label": "Maximum absolute logit error",
                    "scope": "independent_reference", "actual": error, "operator": "<=",
                    "expected": max_error, "passed": error <= max_error},
                   {"name": "top_candidates", "label": "Top candidate indices match reference and scene",
                    "scope": "contract", "actual": top_matches, "operator": "==",
                    "expected": True, "passed": top_matches}],
    })
    print(f"X-CLIP {case_name}: max logit error {error:.4g}, top {native_top} vs {reference_top}")
    assert error <= max_error, f"max logit error {error} above {max_error}"
    assert top_matches, (native_top, reference_top, case["expected_top"])
