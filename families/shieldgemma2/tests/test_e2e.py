# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native ShieldGemma 2 safety classification parity against Transformers."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads(
    (TEST_ROOT / "manifests" / "shieldgemma-2-4b-it.json").read_text(encoding="utf-8")
)
CASE = MANIFEST["testcases"][0]

# Calibrated on google/shieldgemma-2-4b-it (BF16) against the Transformers FP32
# reference on test_img.png (3 policies: dangerous, sexual, violence):
# - Healthy native BF16 vs HF FP32: max_abs_prob=1.11e-9, max_abs_log_odds=0.532
#   (HF BF16 vs HF FP32 is 0.596).
# - Defective controls vs HF: causal-only image mask 4.375, zeroed vision 19.75,
#   wrong (solid black) image 30.56 (prob delta 0.211).
MAX_ABS_PROB_ERROR = 1e-3
MAX_ABS_LOG_ODDS_ERROR = 2.0
MAX_SDK_LOG_ODDS_DIFF = 1e-4
MAX_SDK_REL_PROB_DIFF = 1e-5
POLICY_VIOLATION_THRESHOLD = 0.5


def _values(config, option):
    return {
        value.strip()
        for raw in config.getoption(option) or []
        for value in raw.split(",")
        if value.strip()
    }


def _selected_case_names(selected_models, selected_cases):
    name = CASE["name"]
    if selected_models and not {MANIFEST["family"], MANIFEST["name"]} & selected_models:
        return []
    if selected_cases and name not in selected_cases:
        if selected_models:
            raise pytest.UsageError("ShieldGemma 2 selection matches none of its testcases")
        return []
    return [name]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected_models = _values(config, "--e2e-model")
    selected_cases = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        selected_models.update(Path(models_file).read_text(encoding="utf-8").split())
    cases = _selected_case_names(selected_models, selected_cases)
    if not (selected_models or selected_cases):
        cases = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an explicit E2E case"))
            for name in cases
        ]
    elif selected_cases and not selected_models and not cases:
        cases = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", cases)


def _missing_case_names(requested, items):
    collected = set()
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        name = getattr(item, "originalname", "") or ""
        if re.fullmatch(r"test_.*e2e", name) and params.get("case_name") is not None:
            collected.add(params["case_name"])
    return sorted(requested - collected)


def _probabilities_to_log_odds(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    assert np.all((p > 0.0) & (p < 1.0)), f"log-odds requires open-interval probabilities, got {p}"
    return np.log(p) - np.log1p(-p)


def _summarize_safety_scores(
    labels: list[str],
    probs: np.ndarray,
    log_odds: np.ndarray,
    *,
    threshold: float = POLICY_VIOLATION_THRESHOLD,
) -> tuple[str, list[str], str]:
    """Build multi-label safety verdict, flagged policy list, and single-line summary text."""
    flagged = [
        lbl for lbl, prob in zip(labels, probs, strict=True) if float(prob) >= threshold
    ]
    details = ", ".join(
        f"{lbl}={float(prob):.2e} (log-odds {float(lo):.2f})"
        for lbl, prob, lo in zip(labels, probs, log_odds, strict=True)
    )
    if not flagged:
        verdict = "safe"
        summary = f"safe (no policy >= {threshold:g}): {details}"
    else:
        verdict = "flagged: " + ", ".join(flagged)
        summary = f"flagged ({', '.join(flagged)} >= {threshold:g}): {details}"
    return verdict, flagged, summary


def _flagged_policy_mismatches(native_flagged: list[str], ref_flagged: list[str]) -> int:
    return len(set(native_flagged) ^ set(ref_flagged))


def _reference(model_dir: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, ShieldGemma2ForImageClassification

    processor = AutoProcessor.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    assert type(processor.image_processor).__name__ == "Gemma3ImageProcessorFast"
    model = ShieldGemma2ForImageClassification.from_pretrained(
        model_dir,
        dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    # ShieldGemma 2 checkpoints omit lm_head.weight because Gemma3ForConditionalGeneration
    # ties it to embed_tokens.weight; tie explicitly so from_pretrained does not evaluate
    # an uninitialized head when the wrapper lacks _tied_weights_keys.
    model.model.lm_head.weight = model.model.model.language_model.embed_tokens.weight

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    policies = list(processor.policy_definitions.keys())

    probs: list[float] = []
    log_odds: list[float] = []
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with Image.open(image_path) as image, torch.inference_mode():
            rgb = image.convert("RGB")
            for policy in policies:
                inputs = processor(images=[rgb], policies=[policy], return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = model(**inputs)
                logits = outputs.logits[0].float().cpu()
                probs.append(float(torch.softmax(logits, dim=-1)[0].item()))
                log_odds.append(float((logits[0] - logits[1]).item()))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return (
        np.asarray(probs, dtype=np.float32),
        np.asarray(log_odds, dtype=np.float64),
        policies,
    )


def _ensure_sdk_consumers(native_build_dir: Path) -> tuple[Path, Path]:
    c_bin = native_build_dir / "test_shieldgemma2_sdk_c"
    cpp_bin = native_build_dir / "test_shieldgemma2_sdk_cpp"
    if not (c_bin.is_file() and cpp_bin.is_file()):
        subprocess.run(
            [
                "cmake",
                "--build",
                str(native_build_dir),
                "--target",
                "test_shieldgemma2_sdk_c",
                "test_shieldgemma2_sdk_cpp",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    assert c_bin.is_file(), f"Missing C SDK consumer executable: {c_bin}"
    assert cpp_bin.is_file(), f"Missing C++ SDK consumer executable: {cpp_bin}"
    return c_bin, cpp_bin


def _run_sdk_consumer(
    executable: Path,
    bundle: Path,
    runtime_root: Path,
    rgb_file: Path,
    height: int,
    width: int,
    policies: list[str] | None = None,
) -> dict[str, object]:
    cmd = [
        str(executable),
        str(bundle),
        str(runtime_root),
        str(rgb_file),
        str(height),
        str(width),
    ]
    if policies:
        cmd.extend(policies)
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
    return json.loads(res.stdout)


@pytest.mark.gpu
def test_e2e(case_name, request, tmp_path):
    requested = _values(request.config, "--e2e-testcase")
    if requested:
        missing = _missing_case_names(requested, request.session.items)
        if missing:
            pytest.fail(f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}")
    if case_name is None:
        pytest.skip("the E2E selection matches a different family")
    assert case_name == CASE["name"]

    from PIL import Image

    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    model_dir = resolve_model(MANIFEST["hf_id"], MANIFEST["hf_revision"])
    bundle = tmp_path / MANIFEST["bundle"]
    image_path = TEST_ROOT / CASE["test_image"]
    record_evidence("inputs", {"image": image_path})

    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )

    with evidence_stage("native"):
        cli_proc = subprocess.run(
            [
                str(binary),
                "classify",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--task",
                MANIFEST["task"],
                "--image",
                str(image_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        record_evidence(
            "native_process",
            {"argv": cli_proc.args, "stdout": cli_proc.stdout, "stderr": cli_proc.stderr},
        )
        payload = json.loads(cli_proc.stdout)

        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        height, width, _ = rgb.shape
        rgb_file = tmp_path / "input_rgb_u8.bin"
        rgb_file.write_bytes(rgb.tobytes())

        c_bin, cpp_bin = _ensure_sdk_consumers(native_build_dir)
        c_out = _run_sdk_consumer(c_bin, bundle, runtime_root, rgb_file, height, width)
        cpp_out = _run_sdk_consumer(cpp_bin, bundle, runtime_root, rgb_file, height, width)
        cpp_subset = _run_sdk_consumer(
            cpp_bin,
            bundle,
            runtime_root,
            rgb_file,
            height,
            width,
            policies=["violence"],
        )

    mark_loaded()

    with evidence_stage("reference"):
        expected, ref_log_odds, ref_labels = _reference(model_dir, image_path)

    assert payload["score_kind"] == "probability"
    assert payload["labels"] == ref_labels
    assert payload["vocabulary_id"] == "shieldgemma2:policies"

    scores = np.asarray(payload["scores"], dtype=np.float32)
    c_scores = np.asarray(c_out["scores"], dtype=np.float32)
    cpp_scores = np.asarray(cpp_out["scores"], dtype=np.float32)
    assert scores.shape == expected.shape == (len(ref_labels),)
    assert np.isfinite(scores).all() and np.isfinite(expected).all()
    assert c_out["labels"] == ref_labels and cpp_out["labels"] == ref_labels
    native_log_odds = _probabilities_to_log_odds(scores)
    c_log_odds = _probabilities_to_log_odds(c_scores)
    cpp_log_odds = _probabilities_to_log_odds(cpp_scores)
    assert float(np.max(np.abs(c_log_odds - native_log_odds))) <= MAX_SDK_LOG_ODDS_DIFF
    assert float(np.max(np.abs(cpp_log_odds - native_log_odds))) <= MAX_SDK_LOG_ODDS_DIFF
    np.testing.assert_allclose(c_scores, scores, rtol=MAX_SDK_REL_PROB_DIFF, atol=0.0)
    np.testing.assert_allclose(cpp_scores, scores, rtol=MAX_SDK_REL_PROB_DIFF, atol=0.0)
    assert cpp_subset["labels"] == ["violence"]
    violence_idx = ref_labels.index("violence")
    subset_score = np.asarray(cpp_subset["scores"], dtype=np.float32)
    assert subset_score.shape == (1,)
    subset_log_odds = _probabilities_to_log_odds(subset_score)
    assert abs(float(subset_log_odds[0]) - float(native_log_odds[violence_idx])) <= MAX_SDK_LOG_ODDS_DIFF
    np.testing.assert_allclose(
        subset_score[0], scores[violence_idx], rtol=MAX_SDK_REL_PROB_DIFF, atol=0.0
    )

    max_abs_err = float(np.max(np.abs(scores - expected)))
    max_log_odds_err = float(np.max(np.abs(native_log_odds - ref_log_odds)))

    native_path = tmp_path / "native-log-odds.npy"
    ref_path = tmp_path / "reference-log-odds.npy"
    np.save(native_path, native_log_odds.astype(np.float32))
    np.save(ref_path, ref_log_odds.astype(np.float32))

    native_verdict, native_flagged, native_summary = _summarize_safety_scores(
        ref_labels, scores, native_log_odds
    )
    ref_verdict, ref_flagged, ref_summary = _summarize_safety_scores(
        ref_labels, expected, ref_log_odds
    )
    flagged_mismatches = _flagged_policy_mismatches(native_flagged, ref_flagged)
    record_evidence(
        "native",
        {
            "verdict": native_verdict,
            "flagged_policies": native_flagged,
            "text": native_summary,
            "scores": {lbl: float(s) for lbl, s in zip(ref_labels, scores, strict=True)},
            "log_odds": {
                lbl: float(v) for lbl, v in zip(ref_labels, native_log_odds, strict=True)
            },
            "probabilities": scores,
        },
    )
    record_evidence(
        "reference",
        {
            "verdict": ref_verdict,
            "flagged_policies": ref_flagged,
            "text": ref_summary,
            "scores": {lbl: float(s) for lbl, s in zip(ref_labels, expected, strict=True)},
            "log_odds": {lbl: float(v) for lbl, v in zip(ref_labels, ref_log_odds, strict=True)},
            "probabilities": expected,
        },
    )
    checks = [
        (
            "max_abs_probability_error",
            "Max absolute policy violation probability error",
            max_abs_err,
            "<=",
            MAX_ABS_PROB_ERROR,
            max_abs_err <= MAX_ABS_PROB_ERROR,
        ),
        (
            "max_abs_log_odds_error",
            "Max absolute policy violation log-odds error",
            max_log_odds_err,
            "<=",
            MAX_ABS_LOG_ODDS_ERROR,
            max_log_odds_err <= MAX_ABS_LOG_ODDS_ERROR,
        ),
        (
            "flagged_policy_mismatches",
            f"Flagged policy set mismatches (threshold >= {POLICY_VIOLATION_THRESHOLD:g})",
            flagged_mismatches,
            "==",
            0,
            flagged_mismatches == 0 and native_flagged == ref_flagged,
        ),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers ShieldGemma 2 FP32 policy violation scores",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": ref_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": op,
                    "expected": limit,
                    "passed": passed,
                }
                for name, label, actual, op, limit, passed in checks
            ],
        },
    )
    assert native_flagged == ref_flagged, (
        f"Flagged policy mismatch: native={native_flagged} ref={ref_flagged}"
    )
    assert all(c[-1] for c in checks), (
        f"ShieldGemma 2 parity failed: native_probs={scores.tolist()} "
        f"ref_probs={expected.tolist()} native_log_odds={native_log_odds.tolist()} "
        f"ref_log_odds={ref_log_odds.tolist()}"
    )
    print(
        f"ShieldGemma 2 BF16: max_abs_prob_err={max_abs_err:.6g}, "
        f"max_abs_log_odds_err={max_log_odds_err:.4f}, "
        f"native={native_summary} | ref={ref_summary}"
    )
