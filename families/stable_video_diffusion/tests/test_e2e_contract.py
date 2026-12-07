# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the E2E module's case selection and frame comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from . import test_e2e as e2e


class _Config:
    def __init__(self, **options):
        self.options = options

    def getoption(self, name):
        return self.options.get(name)


class _Metafunc:
    fixturenames = ("case_name", "tmp_path")

    def __init__(self, **options):
        self.config = _Config(**options)
        self.parametrized = []

    def parametrize(self, name, values, ids):
        self.parametrized.append((name, list(ids)))


def _generate(**options):
    metafunc = _Metafunc(**options)
    e2e.pytest_generate_tests(metafunc)
    return metafunc.parametrized


class _Item:
    """A collected test item with the given parameters."""

    def __init__(self, originalname="test_e2e", **params):
        self.originalname = originalname
        self.callspec = type("Callspec", (), {"params": params})()


def test_an_explicit_selection_fails_when_no_testcase_matches(tmp_path):
    models_file = tmp_path / "models.txt"
    models_file.write_text("stable_video_diffusion\n", encoding="utf-8")
    # The family, one of its manifests or one of its cases, each with a case it selects.
    selections = [
        ({"--e2e-model": ["stable_video_diffusion"]}, "svd-xt-fp32"),
        ({"--e2e-model": ["svd-xt"]}, "svd-xt-fp16"),
        ({"--e2e-model": ["svd-xt-fp16-l0"]}, "svd-xt-fp16-l0"),
        ({"--e2e-models-file": str(models_file)}, "svd-xt-fp32"),
    ]
    for selection, case in selections:
        # Pytest would skip the empty parametrization, and the run would pass without a test.
        with pytest.raises(pytest.UsageError,
                           match="its testcases are svd-xt-fp16, svd-xt-fp16-l0, svd-xt-fp32"):
            _generate(**selection, **{"--e2e-testcase": ["svd-xt-fp32-typo"]})
        assert _generate(**selection, **{"--e2e-testcase": [case]}) == [("case_name", [case])]
    # A selection of another family still skips this module.
    assert _generate(**{"--e2e-model": ["wavlm"],
                        "--e2e-testcase": ["wavlm-libri-clean-100h-large"]}) == [("case_name", [])]


def test_a_testcase_only_selection_matching_no_case_fails_at_run_time():
    # Without --e2e-model another family of the session may own the testcase: one item decides at
    # run time instead of an empty parametrization that pytest would skip.
    assert _generate(**{"--e2e-testcase": ["svd-xt-fp32-typo"]}) == [
        ("case_name", [e2e.UNMATCHED_TESTCASES])]
    assert _generate(**{"--e2e-testcase": ["svd-xt-fp32"]}) == [("case_name", ["svd-xt-fp32"])]
    session = [_Item(case_name=e2e.UNMATCHED_TESTCASES),
               _Item(case_name="wavlm-libri-clean-100h-large"),
               _Item(manifest={}, case={"name": "clef-flash-invoice"})]
    typo = _Config(**{"--e2e-testcase": ["svd-xt-fp32-typo"]})
    with pytest.raises(pytest.fail.Exception, match="matches no E2E case collected in this"):
        e2e._require_collected_testcases(typo, session)
    # The placeholder item does not count as a case.
    placeholder = _Config(**{"--e2e-testcase": [e2e.UNMATCHED_TESTCASES]})
    with pytest.raises(pytest.fail.Exception, match="matches no E2E case collected in this"):
        e2e._require_collected_testcases(placeholder, session)
    # Another family of the session owns the testcase, as a case name or a case's name: nothing
    # to run here.
    for owned_case in ("wavlm-libri-clean-100h-large", "clef-flash-invoice"):
        owned = _Config(**{"--e2e-testcase": [owned_case]})
        with pytest.raises(pytest.skip.Exception, match="no stable_video_diffusion testcase"):
            e2e._require_collected_testcases(owned, session)
    # A test that is not an E2E does not own a case.
    with pytest.raises(pytest.fail.Exception):
        e2e._require_collected_testcases(
            owned, [_Item(originalname="test_support", case={"name": "clef-flash-invoice"})])


def test_the_official_run_restores_the_tf32_settings(monkeypatch):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    during = []

    class _Refused:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            during.append((torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32))
            raise RuntimeError("no checkpoint in this test")

    monkeypatch.setattr(diffusers, "StableVideoDiffusionPipeline", _Refused)
    _, manifest, case = e2e.CASES["svd-xt-fp32"]
    saved = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    try:
        for matmul in ("high", "medium"):
            torch.set_float32_matmul_precision(matmul)
            torch.backends.cudnn.allow_tf32 = True
            with pytest.raises(RuntimeError, match="no checkpoint"):
                e2e._official(Path("unused"), manifest, case, Path("unused.png"), "fp32")
            assert torch.get_float32_matmul_precision() == matmul
            assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cudnn.allow_tf32 = saved[1]
    assert during == [("highest", False), ("highest", False)]


def test_frame_comparisons_refuse_clips_of_different_shapes():
    clip = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    # A truncated reference would be compared on its frames only.
    with pytest.raises(AssertionError, match="clip shapes differ"):
        e2e._frame_psnrs(clip, clip[:2])
    # One row would be broadcast over the whole image.
    with pytest.raises(AssertionError, match="image shapes differ"):
        e2e._psnr(clip[0], clip[0, :1])
    assert e2e._frame_psnrs(clip, clip.copy()) == [99.0, 99.0, 99.0]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_quantization_refuses_nonfinite_frames(value):
    frames = np.full((1, 2, 2, 3), 0.5, dtype=np.float32)
    frames[0, 0, 0, 0] = value
    with pytest.raises(AssertionError, match="finite"):
        e2e._quantize(frames)


def test_windowed_ssim_checks_shapes_and_separates_degraded_clips():
    rng = np.random.default_rng(0)
    clip = rng.integers(0, 256, size=(3, 16, 24, 3), dtype=np.uint8)
    assert e2e._frame_ssims(clip, clip.copy()) == pytest.approx([1.0, 1.0, 1.0])
    # A 4x4 block blur destroys fine local structure while keeping coarse brightness.
    blurred = clip.reshape(3, 4, 4, 6, 4, 3).mean(axis=(2, 4), keepdims=True)
    blurred = np.broadcast_to(blurred, (3, 4, 4, 6, 4, 3)).reshape(clip.shape).astype(np.uint8)
    assert float(np.mean(e2e._frame_ssims(blurred, clip))) < 0.5
    # Luminance-preserving color errors (R/B channel swap or R +16 / B -16 shift) must not
    # score 1.0 as luminance-averaged SSIM would.
    assert e2e._windowed_ssim(clip[0, ..., ::-1].copy(), clip[0]) < 0.5
    mid = np.full((16, 24, 3), 128, dtype=np.uint8)
    shifted = mid.copy()
    shifted[..., 0] = 144
    shifted[..., 2] = 112
    assert e2e._windowed_ssim(shifted, mid) < 0.999
    with pytest.raises(AssertionError, match="clip shapes differ"):
        e2e._frame_ssims(clip, clip[:2])
    with pytest.raises(AssertionError, match="image shapes differ"):
        e2e._windowed_ssim(clip[0], clip[0, :8])
    with pytest.raises(AssertionError, match="smaller than"):
        e2e._windowed_ssim(clip[0, :4, :8], clip[0, :4, :8])
    with pytest.raises(AssertionError, match="divisible"):
        e2e._windowed_ssim(clip[0, :12, :16], clip[0, :12, :16])


def test_fp16_shortfall_is_informational_without_a_bound_and_enforced_with_one():
    native_psnrs = [28.29, 38.08, 47.87]
    official_psnrs = [39.65, 42.93, 46.21]
    expected_shortfall = float(np.mean(official_psnrs)) - float(np.mean(native_psnrs))

    # Full-size svd-xt-fp16: no shortfall bound -> informational observation, no enforced check.
    full_thresholds = e2e._thresholds("svd-xt-fp16")
    assert "max_mean_psnr_shortfall_vs_official_fp16_db" not in full_thresholds
    assert full_thresholds["min_frame_psnr_vs_official_fp32"] == 25.0
    assert full_thresholds["min_mean_psnr_vs_official_fp32"] == 35.0
    assert full_thresholds["min_frame_ssim_vs_official_fp32"] == 0.86
    assert full_thresholds["min_mean_ssim_vs_official_fp32"] == 0.9
    observation, check, limit = e2e._evaluate_fp16_shortfall(
        native_psnrs, official_psnrs, full_thresholds)
    assert observation["enforced"] is False
    assert observation["scope"] == "independent_reference"
    assert observation["mean_psnr_shortfall_vs_official_fp16_db"] == pytest.approx(
        expected_shortfall)
    assert check is None
    assert limit is None

    # L0 svd-xt-fp16-l0 keeps its passing 2.2 dB shortfall bound enforced.
    l0_thresholds = e2e._thresholds("svd-xt-fp16-l0")
    assert l0_thresholds["max_mean_psnr_shortfall_vs_official_fp16_db"] == 2.2
    observation, check, limit = e2e._evaluate_fp16_shortfall(
        native_psnrs, official_psnrs, l0_thresholds)
    assert observation["enforced"] is True
    assert limit == 2.2
    assert check is not None
    assert check["name"] == "mean_psnr_shortfall_vs_official_fp16"
    assert check["expected"] == 2.2
    assert check["passed"] is False
    # Passing shortfall under the same L0 bound.
    _, passing_check, _ = e2e._evaluate_fp16_shortfall([40.0, 41.0], [41.5, 41.5], l0_thresholds)
    assert passing_check is not None and passing_check["passed"] is True
    # Reject explicit null, string, boolean, and non-finite bounds.
    for bad in (None, "2.2", True, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="invalid FP16 shortfall threshold"):
            e2e._evaluate_fp16_shortfall(
                native_psnrs, official_psnrs, {"max_mean_psnr_shortfall_vs_official_fp16_db": bad})


def test_reference_checks_pass_with_informational_shortfall_and_reject_degraded_ssim(tmp_path):
    from tools import e2e_evidence
    from tools.e2e_report import render_case

    rng = np.random.default_rng(1)
    exact = rng.integers(32, 224, size=(3, 16, 24, 3), dtype=np.uint8)
    # Official FP16 offset by +1 (~48.13 dB); native FP16 offset by +2 (~42.11 dB -> shortfall
    # ~6.02 dB, above the retired 4.0 dB bound, while clearing FP32 PSNR >= 35 dB and SSIM >= 0.90).
    official_fp16 = (exact.astype(np.int16) + 1).astype(np.uint8)
    native = (exact.astype(np.int16) + 2).astype(np.uint8)
    references = {"fp32": exact, "fp16": official_fp16}

    full_thresholds = e2e._thresholds("svd-xt-fp16")
    checks, observation = e2e._evaluate_reference_checks(
        "svd-xt-fp16", "fp16", native, references, full_thresholds)
    names = {row["name"]: row for row in checks}
    assert set(names) == {
        "min_frame_psnr_vs_official_fp32",
        "mean_frame_psnr_vs_official_fp32",
        "min_frame_ssim_vs_official_fp32",
        "mean_frame_ssim_vs_official_fp32",
    }
    assert all(row["passed"] for row in checks)
    assert observation is not None and observation["enforced"] is False
    assert observation["official_fp16_mean_frame_psnr_vs_fp32_db"] == pytest.approx(48.13, abs=0.01)
    assert observation["native_mean_frame_psnr_vs_fp32_db"] == pytest.approx(42.11, abs=0.01)
    assert observation["mean_psnr_shortfall_vs_official_fp16_db"] == pytest.approx(6.02, abs=0.01)

    # Verify rendered evidence report shows "Reference checks passed" with informational
    # shortfall recorded separately from enforced reference_comparison checks.
    recorder = e2e_evidence.Evidence(
        tmp_path / "evidence", family="stable_video_diffusion", case="svd-xt-fp16",
        source_revision="0" * 40, roots=(tmp_path,))
    token = e2e_evidence._ACTIVE.set(recorder)
    try:
        native_video = e2e._animation(native, 7, tmp_path / "native-fp16.gif")
        e2e_evidence.record_evidence("native", {"shape": list(native.shape)})
        e2e_evidence.record_evidence("official_fp16_observation", observation)
        e2e._record_reference(references, 7, tmp_path, native_video, "fp16", checks,
                              fp16_enforced=False)
    finally:
        e2e_evidence._ACTIVE.reset(token)
    recorder.finish("passed")
    html = render_case(recorder.data, recorder.directory)
    assert "Reference checks passed" in html
    assert "official_fp16_observation" in html
    assert recorder.data["official_fp16_observation"]["enforced"] is False

    # Degraded local structure (4x4 block blur) fails the mean windowed SSIM gate.
    blurred = exact.reshape(3, 4, 4, 6, 4, 3).mean(axis=(2, 4), keepdims=True)
    blurred = np.broadcast_to(blurred, (3, 4, 4, 6, 4, 3)).reshape(exact.shape).astype(np.uint8)
    degraded_checks, _ = e2e._evaluate_reference_checks(
        "svd-xt-fp16", "fp16", blurred, references, full_thresholds)
    degraded = {row["name"]: row for row in degraded_checks}
    assert degraded["mean_frame_ssim_vs_official_fp32"]["passed"] is False

    # A single degraded frame in a 10-frame clip passes clip-mean SSIM and PSNR floors,
    # and is caught by min_frame_ssim_vs_official_fp32.
    long_exact = rng.integers(112, 144, size=(10, 16, 24, 3), dtype=np.uint8)
    one_bad = long_exact.copy()
    frame_blur = long_exact[-1].reshape(4, 4, 6, 4, 3).mean(axis=(1, 3), keepdims=True)
    one_bad[-1] = np.broadcast_to(frame_blur, (4, 4, 6, 4, 3)).reshape(16, 24, 3).astype(np.uint8)
    one_bad_checks, _ = e2e._evaluate_reference_checks(
        "svd-xt-fp16", "fp16", one_bad, {"fp32": long_exact}, full_thresholds)
    one_bad_by_name = {row["name"]: row for row in one_bad_checks}
    assert one_bad_by_name["min_frame_psnr_vs_official_fp32"]["passed"] is True
    assert one_bad_by_name["mean_frame_psnr_vs_official_fp32"]["passed"] is True
    assert one_bad_by_name["mean_frame_ssim_vs_official_fp32"]["passed"] is True
    assert one_bad_by_name["min_frame_ssim_vs_official_fp32"]["passed"] is False

    # L0 still enforces the 2.2 dB shortfall bound and fails when shortfall exceeds it.
    l0_checks, l0_obs = e2e._evaluate_reference_checks(
        "svd-xt-fp16-l0", "fp16", native, references, e2e._thresholds("svd-xt-fp16-l0"))
    l0_by_name = {row["name"]: row for row in l0_checks}
    assert l0_obs is not None and l0_obs["enforced"] is True
    assert l0_by_name["mean_psnr_shortfall_vs_official_fp16"]["passed"] is False
