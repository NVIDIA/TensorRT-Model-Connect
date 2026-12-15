# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity, default-task and image-metric controls for stable_diffusion_3."""

import pytest

from tensorrt_model_connect.model_support import ModelMetadata

from families.stable_diffusion_3 import config
from families.stable_diffusion_3.support import describe
from families.stable_diffusion_3.tests.test_e2e import (
    CASES,
    _assert_parity,
    _quantize_reference,
    _thresholds,
)

# The component layout of a StableDiffusion3Pipeline snapshot such as SD3.5 Medium.
_SD35_MEDIUM_INDEX = {
    "_class_name": "StableDiffusion3Pipeline",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
    "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
    "text_encoder_3": ["transformers", "T5EncoderModel"],
    "tokenizer": ["transformers", "CLIPTokenizer"],
    "tokenizer_2": ["transformers", "CLIPTokenizer"],
    "tokenizer_3": ["transformers", "T5TokenizerFast"],
    "transformer": ["diffusers", "SD3Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
}


def test_sd3_pipeline_resolves_to_this_family_with_text_to_image():
    support = describe(ModelMetadata({}, _SD35_MEDIUM_INDEX))
    assert support is not None
    assert support.default_task == "text_to_image"
    assert support.tasks == ("text_to_image",)
    assert support.default_precision == "bf16"


def test_other_diffusers_pipelines_are_not_claimed():
    for pipeline in ("StableDiffusionPipeline", "StableDiffusionXLPipeline", "FluxPipeline",
                     "StableDiffusion3Img2ImgPipeline", "StableDiffusion3ControlNetPipeline"):
        assert describe(ModelMetadata({}, {"_class_name": pipeline})) is None


def test_transformers_configs_are_not_claimed():
    assert describe(ModelMetadata({"model_type": "t5", "architectures": ["T5EncoderModel"]}, {})) is None


def test_nonfinite_reference_is_rejected():
    np = pytest.importorskip("numpy")
    native = np.random.default_rng(0).random((4, 4, 3), dtype=np.float32)
    reference = native.copy()
    reference[0, 0, 0] = np.nan
    with pytest.raises(AssertionError, match="reference stable_diffusion_3 image is not finite"):
        _assert_parity(native, reference, _thresholds("stable-diffusion-3.5-medium"))


@pytest.mark.parametrize(("height", "width"), [(0, 512), (512, 0), (-16, 512), (512, -16)])
def test_invalid_image_geometry_fails_before_loading_configs(tmp_path, height, width):
    with pytest.raises(ValueError, match="must be positive"):
        config.resolve(tmp_path, height=height, width=width, max_sequence_length=256)


@pytest.mark.parametrize("shift", [1e-9, 1e300, float("inf")])
def test_scheduler_rejects_nonfinite_float32_endpoints(shift):
    with pytest.raises(NotImplementedError, match="scheduler"):
        config._check_scheduler({"shift": shift})


@pytest.mark.parametrize(("field", "value"), [
    ("scaling_factor", 0.0), ("scaling_factor", 1e-60),
    ("scaling_factor", 1e300), ("shift_factor", float("nan")),
])
def test_vae_factors_must_be_usable_float32_values(field, value):
    vae = {
        "use_post_quant_conv": False,
        "act_fn": "silu",
        "up_block_types": ["UpDecoderBlock2D"],
        "latent_channels": 16,
        "block_out_channels": [64],
        "layers_per_block": 1,
        "norm_num_groups": 32,
        "out_channels": 3,
        "scaling_factor": 1.0,
        "shift_factor": 0.0,
        field: value,
    }
    with pytest.raises(NotImplementedError, match=field):
        config._check_vae(vae)


def test_reference_matches_the_png_writers_rounding():
    np = pytest.importorskip("numpy")
    pixels = np.array([-1.0, 0.5 / 255.0, 2.5 / 255.0, 1.5], dtype=np.float32)
    assert _quantize_reference(pixels).tolist() == [0, 1, 3, 255]


@pytest.mark.parametrize("threshold_case", sorted(CASES), ids=lambda name: f"control-{name}")
def test_parity_metrics_reject_a_different_image(threshold_case: str) -> None:
    """The case's thresholds must fail an image that is not the reference."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    # A smooth reference with texture, and the same picture mirrored.
    height, width = 64, 64
    y, x = np.mgrid[0:height, 0:width] / 64.0
    reference = np.stack([0.5 + 0.4 * np.sin(6 * x + 2 * y), 0.5 + 0.4 * np.cos(5 * y),
                          0.5 + 0.2 * np.sin(9 * x * y)], axis=2).astype(np.float32)
    reference += rng.normal(0.0, 0.02, reference.shape).astype(np.float32)
    mirrored = reference[:, ::-1].copy()
    with pytest.raises(AssertionError):
        _assert_parity(mirrored, reference, _thresholds(threshold_case))
