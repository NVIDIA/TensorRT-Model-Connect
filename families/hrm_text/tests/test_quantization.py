# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.hrm_text import calibrate_scales
from families.hrm_text.model import build
from tools.variant_coverage import covers_variant
from families.hrm_text.quantization import (
    FP8_MAX,
    MIN_SCALE,
    PROJECTIONS,
    SCALES_PATH,
    fingerprint,
    identity,
    load_scales,
    projection_names,
    quantize_weight,
)

PUBLISHED = {"hidden_size": 1536, "intermediate_size": 4096, "H_cycles": 2, "L_cycles": 3}
PUBLISHED_KEY = "hrm_text-h1536-l16-i4096-c2x3"


def _table():
    return json.loads(SCALES_PATH.read_text())


def test_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(0, 0.02, (64, 32)).astype(np.float32)
    weight[3, 5] = -0.3
    packed, scale = quantize_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(0.3 / FP8_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.3 / 16
    assert restored[3, 5] == pytest.approx(-0.3)


def test_zero_and_nonfinite_weights():
    packed, scale = quantize_weight(np.zeros((4, 16), np.float32))
    assert scale == MIN_SCALE and not packed.any()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_weight(np.array([[np.nan, 1.0]], np.float32))


def test_recipe_covers_every_projection_of_both_stacks():
    names = projection_names(PUBLISHED, 16)
    assert len(names) == len(set(names)) == 2 * 16 * len(PROJECTIONS) == 256
    assert not [name for name in names if "lm_head" in name or "embed" in name]
    assert fingerprint(PUBLISHED, 16) == PUBLISHED_KEY


def test_committed_scales_cover_the_published_checkpoint():
    entry = _table()[PUBLISHED_KEY]
    assert len(entry["identity"]) == 8 and all(type(value) is float for value in entry["identity"])
    scales = entry["scales"]
    assert sorted(scales) == sorted(projection_names(PUBLISHED, 16))
    assert all(
        type(value) is float and np.isfinite(value) and value > 0 for value in scales.values()
    )
    for projection in PROJECTIONS:
        values = [value for name, value in scales.items() if name.endswith(projection)]
        assert max(values) < 20 * np.median(values), projection


def _scale_file(tmp_path, scales=None, values=None):
    weights = {"model.z_L_init": np.linspace(-0.1, 0.1, 16, dtype=np.float32)}
    config = {**PUBLISHED, "hidden_size": 16, "intermediate_size": 32}
    names = projection_names(config, 1)
    entry = {"identity": identity(weights), "scales": scales or {name: 0.01 for name in names}}
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({fingerprint(config, 1): entry}))
    return path, config, weights, names


def test_load_scales_accepts_the_calibrated_checkpoint(tmp_path):
    path, config, weights, names = _scale_file(tmp_path)
    assert load_scales(config, 1, weights, path) == {name: 0.01 for name in names}


def test_load_scales_rejects_other_configs_and_checkpoints(tmp_path):
    path, config, weights, _ = _scale_file(tmp_path)
    with pytest.raises(ValueError, match="calibrate_scales.py"):
        load_scales({**config, "intermediate_size": 64}, 1, weights, path)
    other = {"model.z_L_init": weights["model.z_L_init"] + np.float32(1e-3)}
    with pytest.raises(ValueError, match="another checkpoint"):
        load_scales(config, 1, other, path)


@pytest.mark.parametrize(
    "bad", [None, 0.0, -1.0, float("inf"), float("nan"), True, "0.1", "missing"]
)
def test_load_scales_rejects_bad_values(tmp_path, bad):
    path, config, weights, names = _scale_file(tmp_path)
    scales = {name: 0.01 for name in names}
    if bad == "missing":
        del scales[names[3]]
    else:
        scales[names[3]] = bad
    path, *_ = _scale_file(tmp_path, scales)
    with pytest.raises(ValueError, match="positive number"):
        load_scales(config, 1, weights, path)


def test_fp8_build_options_are_checked_before_weights(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "hrm_text", "text_generation", "fp16", quantization="fp8"
    )
    with pytest.raises(ValueError, match="precision fp16"):
        build(replace(request, precision="fp32"), None)
    for quantization in ("int8", "nvfp4"):
        with pytest.raises(NotImplementedError, match="none or fp8"):
            build(replace(request, quantization=quantization), None)


def test_quantized_checkpoint_is_refused(tmp_path):
    from transformers import HrmTextConfig

    config = HrmTextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        head_dim=8,
        num_hidden_layers=1,
        H_cycles=2,
        L_cycles=2,
        vocab_size=32,
    ).to_dict()
    config["quantization_config"] = {"quant_method": "modelopt"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "hrm_text", "text_generation", "fp16", quantization="fp8"
    )
    with pytest.raises(ValueError, match="already quantized"):
        build(request, None)


def test_calibration_names_and_prompt_rendering():
    assert (
        calibrate_scales.projection_name("model.H_module.layers.15.mlp.down_proj")
        == "model.H_module.layers.15.mlp.down_proj"
    )
    assert (
        calibrate_scales.projection_name("model.L_module.layers.0.self_attn.gate_proj") is not None
    )
    for other in (
        "lm_head",
        "model.embed_tokens",
        "model.L_module.layers.0.mlp",
        "xmodel.L_module.layers.0.mlp.up_proj",
    ):
        assert calibrate_scales.projection_name(other) is None

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [len(part) for part in text.split()] or [0]

    source, ids = calibrate_scales.render(Tokenizer(), "cot", "a bb ccc dddd", list(range(500)), 2)
    assert source == [
        Tokenizer().encode("<|im_start|><|quad_end|><|object_ref_end|>")[0],
        1,
        2,
        Tokenizer().encode("<|im_end|>")[0],
    ]
    assert ids[: len(source)] == source and len(ids) == calibrate_scales.CAPACITY


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_runs_fp8_projections():
    import tensorrt as trt
    import torch
    from transformers import HrmTextConfig, HrmTextForCausalLM

    from families.hrm_text.model import compile_engine
    from families.hrm_text.quantization import QuantContext

    torch.manual_seed(0)
    reference = HrmTextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=16,
        num_hidden_layers=1,
        H_cycles=2,
        L_cycles=2,
        vocab_size=64,
        max_position_embeddings=16,
        bos_token_id=6,
        eos_token_id=11,
        pad_token_id=5,
    )
    config = reference.to_dict()
    weights = {
        name: value.numpy() for name, value in HrmTextForCausalLM(reference).state_dict().items()
    }
    scales = {name: 6.0 / FP8_MAX for name in projection_names(config, 1)}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    outputs = {}
    for label, quant in (("fp16", None), ("fp8", QuantContext(scales))):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(config, weights, 8, precision="fp16", quant=quant)
        )
        layers = engine.create_engine_inspector().get_engine_information(
            trt.LayerInformationFormat.JSON
        )
        assert ("FP8" in layers) == (quant is not None)
        context = engine.create_execution_context()
        mask = torch.full((1, 8, 8), -1e9, device="cuda")
        mask[0, :, :5] = 0
        tensors = {
            "input_ids": torch.tensor([6, 3, 7, 8, 9, 5, 5, 5], dtype=torch.int32, device="cuda"),
            "attention_mask": mask,
            "last_position": torch.tensor([4], dtype=torch.int32, device="cuda"),
            "hidden_states": torch.empty(8, 32, device="cuda"),
            "logits": torch.empty(1, 64, device="cuda"),
        }
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs[label] = tensors["logits"][0].cpu()
    assert torch.isfinite(outputs["fp8"]).all()
    assert torch.nn.functional.cosine_similarity(outputs["fp8"], outputs["fp16"], 0) > 0.98
