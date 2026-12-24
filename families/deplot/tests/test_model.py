# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.deplot.model import DEFAULT_PROMPT, required_shapes, resolve_config


def _config():
    return {
        "model_type": "pix2struct",
        "vision_config": {
            "hidden_size": 32,
            "d_ff": 48,
            "d_kv": 8,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "patch_embed_hidden_size": 48,
            "seq_len": 32,
        },
        "text_config": {
            "hidden_size": 32,
            "d_ff": 48,
            "d_kv": 8,
            "num_heads": 4,
            "num_layers": 2,
            "vocab_size": 73,
            "tie_word_embeddings": False,
        },
    }


def test_config_preserves_pix2struct_gated_activation_and_independent_head():
    config = resolve_config(_config())
    assert config["vision_config"]["dense_act_fn"] == "gelu_new"
    assert config["text_config"]["tie_word_embeddings"] is False
    assert DEFAULT_PROMPT == "Generate underlying data table of the figure below:"
    shapes = required_shapes(config)
    assert shapes["encoder.embeddings.patch_projection.weight"] == (32, 48)
    assert shapes["decoder.layer.0.self_attention.attention.relative_attention_bias.weight"] == (
        32,
        4,
    )


def test_config_rejects_different_math_and_invalid_geometry():
    raw = _config()
    raw["text_config"]["tie_word_embeddings"] = True
    with pytest.raises(NotImplementedError, match="separate"):
        resolve_config(raw)
    raw = _config()
    raw["vision_config"]["hidden_size"] = 0
    with pytest.raises(ValueError, match="hidden_size"):
        resolve_config(raw)


def _request(tmp_path, **overrides):
    from types import SimpleNamespace

    fields = dict(
        dynamic_kv_cache=False,
        max_prefill_tokens=None,
        task="images_text_to_text",
        backend="trt",
        model_dir=tmp_path,
        precision="bf16",
        quantization=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        fp32_layers=(),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_build_accepts_fp32_and_bf16_only(tmp_path):
    from families.deplot.model import build

    for precision in ("fp16", "int8"):
        with pytest.raises(ValueError, match="precision"):
            build(_request(tmp_path, precision=precision), None)


def test_tiny_bf16_engines_follow_the_fp32_engines():
    np = pytest.importorskip("numpy")
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")

    from families.deplot.model import compile_engine

    config = resolve_config(_config())
    rng = np.random.default_rng(0)
    weights = {
        name: (rng.standard_normal(shape) * 0.2 + (1.0 if "norm" in name else 0.0)).astype(
            np.float32
        )
        for name, shape in required_shapes(config).items()
    }
    patches = np.zeros((12, 50), np.float32)
    patches[:9, :2] = [(row + 1, col + 1) for row in range(3) for col in range(3)]
    patches[:9, 2:] = rng.normal(0, 0.5, (9, 48))
    mask = torch.tensor([1.0] * 9 + [0.0] * 3)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def run(plan, inputs):
        engine = runtime.deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        tensors = {name: value.cuda() for name, value in inputs.items()}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            assert engine.get_tensor_dtype(name) in (trt.float32, trt.int32), name
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                tensors[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: tensor.cpu() for name, tensor in tensors.items() if name not in inputs}

    results = {}
    for precision in ("fp32", "bf16"):
        encoded = run(
            compile_engine(config, weights, 12, 8, "encoder", precision=precision),
            {"flattened_patches": torch.from_numpy(patches), "source_mask": mask},
        )
        state = dict(encoded)
        for layer in range(2):
            for part in "kv":
                state[f"past_{part}_{layer}"] = torch.zeros(8, 32)
        decoded = run(
            compile_engine(config, weights, 12, 8, "decoder", precision=precision),
            {
                **state,
                "input_ids": torch.tensor([5], dtype=torch.int32),
                "position": torch.tensor([0], dtype=torch.int32),
                "source_mask": mask,
            },
        )
        results[precision] = {**encoded, **decoded}
    for name, expected in results["fp32"].items():
        actual = results["bf16"][name]
        assert torch.isfinite(actual).all(), name
        if expected.abs().max() > 0:
            cosine = torch.nn.functional.cosine_similarity(
                actual.flatten(), expected.flatten(), dim=0
            )
            assert cosine > 0.999, (name, float(cosine))
