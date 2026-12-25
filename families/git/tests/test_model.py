# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant
from families.git.model import build, geometry, load_weights


def test_single_image_prefix_geometry():
    from transformers import GitConfig

    config = GitConfig().to_dict()
    assert geometry(config) == 197
    with pytest.raises(NotImplementedError, match="one image"):
        geometry({**config, "num_image_with_embedding": 6})
    with pytest.raises(NotImplementedError, match="QuickGELU"):
        geometry({**config, "vision_config": {**config["vision_config"], "hidden_act": "gelu"}})


def test_checkpoint_requires_visual_projection(tmp_path):
    from safetensors.torch import save_file
    from transformers import GitConfig, GitForCausalLM, GitVisionConfig

    vision = GitVisionConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                             num_attention_heads=2, image_size=8, patch_size=4)
    config = GitConfig(vision_config=vision.to_dict(), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                       num_attention_heads=4, vocab_size=64, max_position_embeddings=16, tie_word_embeddings=False)
    weights = dict(GitForCausalLM(config).state_dict())
    del weights["git.visual_projection.visual_projection.0.weight"]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="visual_projection.0.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "git", "vision_language_generation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "text_generation"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}, {"video_num_frames": 6}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)



def _check_graph_precision(precision, product_dtype):
    import tensorrt as trt
    from transformers import GitConfig, GitForCausalLM, GitVisionConfig
    from families.git.model import Graph, compile_engine

    vision = GitVisionConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                             num_attention_heads=2, image_size=8, patch_size=4)
    config = GitConfig(vision_config=vision.to_dict(), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                       num_attention_heads=4, vocab_size=64, max_position_embeddings=16)
    weights = {name: value.numpy() for name, value in GitForCausalLM(config).state_dict().items()}
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    for component in ("vision", "prefill", "decoder"):
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        getattr(Graph(network, config.to_dict(), weights, 8, precision), component)()
        layers = [network.get_layer(i) for i in range(network.num_layers)]
        products = [layer for layer in layers if layer.type == trt.LayerType.MATRIX_MULTIPLY]
        assert products and all(layer.get_output(0).dtype == product_dtype for layer in products), component
        engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 8, component,
                                                                precision=precision))
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        assert {engine.get_tensor_dtype(name) for name in names} <= {trt.float32, trt.int32}, component


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_graph_keeps_fp32_io():
    import tensorrt as trt

    _check_graph_precision("fp16", trt.float16)


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_fp32_graph():
    import tensorrt as trt

    _check_graph_precision("fp32", trt.float32)
