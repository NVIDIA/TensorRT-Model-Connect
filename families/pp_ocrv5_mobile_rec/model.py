# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the native PP-OCRv5 mobile TensorRT plan."""

import json
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata

from .support import HEIGHT, MAX_WIDTH, PAD_WIDTH, describe, validate_processor


def _config(path):
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate PP-OCRv5 mobile config field: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def _plan(weights, recognize, verbose):
    import tensorrt as trt

    from .graph import add_graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, HEIGHT, -1))
    output, constants = add_graph(network, pixels, weights, recognize)
    output.name = "logits" if recognize else "features"
    network.mark_output(output)
    profile = builder.create_optimization_profile()
    lower = (1, 3, HEIGHT, PAD_WIDTH)
    upper = (1, 3, HEIGHT, MAX_WIDTH)
    profile.set_shape("pixel_values", lower, lower, upper)
    if [tuple(shape) for shape in profile.get_shape("pixel_values")] != [lower, lower, upper]:
        raise RuntimeError("could not configure the PP-OCRv5 mobile image width profile")
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("could not register the PP-OCRv5 mobile image width profile")
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    plan = builder.build_serialized_network(network, config)
    # TensorRT borrows array storage until engine building is finished.
    constants.clear()
    if plan is None:
        raise RuntimeError("TensorRT failed to build PP-OCRv5 mobile")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_ocrv5_mobile_rec does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pp_ocrv5_mobile_rec does not support max_prefill_tokens")
    config = _config(Path(request.model_dir) / "config.json")
    support = describe(ModelMetadata(config=config, model_index={}))
    if support is None:
        raise ValueError("unsupported PP-OCRv5 mobile model configuration")
    if request.task not in support.tasks or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("PP-OCRv5 mobile requires a supported task on the FP32 trt backend")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length not in (None, 1)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height not in (None, 0)
        or request.image_width not in (None, 0)
    ):
        raise ValueError("PP-OCRv5 mobile requires an unquantized single-image dynamic-width build")
    characters = validate_processor(_config(Path(request.model_dir) / "preprocessor_config.json"))

    from safetensors.numpy import load_file

    weights = load_file(Path(request.model_dir) / "model.safetensors")
    recognize = request.task == "images_text_to_text"
    plan = _plan(weights, recognize, request.verbose)
    writer.set_header(family="pp_ocrv5_mobile_rec", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    if recognize:
        writer.add_bytes(
            "characters.json", json.dumps(characters, ensure_ascii=False).encode("utf-8")
        )
