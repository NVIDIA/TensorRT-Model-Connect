# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an FP32 Shap-E text-to-mesh bundle."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .support import TASK


def _build_plan(builder, logger, path):
    import tensorrt as trt

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Shap-E ONNX import failed for {path.stem}: {errors}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    result = builder.build_serialized_network(network, config)
    if result is None:
        raise RuntimeError(f"Shap-E could not build TensorRT engine for {path.stem}")
    return result


def _tokenizer(root):
    root = root / "tokenizer"
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
    merges = (root / "merges.txt").read_text(encoding="utf-8").splitlines()
    if not merges or not merges[0].startswith("#version"):
        raise ValueError("Shap-E CLIP merges are missing the BPE version header")
    return {"vocab": vocab, "merges": [line for line in merges[1:] if line]}


def _config(pipeline, steps):
    from .onnx_export import EMBEDDING, LATENT_COUNT, LATENT_DIM, WEIGHT_DIMS

    prior = pipeline.prior.config
    renderer = pipeline.shap_e_renderer
    cfg = renderer.config
    if (
        (prior.num_embeddings, prior.embedding_dim, prior.embedding_proj_dim)
        != (LATENT_COUNT, LATENT_DIM, EMBEDDING)
        or tuple(tuple(x) for x in cfg.param_shapes) != tuple((256, x) for x in WEIGHT_DIMS)
        or tuple(cfg.param_names) != tuple(f"nerstf.mlp.{i}.weight" for i in range(len(WEIGHT_DIMS)))
        or cfg.insert_direction_at != 4
        or cfg.n_hidden_layers != 6
        or not pipeline.scheduler.config.use_karras_sigmas
        or pipeline.scheduler.config.prediction_type != "sample"
        or not pipeline.scheduler.config.clip_sample
        or pipeline.scheduler.config.clip_sample_range != 1.0
    ):
        raise ValueError("Unsupported Shap-E checkpoint graph or schedule")
    pipeline.scheduler.set_timesteps(steps)
    decoder = renderer.mesh_decoder
    return {
        "sigmas": pipeline.scheduler.sigmas.tolist(),
        "timesteps": pipeline.scheduler.timesteps.tolist(),
        "initial_sigma": float(pipeline.scheduler.init_noise_sigma),
        "cases": [tris[keep].flatten().tolist() for tris, keep in zip(decoder.cases, decoder.masks, strict=True)],
    }


def build(request, writer):
    if request.task != TASK or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("Shap-E supports FP32 TensorRT text-to-mesh generation")
    if request.dynamic_kv_cache:
        raise NotImplementedError("shap_e does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("shap_e does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.max_sequence_length not in (None, 77)
        or request.mtp_seq_len is not None
        or request.image_width is not None
        or request.image_height is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Shap-E supports one prompt with at most 77 CLIP tokens")
    from diffusers import ShapEPipeline
    import tensorrt as trt

    from .onnx_export import STEPS, export_networks

    root = Path(request.model_dir)
    pipeline = ShapEPipeline.from_pretrained(root, local_files_only=True, use_safetensors=False)
    writer.set_header(family="shap_e", task=request.task, backend=request.backend)
    writer.add_json("tokenizer.json", _tokenizer(root))
    writer.add_json("runtime.json", _config(pipeline, STEPS))
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    with TemporaryDirectory(prefix="trtmc-shap-e-") as temporary:
        for name, graph in export_networks(pipeline, Path(temporary)):
            result = _build_plan(builder, logger, graph)
            writer.add_bytes(f"{name}.plan", memoryview(result))
