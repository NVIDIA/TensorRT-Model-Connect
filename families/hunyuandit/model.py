# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an offline TensorRT bundle with HunyuanDiT's four components."""

from contextlib import ExitStack
from pathlib import Path

from .checkpoint import IMAGE_SIZE, ComponentWeights, validate_snapshot
from .tokenizer_asset import tokenizer_assets


def _write_engine(root, writer, component, define, precision, verbose, quantization=None):
    import tensorrt as trt

    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flag)
    graph = Graph(network, precision)
    with ExitStack() as stack:
        weights = ComponentWeights(stack, root, component)
        quant = None
        if quantization is None:
            define(graph, weights)
        else:
            from .quantization import denoiser_quantization

            quant = denoiser_quantization(weights, quantization)
            define(graph, weights, quant)
        config = builder.create_builder_config()
        config.builder_optimization_level = 3 if component == "transformer" else 1
        config.clear_flag(trt.BuilderFlag.TF32)
        if quant is not None:
            quant.configure(config)
        if any(-1 in network.get_input(i).shape for i in range(network.num_inputs)):
            profile = builder.create_optimization_profile()
            for i in range(network.num_inputs):
                inp = network.get_input(i)
                dims = tuple(inp.shape)
                if -1 in dims:
                    low = tuple(1 if d == -1 else d for d in dims)
                    high = tuple(2 if d == -1 else d for d in dims)
                    profile.set_shape(inp.name, low, high, high)
            config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build HunyuanDiT's {component} engine")
        with writer.open_section(f"{component}.plan") as section:
            section.write(memoryview(plan))


def build(request, writer) -> None:
    """Build the published single-device text-to-image profile."""
    if request.task != "text_to_image" or request.backend != "trt":
        raise ValueError("HunyuanDiT serves text_to_image with the TRT backend")
    if request.precision != "bf16":
        raise ValueError("HunyuanDiT builds in BF16")
    if request.image_height not in (None, IMAGE_SIZE) or request.image_width not in (
        None,
        IMAGE_SIZE,
    ):
        raise ValueError("HunyuanDiT supports a 1024x1024 image profile")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("HunyuanDiT builds for one image on one device")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8"):
        raise ValueError(f"HunyuanDiT quantization must be none or fp8, not {quantization!r}")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise ValueError("HunyuanDiT uses the published diffusion and text profile")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("hunyuandit does not support max_prefill_tokens")

    if request.dynamic_kv_cache:
        raise NotImplementedError("hunyuandit does not support dynamic_kv_cache")
    root = Path(request.model_dir)
    validate_snapshot(root)
    bert_tokenizer, t5_tokenizer = tokenizer_assets(root)

    from .bert_builder import build_bert_network
    from .dit_builder import build_denoiser_network
    from .t5_builder import build_text_encoder_network
    from .vae_builder import build_vae_decoder_network

    writer.set_header(family="hunyuandit", task=request.task, backend=request.backend)
    writer.add_bytes("bert_tokenizer.json", bert_tokenizer)
    writer.add_bytes("t5_tokenizer.json", t5_tokenizer)
    components = (
        ("text_encoder", build_bert_network),
        ("text_encoder_2", build_text_encoder_network),
        ("transformer", build_denoiser_network),
        ("vae", build_vae_decoder_network),
    )
    for component, define in components:
        _write_engine(
            root,
            writer,
            component,
            define,
            request.precision,
            request.verbose,
            quantization if component == "transformer" else None,
        )
