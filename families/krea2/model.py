# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the TensorRT engines of the distilled Krea 2 image pipeline."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorrt as trt
import torch
from torch.torch_version import TorchVersion

from .networks import DenoiserInput, DenoiserOutput, ImageDecoder, TextEncoder
from .plan_stream import PlanWriter
from .quantization import SUPPORTED, apply, load_activation_scales, onnx_translations, scale_key


def _write_engine(builder, logger, model, inputs, names, outputs, section, writer, root, *, dynamo,
                  quantized=False):
    path = root / (section + ".onnx")
    # The quantized projections lower their custom ops to Q/DQ and TensorRT's FP4 quantize.
    translations = onnx_translations() if quantized else None
    with torch.inference_mode():
        torch.onnx.export(
            model.eval(), inputs, str(path), input_names=names, output_names=outputs,
            dynamo=dynamo, opset_version=23 if dynamo else 18, external_data=True,
            custom_translation_table=translations,
        )
    if section == "image":
        path = _decompose_vae_attention(path)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        issues = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"cannot convert Krea 2 {section} to TensorRT:\n{issues}")
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    if quantized:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    with writer.open_section(section + ".plan") as plan:
        stream = PlanWriter(plan)
        if not builder.build_serialized_network_to_stream(network, config, stream):
            raise RuntimeError(f"failed to serialize Krea 2 {section}")


def _decompose_vae_attention(path):
    import onnx
    from onnx import TensorProto, helper

    # The image decoder has one 384-channel attention head. Express the
    # FP32 accumulation explicitly for TensorRT's matrix multiplication path.
    model = onnx.load(path, load_external_data=False)
    attention = [node for node in model.graph.node if node.op_type == "Attention"]
    if len(attention) != 1 or len(attention[0].input) != 3 or len(attention[0].output) != 1:
        raise ValueError("unsupported Krea 2 VAE attention export")
    original = attention[0]
    query, key, value = original.input
    prefix = "krea2_image_attention_"
    nodes = [
        helper.make_node("Cast", [tensor], [prefix + name], to=TensorProto.FLOAT)
        for tensor, name in zip((query, key, value), ("query", "key", "value"), strict=True)
    ]
    nodes += [
        helper.make_node("Transpose", [prefix + "key"], [prefix + "key_t"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", [prefix + "query", prefix + "key_t"], [prefix + "scores"]),
        helper.make_node("Mul", [prefix + "scores", prefix + "scale"], [prefix + "scaled"]),
        helper.make_node("Softmax", [prefix + "scaled"], [prefix + "weights"], axis=-1),
        helper.make_node("MatMul", [prefix + "weights", prefix + "value"], [prefix + "context"]),
        helper.make_node("Cast", [prefix + "context"], list(original.output), to=TensorProto.BFLOAT16),
    ]
    index = list(model.graph.node).index(original)
    del model.graph.node[index]
    for offset, node in enumerate(nodes):
        model.graph.node.insert(index + offset, node)
    model.graph.initializer.append(
        helper.make_tensor(prefix + "scale", TensorProto.FLOAT, [], [384 ** -0.5]),
    )
    destination = path.with_stem(path.stem + "-decomposed")
    onnx.save(model, destination)
    return destination


def _tokenizer_document(path):
    contents = path.read_bytes()
    tokenizer = json.loads(contents)
    model = tokenizer["model"]
    stages = tokenizer["pre_tokenizer"]["pretokenizers"]
    if (
        model["type"] != "BPE" or model["byte_fallback"] or model["ignore_merges"]
        or model["dropout"] is not None or tokenizer["normalizer"]["type"] != "NFC"
        or tokenizer["decoder"]["type"] != "ByteLevel" or len(stages) != 2
        or stages[0]["type"] != "Split" or stages[0]["behavior"] != "Isolated"
        or stages[0]["invert"] or stages[1]["type"] != "ByteLevel"
        or stages[1]["use_regex"] or stages[1]["add_prefix_space"]
    ):
        raise ValueError("Krea 2 expects an isolated-split ByteLevel BPE with NFC normalization")
    if any(token["normalized"] or token["single_word"] or token["lstrip"] or token["rstrip"]
           for token in tokenizer["added_tokens"]):
        raise ValueError("Krea 2 requires raw added tokens without word or whitespace rules")
    return contents


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_to_image", "trt", "bf16"):
        raise ValueError("Krea 2 requires BF16 TensorRT text_to_image")
    if request.dynamic_kv_cache:
        raise NotImplementedError("krea2 does not support dynamic_kv_cache")
    if (request.max_batch_size != 1 or request.tensor_parallel_size != 1
            or request.context_parallel_size != 1
            or request.quantization not in (None, "none", *SUPPORTED) or request.fp32_layers
            or request.video_num_frames or request.mtp_seq_len):
        raise ValueError("Krea 2 requires single-image inference with quantization fp8, nvfp4 or none")
    height, width = request.image_height or 1024, request.image_width or 1024
    length = request.max_sequence_length or 512
    if (height, width, length) != (1024, 1024, 512):
        raise ValueError("Krea 2 currently requires 1024 x 1024 images and 512 conditioning tokens")
    if TorchVersion(torch.__version__) < "2.8":
        raise ValueError("Krea 2 requires PyTorch 2.8 or newer for the ONNX VAE attention export")
    from diffusers import Krea2Pipeline

    root = Path(request.model_dir)
    tokenizer_contents = _tokenizer_document(root / "tokenizer/tokenizer.json")
    pipe = Krea2Pipeline.from_pretrained(
        root, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
    )
    if (not pipe.config.is_distilled or pipe.patch_size != 2 or pipe.vae_scale_factor != 8
            or pipe.vae.config.z_dim != 16 or pipe.transformer.config.in_channels != 64
            or pipe.transformer.config.text_hidden_dim != 2560
            or pipe.vae.decoder.mid_block.attentions[0].dim != 384
            or len(pipe.text_encoder_select_layers) != 12):
        raise ValueError("unsupported Krea 2 configuration")
    scheduler = pipe.scheduler.config
    if (not scheduler.use_dynamic_shifting or scheduler.time_shift_type != "exponential"
            or scheduler.num_train_timesteps != 1000 or scheduler.invert_sigmas
            or scheduler.shift_terminal is not None or scheduler.stochastic_sampling
            or scheduler.use_karras_sigmas or scheduler.use_exponential_sigmas
            or scheduler.use_beta_sigmas):
        raise ValueError("unsupported Krea 2 sampling schedule")

    prefix = pipe.prompt_template_encode_prefix
    prefix_tokens = pipe.prompt_template_encode_start_idx
    suffix = pipe.tokenizer(pipe.prompt_template_encode_suffix).input_ids
    if len(pipe.tokenizer(prefix).input_ids) != prefix_tokens or len(suffix) != 5 or prefix_tokens != 34:
        raise ValueError("Krea 2 tokenizer has an unsupported prompt geometry")
    total = length + prefix_tokens
    tokens = torch.zeros(1, total, dtype=torch.int64)
    valid = torch.zeros(1, total, dtype=torch.int32)
    valid[:, :prefix_tokens + 1] = 1
    valid[:, -len(suffix):] = 1
    positions = (valid.cumsum(-1) - 1).clamp(min=0)
    pipe.text_encoder.set_attn_implementation("eager")
    coordinates = pipe.prepare_position_ids(length, height // 16, width // 16, torch.device("cpu"))
    logger = trt.Logger(trt.Logger.INFO if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    transformer = pipe.transformer
    hidden_size = transformer.hidden_size
    head_size = transformer.config.attention_head_dim
    image_tokens = height * width // 256
    quantized = request.quantization in SUPPORTED
    if quantized:
        # The BF16 weights of the transformer blocks are quantized here; the calibrated
        # activation scales come from the family (see quantization.py).
        scales = load_activation_scales(scale_key(transformer.config))
        apply(transformer.transformer_blocks, scales, request.quantization)
    # Build conditioning and the velocity network separately to keep both
    # attention regions from being lowered together as one fused graph.
    start = DenoiserInput(transformer, coordinates, image_tokens)
    end = DenoiserOutput(transformer, length)
    text = TextEncoder(pipe.text_encoder.language_model, pipe.text_encoder_select_layers, prefix_tokens)
    image = ImageDecoder(pipe.vae)
    metadata = {"prompt_prefix": prefix, "suffix_ids": suffix, "pad_token": pipe.tokenizer.pad_token_id}
    del pipe, transformer
    gc.collect()
    writer.set_header(family="krea2", task=request.task, backend=request.backend)

    with TemporaryDirectory(prefix="krea2-text-") as path:
        _write_engine(builder, logger, text, (tokens, valid, positions), ["tokens", "valid", "positions"],
                      ["text"], "text", writer, Path(path), dynamo=True)
    del text
    gc.collect()
    with TemporaryDirectory(prefix="krea2-denoiser-") as path:
        packed = torch.zeros((1, image_tokens, 64), dtype=torch.bfloat16)
        context = torch.zeros((1, length, 12, 2560), dtype=torch.bfloat16)
        time = torch.zeros(1, dtype=torch.bfloat16)
        mask = valid[:, prefix_tokens:].contiguous()
        conditioning = ["hidden", "time_embedding", "modulation", "attention_mask", "cos", "sin"]
        _write_engine(builder, logger, start, (packed, context, time, mask),
                      ["latent", "text", "time", "mask"], conditioning, "denoiser", writer,
                      Path(path), dynamo=True)
        hidden = torch.zeros((1, length + image_tokens, hidden_size), dtype=torch.bfloat16)
        time_embedding = torch.zeros((1, 1, hidden_size), dtype=torch.bfloat16)
        modulation = torch.zeros((1, 1, 6 * hidden_size), dtype=torch.bfloat16)
        attention_mask = torch.ones((1, 1, 1, length + image_tokens), dtype=torch.int32)
        cos = torch.ones((length + image_tokens, head_size), dtype=torch.float32)
        sin = torch.zeros_like(cos)
        _write_engine(builder, logger, end, (hidden, time_embedding, modulation, attention_mask, cos, sin),
                      conditioning, ["velocity"], "denoiser.core", writer, Path(path), dynamo=True,
                      quantized=quantized)
    del start, end
    gc.collect()
    with TemporaryDirectory(prefix="krea2-image-") as path:
        latent = torch.zeros(1, 16, 1, height // 8, width // 8)
        _write_engine(builder, logger, image, (latent,), ["latents"], ["image"], "image", writer,
                      Path(path), dynamo=True)
    writer.add_json("runtime.json", metadata)
    writer.add_bytes("tokenizer.json", tokenizer_contents)
