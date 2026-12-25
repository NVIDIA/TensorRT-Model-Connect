# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a three-engine Kandinsky 3 bundle from an offline checkpoint."""

import json
import sys
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

TEXT_LENGTH = 128
TEXT_WIDTH = 4096
VOCABULARY_SIZE = 32128
LATENT_CHANNELS = 4
SIZES = (512, 1024)
PRECISIONS = ("fp16", "fp32")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_pipeline(root):
    expected = {
        "_class_name": "Kandinsky3Pipeline",
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5Tokenizer"],
        "unet": ["diffusers", "Kandinsky3UNet"],
        "movq": ["diffusers", "VQModel"],
        "scheduler": ["diffusers", "DDPMScheduler"],
    }
    index = _read_json(root / "model_index.json")
    for key, value in expected.items():
        if index.get(key) != value:
            raise ValueError(f"Unexpected Kandinsky 3 model index entry: {key}")
    if _read_json(root / "movq" / "config.json").get("lookup_from_codebook", False) is not False:
        raise ValueError("Kandinsky 3 MoVQ must decode continuous latents")
    if _read_json(root / "text_encoder" / "config.json").get("vocab_size") != VOCABULARY_SIZE:
        raise ValueError("Kandinsky 3 requires 32128 T5 embedding rows")


def _scheduler(root):
    from diffusers import DDPMScheduler

    scheduler = DDPMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
    expected = {
        "num_train_timesteps": 1000,
        "beta_schedule": "squaredcos_cap_v2",
        "trained_betas": None,
        "rescale_betas_zero_snr": False,
        "timestep_spacing": "leading",
        "steps_offset": 1,
        "prediction_type": "epsilon",
        "variance_type": "fixed_small",
        "thresholding": False,
        "clip_sample": True,
        "clip_sample_range": 1.0,
    }
    for key, value in expected.items():
        if scheduler.config.get(key) != value:
            raise ValueError(f"Unsupported Kandinsky 3 DDPM setting: {key}")
    return _checked_alphas(scheduler.alphas_cumprod.float().tolist())


def _checked_alphas(values):
    if (
        len(values) != 1000
        or any(not 0.0 < value < 1.0 for value in values)
        or any(current > previous for previous, current in pairwise(values))
    ):
        raise ValueError("Invalid Kandinsky 3 cumulative alpha schedule")
    return values


def _validate_tokenizer_layout(document):
    expected_pre_tokenizer = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        ],
    }
    model = document["model"]
    if (
        document["normalizer"] is not None
        or document["pre_tokenizer"] != expected_pre_tokenizer
        or model["type"] != "Unigram"
        or model.get("byte_fallback", False) is not False
    ):
        raise ValueError("Unsupported Kandinsky 3 tokenizer layout")

    processor = document.get("post_processor")
    if (
        not isinstance(processor, dict)
        or processor.get("type") != "TemplateProcessing"
        or processor.get("single")
        != [
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "</s>", "type_id": 0}},
        ]
        or processor.get("special_tokens", {}).get("</s>")
        != {"id": "</s>", "ids": [1], "tokens": ["</s>"]}
    ):
        raise ValueError("Kandinsky 3 tokenizer must append EOS ID 1 to a single prompt")

    vocabulary = {}
    for index, (token, score) in enumerate(model["vocab"]):
        if (
            not isinstance(token, str)
            or not token
            or token in vocabulary
            or type(score) not in (int, float)
            or not -sys.float_info.max <= score <= sys.float_info.max
        ):
            raise ValueError("Invalid Kandinsky 3 Unigram vocabulary")
        vocabulary[token] = index
    unknown = model.get("unk_id")
    if type(unknown) is not int or not 0 <= unknown < len(vocabulary):
        raise ValueError("Invalid Kandinsky 3 unknown token ID")
    used_ids = set()
    used_text = set()
    added_ids = set()
    for entry in document["added_tokens"]:
        token = entry["content"]
        token_id = entry["id"]
        if (
            not isinstance(token, str)
            or not token.startswith(("<", "["))
            or type(entry.get("single_word")) is not bool
            or type(token_id) is not int
            or not 0 <= token_id < VOCABULARY_SIZE
            or token_id in used_ids
            or token in used_text
            or (token_id < len(vocabulary) and vocabulary.get(token) != token_id)
            or (token in vocabulary and vocabulary[token] != token_id)
        ):
            raise ValueError("Invalid Kandinsky 3 added tokenizer entry")
        used_ids.add(token_id)
        used_text.add(token)
        if token_id >= len(vocabulary):
            added_ids.add(token_id)
    if added_ids != set(range(len(vocabulary), len(vocabulary) + len(added_ids))):
        raise ValueError("Kandinsky 3 added tokenizer IDs must be contiguous")


def _unicode_word_ranges():
    import regex

    codepoints = "".join(map(chr, range(0x110000)))
    return [[match.start(), match.end() - 1] for match in regex.finditer(r"\w+", codepoints)]


def _encode_tokenizer(tokenizer):
    document = json.loads(tokenizer.backend_tokenizer.to_str())
    _validate_tokenizer_layout(document)
    document["word_ranges"] = _unicode_word_ranges()
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _export_onnx(path, module, inputs, names, output, *, dynamic_context=False):
    import torch

    dynamic_shapes = None
    if dynamic_context:
        context_length = torch.export.Dim("context_length", min=2, max=TEXT_LENGTH)
        dynamic_shapes = (None, None, {1: context_length}, {1: context_length})
    with torch.no_grad():
        torch.onnx.export(
            module.eval(),
            inputs,
            str(path),
            input_names=names,
            output_names=[output],
            opset_version=23,
            dynamo=True,
            dynamic_shapes=dynamic_shapes,
            external_data=True,
            # Fold constant axes before passing reductions to the ONNX parser.
            optimize=True,
        )


def _make_attention_decomposable(network):
    import tensorrt as trt

    for layer in network:
        if layer.type != trt.LayerType.ATTENTION_INPUT:
            continue
        layer.__class__ = trt.IAttentionInputLayer
        layer.attention.decomposable = True


def _compile(
    writer,
    section,
    module,
    inputs,
    names,
    output,
    verbose,
    *,
    dynamic_context=False,
    workspace_gib=4,
):
    import tensorrt as trt

    with TemporaryDirectory(prefix="kandinsky3-onnx-") as directory:
        path = Path(directory) / "component.onnx"
        _export_onnx(path, module, inputs, names, output, dynamic_context=dynamic_context)
        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        parser = trt.OnnxParser(network, logger)
        try:
            if not parser.parse_from_file(str(path)):
                errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"Kandinsky 3 {section} ONNX import failed:\n{errors}")
            # FP32 attention must also build when a fused kernel cannot handle its mask or shape.
            _make_attention_decomposable(network)
            config = builder.create_builder_config()
            config.builder_optimization_level = 3
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib * 1024**3)
            config.clear_flag(trt.BuilderFlag.TF32)
            if dynamic_context:
                profile = builder.create_optimization_profile()
                profile.set_shape(
                    "context", (1, 2, TEXT_WIDTH), (1, 32, TEXT_WIDTH), (1, TEXT_LENGTH, TEXT_WIDTH)
                )
                profile.set_shape("attention_mask", (1, 2), (1, 32), (1, TEXT_LENGTH))
                if config.add_optimization_profile(profile) < 0:
                    raise RuntimeError("Cannot add the Kandinsky 3 context profile")
            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError(f"Kandinsky 3 {section} TensorRT build failed")
            writer.add_bytes(section, memoryview(plan))
        finally:
            # The parser may retain mappings of the external weights.
            del parser, network


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("kandinsky3 does not support dynamic_kv_cache")
    if (
        request.backend != "trt"
        or request.task != "text_to_image"
        or request.precision not in PRECISIONS
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError(
            "Kandinsky 3 supports single-device, single-image fp16 or FP32 TensorRT builds"
        )
    if request.max_sequence_length not in (None, TEXT_LENGTH):
        raise ValueError("Kandinsky 3 uses 128 text tokens")
    size = 1024 if request.image_height is None else request.image_height
    width = 1024 if request.image_width is None else request.image_width
    if (
        not isinstance(size, int)
        or not isinstance(width, int)
        or size != width
        or size not in SIZES
    ):
        raise ValueError("Kandinsky 3 supports square 512 or 1024 pixel profiles")
    root = Path(request.model_dir)
    _check_pipeline(root)

    import torch
    from diffusers import Kandinsky3UNet, VQModel
    from transformers import T5EncoderModel, T5Tokenizer

    from .graphs import Decoder, Denoiser, TextEncoder

    # fp16 builds run the UNet and MoVQ in fp16; the T5 encoder stays FP32.
    dtype = torch.float16 if request.precision == "fp16" else torch.float32
    alphas = _scheduler(root)
    tokenizer = T5Tokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    if tokenizer.pad_token_id != 0 or tokenizer.eos_token_id != 1:
        raise ValueError("Kandinsky 3 tokenizer requires pad=0 and EOS=1")
    if len(tokenizer) > VOCABULARY_SIZE:
        raise ValueError("Kandinsky 3 tokenizer exceeds the T5 vocabulary")

    writer.set_header(family="kandinsky3", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", _encode_tokenizer(tokenizer))
    writer.add_json(
        "runtime.json",
        {
            "image_size": size,
            "alphas_cumprod": alphas,
        },
    )

    text = T5EncoderModel.from_pretrained(
        root / "text_encoder",
        variant="fp16",
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    if (
        text.config.d_model != TEXT_WIDTH
        or text.get_input_embeddings().num_embeddings != VOCABULARY_SIZE
    ):
        raise ValueError("Kandinsky 3 requires a 4096-wide T5 encoder with 32128 embedding rows")
    _compile(
        writer,
        "text.plan",
        TextEncoder(text),
        (
            torch.ones((1, TEXT_LENGTH), dtype=torch.int32),
            torch.ones((1, TEXT_LENGTH), dtype=torch.int32),
        ),
        ["input_ids", "attention_mask"],
        "context",
        request.verbose,
    )
    del text

    unet = Kandinsky3UNet.from_pretrained(
        root / "unet",
        variant="fp16",
        use_safetensors=True,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).eval()
    if unet.config.in_channels != LATENT_CHANNELS or unet.config.encoder_hid_dim != TEXT_WIDTH:
        raise ValueError("Unexpected Kandinsky 3 UNet dimensions")
    latent = torch.zeros((1, LATENT_CHANNELS, size // 8, size // 8))
    _compile(
        writer,
        "unet.plan",
        Denoiser(unet, dtype),
        (
            latent,
            torch.ones(1, dtype=torch.int32),
            torch.zeros((1, 32, TEXT_WIDTH)),
            torch.ones((1, 32), dtype=torch.int32),
        ),
        ["latents", "timestep", "context", "attention_mask"],
        "epsilon",
        request.verbose,
        dynamic_context=True,
    )
    del unet

    movq = VQModel.from_pretrained(
        root / "movq",
        variant="fp16",
        use_safetensors=True,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).eval()
    if movq.config.norm_type != "spatial" or movq.config.latent_channels != LATENT_CHANNELS:
        raise ValueError("Unexpected Kandinsky 3 spatial decoder configuration")
    # TensorRT 11.5 finds no MoVQ tactic for the 1024 profile within 4 GiB of workspace.
    _compile(
        writer,
        "movq.plan",
        Decoder(movq, dtype),
        (latent,),
        ["latents"],
        "image",
        request.verbose,
        workspace_gib=16,
    )
