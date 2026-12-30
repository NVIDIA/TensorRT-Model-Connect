# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the DeepSeek-VL 1.3B chat image encoder and cached decoder."""

from pathlib import Path

from .config import Config, _verify, read_json
from .weights import Checkpoint


def runtime_config(directory, config, capacity):
    from transformers import AutoTokenizer

    image_size = config.vision["image_size"]
    _verify(read_json(directory / "preprocessor_config.json"), {
        "image_processor_type": "DeepseekVLImageProcessor",
        "size": {"height": image_size, "width": image_size},
        "resample": 3,
        "min_size": 14,
        "background_color": [127, 127, 127],
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 1.0 / 255.0,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
    }, {"do_pad": True})
    _verify(read_json(directory / "processor_config.json"),
            {"num_image_tokens": config.image_token_count}, {})
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if (tokenizer.bos_token_id, tokenizer.eos_token_id, len(tokenizer)) != (100000, 100001, 100016):
        raise ValueError("DeepSeek-VL tokenizer has incompatible BOS, EOS, or vocabulary size")
    if tokenizer.convert_tokens_to_ids("<image_placeholder>") != config.image_token_id:
        raise ValueError("DeepSeek-VL tokenizer has an incompatible image token")
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": " x "}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if rendered != (
        "You are a helpful language and vision assistant. You are able to understand the visual "
        "content that the user provides, and assist the user with a variety of tasks using natural "
        "language.\n\nUser: <image_placeholder> x\n\nAssistant:"
    ):
        raise ValueError("DeepSeek-VL chat template does not match the native framing")
    if tokenizer.encode(rendered) != [tokenizer.bos_token_id, *tokenizer.encode(rendered, add_special_tokens=False)]:
        raise ValueError("DeepSeek-VL requires exactly one leading BOS token")
    minimum = len(tokenizer.encode(rendered)) + config.image_token_count
    if capacity < minimum:
        raise ValueError(f"DeepSeek-VL context must be at least {minimum} tokens")
    return {
        "format_version": 1,
        "precision": "fp16",
        "max_sequence_length": capacity,
        "max_new_tokens": min(64, capacity - minimum + 1),
    }


def build(request, writer):
    if (request.family, request.task, request.backend, request.precision) != (
        "deepseek_vl", "images_text_to_text", "trt", "fp16",
    ):
        raise ValueError("DeepSeek-VL requires images_text_to_text with TensorRT and FP16 weights")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("DeepSeek-VL supports batch 1, TP1, and CP1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("deepseek_vl does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deepseek_vl does not support max_prefill_tokens")
    if request.fp32_layers:
        raise ValueError("DeepSeek-VL requires its precision and cache policy")
    quantization = request.quantization or "none"
    if quantization not in {"none", "fp8"}:
        raise ValueError(f"DeepSeek-VL quantization must be none or fp8, not {quantization!r}")
    if any(value is not None for value in (
        request.image_height, request.image_width, request.video_num_frames,
        request.mtp_seq_len, request.graph_transform,
    )):
        raise ValueError("DeepSeek-VL uses its checkpoint image profile and supports no video or graph overrides")
    directory = Path(request.model_dir)
    config = Config.from_dir(directory)
    capacity = request.max_sequence_length if request.max_sequence_length is not None else 1024
    if type(capacity) is not int or not 1 <= capacity <= 2048:
        raise ValueError("DeepSeek-VL context is outside the supported range 1–2048")
    runtime = runtime_config(directory, config, capacity)
    checkpoint = Checkpoint(directory, config)
    checkpoint.validate()
    from .graph import build_decoder_engine
    from .vision import build_vision_engine

    writer.set_header(family="deepseek_vl", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime)
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
    writer.add_bytes("embedding.bin", checkpoint.embedding().tobytes())
    writer.add_bytes("vision.plan", build_vision_engine(config, checkpoint.vision(), verbose=request.verbose))
    decoder = checkpoint.decoder()
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import decoder_quantization

        quant_ctx = decoder_quantization(config.text, decoder["norm.weight"], quantization)
    writer.add_bytes("decoder.plan", build_decoder_engine(config, decoder, capacity,
                                                          verbose=request.verbose, quant_ctx=quant_ctx))
