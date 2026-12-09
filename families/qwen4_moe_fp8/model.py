# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the official Qwen4 MoE FP8 checkpoint as a TensorRT bundle."""

import json
from pathlib import Path
import shutil

from .config import DecoderConfig, INDEX_GROUP, WIDTH
from .prompt import provider_recipes
from .support import TASKS
from .weights import Checkpoint


_FAMILY = "qwen4_moe_fp8"
_MEDIA_IDS = {"image": 248056, "video": 248057, "vision_start": 248053, "vision_end": 248054}


def _prompt_assets(root, config):
    from transformers import PreTrainedTokenizerFast

    tokenizer_path = root / "tokenizer-compat/tokenizer.json"
    template = (root / "tokenizer-compat/chat_template.jinja").read_text(encoding="utf-8")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path), chat_template=template)
    for name, token_id in _MEDIA_IDS.items():
        marker = f"{name}_pad" if name in ("image", "video") else name
        field = f"{name}_token_id"
        if config.get(field) != token_id or tokenizer.encode(
            f"<|{marker}|>", add_special_tokens=False
        ) != [token_id]:
            raise ValueError(f"Qwen4 FP8 tokenizer disagrees with checkpoint {field}")
    return tokenizer_path, provider_recipes(tokenizer)


def _write_vision(root, raw, checkpoint, writer, input_limit, verbose):
    from .vision import VisionConfig, build_vision_engine, load_vision_weights

    vision = VisionConfig.from_dict(raw["vision_config"], WIDTH)
    image = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
    video = json.loads((root / "video_preprocessor_config.json").read_text(encoding="utf-8"))
    for processor in (image, video):
        for name, expected in {
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }.items():
            if processor.get(name) != expected:
                raise ValueError(f"Unsupported Qwen4 FP8 processor {name}")
    max_visual = min(1024, input_limit)
    plan = build_vision_engine(
        vision,
        load_vision_weights(checkpoint, vision),
        max_visual * vision.merge**2,
        verbose=verbose,
    )
    with writer.open_section("visual.plan") as output:
        output.write(plan)
    return {
        "max_tokens": max_visual,
        "image_min_pixels": image["size"]["shortest_edge"],
        "image_max_pixels": image["size"]["longest_edge"],
        "video_min_pixels": video["size"]["shortest_edge"],
        "video_max_pixels": video["size"]["longest_edge"],
        "hidden": vision.output,
        "patch": vision.patch,
        "temporal": vision.temporal,
        "merge": vision.merge,
        "positions": vision.positions,
        "head_dim": vision.head_dim,
        "theta": vision.theta,
    }


def build(request, writer):
    if (request.family, request.backend, request.precision) != (_FAMILY, "trt", "bf16"):
        raise ValueError("Qwen4 FP8 requires its native TensorRT backend and BF16 activations")
    if request.task not in TASKS or request.quantization not in (None, "fp8"):
        raise ValueError("Unsupported Qwen4 FP8 task or quantization")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError(
            "Qwen4 FP8 requires batch, tensor parallel and context parallel sizes of one"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("qwen4_moe_fp8 does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        value is not None
        for value in (
            request.graph_transform,
            request.mtp_seq_len,
            request.image_height,
            request.image_width,
            request.video_num_frames,
        )
    ):
        raise ValueError("Unsupported Qwen4 FP8 build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("qwen4_moe_fp8 does not support max_prefill_tokens")
    capacity = 4096 if request.max_sequence_length is None else request.max_sequence_length
    if type(capacity) is not int or not INDEX_GROUP <= capacity <= 4096 or capacity % INDEX_GROUP:
        raise ValueError("Qwen4 FP8 sequence capacity must be 4 to 4096 and divisible by four")
    from .decoder import write_decoder

    root = request.model_dir
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = DecoderConfig.from_hf(raw)
    generation = json.loads((root / "generation_config.json").read_text(encoding="utf-8"))
    if generation.get("eos_token_id") != [248046, 248044] or config.eos_token_id != 248044:
        raise ValueError("Qwen4 FP8 needs the checkpoint generation and n-gram EOS IDs")
    tokenizer, prompts = _prompt_assets(root, raw)
    input_limit = capacity - 1
    metadata = {
        "format": 1,
        "weight_format": "qwen4_block_fp8",
        "task": request.task,
        "max_input_length": input_limit,
        "capacity": capacity,
        "eos": generation["eos_token_id"],
        "prompts": prompts,
        **{f"{name}_token_id": value for name, value in _MEDIA_IDS.items()},
    }
    writer.set_header(family="qwen4_moe_fp8", task=request.task, backend=request.backend)
    writer.add_bytes("notices/qwen4_moe_fp8.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for name in ("LICENSE", "NOTICE", "README.md"):
        path = root / name
        if path.is_file():
            writer.add_bytes(f"notices/checkpoint/{name}", path.read_bytes())
    with Checkpoint(root) as checkpoint:
        if request.task == "vision_language_generation":
            metadata["visual"] = _write_vision(
                root, raw, checkpoint, writer, input_limit, request.verbose
            )
        write_decoder(checkpoint, writer, config, capacity, verbose=request.verbose)
    with tokenizer.open("rb") as source, writer.open_section("tokenizer.json") as output:
        shutil.copyfileobj(source, output, length=1 << 20)
    writer.add_json("native.json", metadata)
