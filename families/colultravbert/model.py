# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete image and text late-interaction path."""

import json
from pathlib import Path
import tempfile

# Engine work type per build precision; the engine inputs and outputs stay float32.
_WORK_TYPES = {"fp16": "float16", "fp32": "float32"}


def document_prompt():
    """The fixed document prompt: 25 local tiles, one global tile, 64 image tokens each."""
    tiles = ""
    for row in range(5):
        for col in range(5):
            tiles += "<fake_token_around_image>" + f"<row_{row + 1}_col_{col + 1}>" + "<image>" * 64
        tiles += "\n"
    tiles += (
        "\n<fake_token_around_image><global-img>" + "<image>" * 64 + "<fake_token_around_image>"
    )
    return "User:" + tiles + "Describe the image.<end_of_utterance>\nAssistant:"


def build(request, writer):
    if request.task != "text_image_to_relevance":
        raise ValueError("colultravbert supports text_image_to_relevance")
    if request.backend != "trt" or request.precision not in _WORK_TYPES:
        raise NotImplementedError(
            f"colultravbert builds backend=trt with precision {sorted(_WORK_TYPES)}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("colultravbert does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("colultravbert builds one document on one GPU")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("colultravbert supports quantization fp8 or none")
    if request.fp32_layers:
        raise NotImplementedError("colultravbert does not support mixed-precision layers")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("colultravbert FP8 builds with precision fp16")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
    ):
        raise NotImplementedError("colultravbert accepts document relevance requests")
    if request.max_sequence_length not in (None, 512):
        raise NotImplementedError("colultravbert builds the 512-token text profile")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    if (
        config.get("architectures") != ["UltraVBertModel"]
        or config.get("model_type") != "ultravbert"
    ):
        raise ValueError("colultravbert requires UltraVBertModel")
    text, vision = config["text_config"], config["vision_config"]
    if (
        text["hidden_size"] != 768
        or text["num_hidden_layers"] != 24
        or text["sliding_window"] != 128
        or vision["image_size"] != 512
        or vision["patch_size"] != 16
        or config["pixel_shuffle_factor"] != 4
        or not config["connector_norm"]
        or config["image_token_id"] != 49191
    ):
        raise NotImplementedError(
            "colultravbert requires the published connector and encoder geometry"
        )
    processor = json.loads((directory / "processor_config.json").read_text())["image_processor"]
    if (
        processor["size"] != {"longest_edge": 3072}
        or processor["max_image_tiles"] != 27
        or processor["max_image_size"] != {"longest_edge": 512}
        or processor["resample"] != 1
        or processor["image_mean"] != [0.5] * 3
        or processor["image_std"] != [0.5] * 3
    ):
        raise NotImplementedError("colultravbert requires capped Lanczos image tiling")
    import torch
    from tokenizers import Tokenizer
    from . import graph

    model, projection = graph.load_checkpoint(directory, config)
    work_type = getattr(torch, _WORK_TYPES[request.precision])
    model, projection = model.to(work_type), projection.to(work_type)
    quantized = request.quantization == "fp8"
    if quantized:
        from .quantization import quantize_model

        # The projections are quantized from the original checkpoint with the stored
        # activation scales; FP8 weights are never stored.
        quantize_model(model, config)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    document_ids = tokenizer.encode(document_prompt()).ids
    if len(document_ids) != 1734 or document_ids.count(49191) != 1664:
        raise ValueError("colultravbert document tokenizer geometry disagrees with the checkpoint")
    writer.set_header(family="colultravbert", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="colultravbert-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "vision.plan",
            graph.export_plan(
                graph.VisionGraph(model),
                (torch.zeros((26, 3, 512, 512)),),
                ("pixel_values",),
                "image_features",
                root / "vision",
                verbose=bool(request.verbose),
                detailed=quantized,
            ),
        )
        writer.add_bytes(
            "embedding.plan",
            graph.export_plan(
                graph.EmbeddingGraph(model.text_model, projection),
                (torch.ones((1, 32), dtype=torch.int32), torch.zeros((1, 1664, 768))),
                ("input_ids", "image_features"),
                "features",
                root / "embedding",
                max_length=len(document_ids),
                verbose=bool(request.verbose),
                detailed=quantized,
            ),
        )
    writer.add_bytes("tokenizer.json", tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "document_ids": document_ids,
            "document_tokens": len(document_ids),
            "max_query_length": 512,
            "query_prefix": "",
            "query_suffix": "<end_of_utterance>" * 10,
        },
    )
