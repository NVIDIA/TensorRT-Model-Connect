# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-image Florence-2 Base captioning bundle."""

import json
from pathlib import Path
import tempfile


_CAPTION_TEXT = "What does the image describe?"
_TASK = "images_text_to_text"
_PRECISIONS = ("fp16", "fp32")


def _checkpoint_vocabulary(tokenizer):
    # The published BART tokenizer omits the task and location tokens that
    # the original Florence processor registers after loading it.
    extra = (
        ["<od>", "</od>", "<ocr>", "</ocr>"]
        + [f"<loc_{i}>" for i in range(1000)]
        + [
            "<cap>",
            "</cap>",
            "<ncap>",
            "</ncap>",
            "<dcap>",
            "</dcap>",
            "<grounding>",
            "</grounding>",
            "<seg>",
            "</seg>",
            "<sep>",
            "<region_cap>",
            "</region_cap>",
            "<region_to_desciption>",
            "</region_to_desciption>",
            "<proposal>",
            "</proposal>",
            "<poly>",
            "</poly>",
            "<and>",
        ]
    )
    tokenizer.add_tokens(extra, special_tokens=True)
    vocab = tokenizer.get_vocab()
    return vocab, sorted(set(tokenizer.all_special_ids) | {vocab[token] for token in extra})


def build(request, writer):
    if request.task != _TASK or request.precision not in _PRECISIONS or request.backend != "trt":
        raise ValueError("Florence-2 builds images_text_to_text with TensorRT FP16 or FP32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Florence-2 captions one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("florence2 does not support dynamic_kv_cache")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("Florence-2 is unquantized and uses a fixed decode capacity")
    if any(
        value is not None
        for value in (
            request.video_num_frames,
            request.mtp_seq_len,
            request.image_height,
            request.image_width,
        )
    ):
        raise ValueError("Florence-2 uses the checkpoint's image dimensions")
    capacity = 32 if request.max_sequence_length is None else request.max_sequence_length
    if not 3 <= capacity <= 64:
        raise ValueError("Florence-2 decode capacity must be between 3 and 64")

    import torch
    from transformers import AutoTokenizer

    from .graph import Decoder, Encoder, build_plan
    from .weights import load_model

    directory = Path(request.model_dir)
    preprocess = json.loads((directory / "preprocessor_config.json").read_text())
    size = preprocess["size"]
    if (
        size != {"height": 768, "width": 768}
        or preprocess["resample"] != 3
        or not all(preprocess[key] for key in ("do_resize", "do_normalize", "do_rescale"))
        or preprocess.get("do_center_crop", False)
    ):
        raise ValueError("Florence-2 base requires bicubic resize to 768 by 768 with normalization")
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    vocab, special_ids = _checkpoint_vocabulary(tokenizer)
    model = load_model(directory)
    text = model.config.text_config
    # Transformers migrates generation-only fields out of BartConfig.
    generation = json.loads((directory / "config.json").read_text())["text_config"]
    vocab_size = text.vocab_size
    if sorted(vocab.values()) != list(range(vocab_size)):
        raise ValueError("Florence-2 tokenizer must cover the entire decoder vocabulary")
    ids = tokenizer(_CAPTION_TEXT, return_tensors="pt").input_ids
    if request.precision == "fp16":
        # Exporting the FP16 modules needs CUDA kernels; the engine I/O stays FP32.
        if not torch.cuda.is_available():
            raise RuntimeError("Florence-2 FP16 builds need a CUDA device to export the modules")
        dtype, device = torch.float16, torch.device("cuda")
    else:
        dtype, device = torch.float32, torch.device("cpu")
    pixels = torch.zeros((1, 3, 768, 768), dtype=torch.float32, device=device)
    encoder = Encoder(model, ids).eval().to(device=device, dtype=dtype)
    decoder = Decoder(model, capacity).eval().to(device=device, dtype=dtype)
    with torch.inference_mode():
        states = tuple(encoder(pixels).shape)
    if states != (1, preprocess["image_seq_length"] + ids.shape[1], text.d_model):
        raise ValueError("Florence-2 image_seq_length disagrees with the encoder output")
    writer.set_header(family="florence2", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="florence2-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "encoder.plan",
            build_plan(
                encoder,
                (pixels,),
                ["pixels"],
                "encoder_states",
                root / "encoder",
                request.verbose,
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            build_plan(
                decoder,
                (
                    torch.full((1, capacity), text.pad_token_id, dtype=torch.int32, device=device),
                    torch.zeros(1, dtype=torch.int32, device=device),
                    torch.zeros(states, dtype=torch.float32, device=device),
                ),
                ["ids", "step", "encoder_states"],
                "logits",
                root / "decoder",
                request.verbose,
            ),
        )
    writer.add_json(
        "runtime.json",
        {
            "image_mean": preprocess["image_mean"],
            "image_std": preprocess["image_std"],
            "rescale_factor": preprocess.get("rescale_factor", 1.0 / 255.0),
            "encoder_shape": states,
            "capacity": capacity,
            "start": text.decoder_start_token_id,
            "pad": text.pad_token_id,
            "bos": generation["forced_bos_token_id"],
            "eos": text.eos_token_id,
            "forced_eos": generation["forced_eos_token_id"],
            "special_ids": special_ids,
        },
    )
    writer.add_json("vocabulary.json", sorted(vocab, key=vocab.get))
