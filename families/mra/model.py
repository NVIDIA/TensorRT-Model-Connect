# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native MRA Base 512-4 engine and its pinned tokenizer."""

from pathlib import Path

from .checkpoint import SEQUENCE, TOKENIZER, TOKENIZER_REVISION, VOCABULARY, read_config, read_weights
from .support import TASK

SPECIAL_IDS = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 50264}


def tokenizer_path() -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(hf_hub_download(
            TOKENIZER, "tokenizer.json", revision=TOKENIZER_REVISION, local_files_only=True,
        ))
    except LocalEntryNotFoundError:
        if HF_HUB_OFFLINE:
            raise
    return Path(hf_hub_download(TOKENIZER, "tokenizer.json", revision=TOKENIZER_REVISION))


def _tokenizer_bytes() -> bytes:
    from tokenizers import Tokenizer

    data = tokenizer_path().read_bytes()
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    if tokenizer.get_vocab_size() != VOCABULARY or any(
        tokenizer.token_to_id(token) != expected for token, expected in SPECIAL_IDS.items()
    ):
        raise ValueError("Pinned RoBERTa tokenizer does not match the MRA vocabulary")
    return data


def build(request, writer) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("mra does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mra does not support max_prefill_tokens")
    if (request.task != TASK or request.backend != "trt" or request.precision != "fp32"
            or request.tensor_parallel_size != 1 or request.context_parallel_size != 1
            or request.max_batch_size != 1 or request.max_sequence_length not in (None, SEQUENCE)
            or request.quantization not in (None, "none")
            or request.fp32_layers or request.mtp_seq_len is not None
            or request.image_width is not None or request.image_height is not None
            or request.video_num_frames is not None or request.graph_transform is not None):
        raise ValueError("MRA supports a single 512-token FP32 masked-LM sequence with TensorRT")

    from .graph import build_network, trt

    model_dir = Path(request.model_dir)
    epsilon = read_config(model_dir)
    weights = read_weights(model_dir)
    tokenizer = _tokenizer_bytes()
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    retained_weights = build_network(network, weights, epsilon)
    plan = builder.build_serialized_network(network, config)
    del retained_weights
    if plan is None:
        raise RuntimeError("TensorRT could not build the MRA encoder")
    writer.set_header(family="mra", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_bytes("tokenizer.json", tokenizer)
