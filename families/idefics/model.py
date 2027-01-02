# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the original IDEFICS image/text bundle with native BF16 weights."""

from pathlib import Path

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from .checkpoint import CheckpointConfig, CheckpointIndex, read_object, validate_weight_header
from .decoder import add_profile, define_stage
from .graph import BF16, Graph
from .quantization import QUANTIZATIONS, language_quantization
from .vision import define_vision


class Weights:
    def __init__(self, root, config):
        index = CheckpointIndex.from_directory(root)
        readers = {}
        expected = {}
        for name, shard in index.shards.items():
            expected.setdefault(shard, set()).add(name)
        for shard, keys in expected.items():
            reader = safe_open(shard, framework="numpy")
            if set(reader.keys()) != keys:
                raise ValueError(f"IDEFICS shard {shard.name} differs from the weight index")
            readers[shard] = reader
        self._readers = {}
        for name, shape in config.weight_shapes().items():
            shard = index.shards.get(name)
            if shard is None:
                raise ValueError(f"Missing IDEFICS weight: {name}")
            reader = readers[shard]
            header = reader.get_slice(name)
            validate_weight_header(name, shape, header.get_shape(), header.get_dtype())
            self._readers[name] = reader

    def __call__(self, name):
        return np.asarray(self._readers[name].get_tensor(name), dtype=BF16)


def _plan(writer, name, weights, define, configure, verbose, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, weights, quant)
    define(graph)
    if configure is not None:
        configure(builder, options)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build IDEFICS {name}")
    writer.add_bytes(name, memoryview(plan))


def _tokenizer_bytes(root, cfg):
    from sentencepiece import sentencepiece_model_pb2

    expected = {
        "<fake_token_around_image>": cfg.base_vocab_size,
        "<image>": cfg.base_vocab_size + 1,
        "<end_of_utterance>": cfg.base_vocab_size + 2,
    }
    actual = read_object(root / "added_tokens.json")
    if actual != expected or any(type(value) is not int for value in actual.values()):
        raise ValueError("Unrecognized IDEFICS special tokens")
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString((root / "tokenizer.model").read_bytes())
    if len(proto.pieces) != cfg.base_vocab_size:
        raise ValueError("IDEFICS tokenizer does not match the token embedding tables")
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.precompiled_charsmap = b""
    proto.normalizer_spec.add_dummy_prefix = False
    proto.normalizer_spec.remove_extra_whitespaces = False
    proto.normalizer_spec.escape_whitespaces = False
    return proto.SerializeToString()


def _write_embedding(writer, weights):
    embed = weights("model.embed_tokens.weight")
    extra = weights("model.embed_tokens.additional_embedding.weight")
    with writer.open_section("embeddings.bf16") as output:
        output.write(memoryview(np.ascontiguousarray(embed).view("<u2")))
        output.write(memoryview(np.ascontiguousarray(extra).view("<u2")))


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("idefics does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("idefics does not support max_prefill_tokens")
    if (
        request.task != "images_text_to_text"
        or request.backend != "trt"
        or request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.image_width is not None
        or request.image_height is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("IDEFICS requires single-GPU BF16 images_text_to_text on TensorRT")
    quantization = request.quantization or "none"
    if quantization not in ("none", *QUANTIZATIONS):
        raise ValueError("IDEFICS quantization must be none or mxfp8")
    root = Path(request.model_dir)
    cfg = CheckpointConfig.from_dict(read_object(root / "config.json"))
    length = cfg.capacity(request.max_sequence_length)
    generation = read_object(root / "generation_config.json")
    if any(
        type(generation.get(f"{kind}_token_id")) is not int
        or generation[f"{kind}_token_id"] != value
        for kind, value in (("bos", 1), ("eos", 2), ("pad", 0))
    ):
        raise ValueError("Unrecognized IDEFICS generation token IDs")
    preprocessor = read_object(root / "preprocessor_config.json")
    if (
        type(preprocessor.get("image_size")) is not int
        or preprocessor["image_size"] != cfg.image_size
        or type(preprocessor.get("image_num_channels")) is not int
        or preprocessor["image_num_channels"] != 3
        or preprocessor.get("image_mean") != [0.48145466, 0.4578275, 0.40821073]
        or preprocessor.get("image_std") != [0.26862954, 0.26130258, 0.27577711]
    ):
        raise ValueError("Unrecognized IDEFICS image preprocessing config")

    tokenizer = _tokenizer_bytes(root, cfg)
    weights = Weights(root, cfg)
    writer.set_header(family="idefics", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.model", tokenizer)
    _write_embedding(writer, weights)
    _plan(
        writer,
        "vision.plan",
        weights,
        lambda g: define_vision(g, cfg, cfg.vision_epsilon),
        None,
        request.verbose,
    )
    stages = []
    for start in range(0, cfg.layers, cfg.cross_interval):
        end = start + cfg.cross_interval
        name = f"decoder_{start}.plan"
        _plan(
            writer,
            name,
            weights,
            lambda g: define_stage(g, cfg, start, end, length),
            lambda builder, options: add_profile(builder, options, length, cfg),
            request.verbose,
            None if quantization == "none" else language_quantization(quantization),
        )
        stages.append(name)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "sequence_length": length,
            "hidden_size": cfg.hidden_size,
            "vocab_size": cfg.vocab_size,
            "image_size": cfg.image_size,
            "image_width": cfg.vision_width,
            "image_latents": cfg.perceiver_latents,
            "decoder_stages": stages,
        },
    )
