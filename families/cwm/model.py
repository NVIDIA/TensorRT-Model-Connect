# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an FP32 token-continuation profile from the published BF16 weights."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from .graph import DecoderGraph, OutputGraph, export_plan


class Checkpoint:
    def __init__(self, directory, stack):
        self.directory = directory
        self.stack = stack
        self.shards = {}
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            self.locations = json.loads(index.read_text())["weight_map"]
        else:
            filename = "model.safetensors"
            with safe_open(directory / filename, framework="pt", device="cpu") as shard:
                self.locations = dict.fromkeys(shard.keys(), filename)

    def tensor(self, key, shape):
        filename = self.locations.get(key)
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"CWM checkpoint has no valid shard for {key}")
        if filename not in self.shards:
            path = self.directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"CWM checkpoint shard is missing: {filename}")
            self.shards[filename] = self.stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        parameter = self.shards[filename].get_slice(key)
        if parameter.get_dtype() != "BF16" or tuple(parameter.get_shape()) != tuple(shape):
            raise ValueError(f"CWM checkpoint has an invalid BF16 parameter: {key}")
        return self.shards[filename].get_tensor(key)

    def initialize(self, module, mapping):
        tensors = {
            name: self.tensor(mapping[name], weight.shape).float()
            for name, weight in module.state_dict().items()
        }
        module.load_state_dict(tensors, strict=True, assign=True)

    def archive(self, writer, module, mapping, parameters, group):
        entries = []
        for index, name in enumerate(parameters):
            weight = self.tensor(mapping[name], module.state_dict()[name].shape)
            data = weight.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
            section = f"weights.{group}.{index}"
            with writer.open_section(section) as stream:
                stream.write(memoryview(data).cast("B"))
            entries.append({"section": section, "shape": list(weight.shape)})
        return entries


def build(request, writer):
    from transformers.models.cwm.configuration_cwm import CwmConfig
    from transformers.models.cwm.modeling_cwm import CwmDecoderLayer, CwmRMSNorm, CwmRotaryEmbedding

    if request.task != "text_continuation" or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("CWM requires text_continuation with the TensorRT FP32 profile")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cwm does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cwm does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or any(value is not None for value in (request.image_height, request.image_width, request.video_num_frames))
    ):
        raise ValueError("CWM requires a single-GPU, batch-one, unquantized text profile")
    directory = Path(request.model_dir)
    raw = json.loads((directory / "config.json").read_text())
    if raw.get("model_type") != "cwm" or "CwmForCausalLM" not in raw.get("architectures", []):
        raise ValueError("CWM requires a CwmForCausalLM checkpoint")
    config = CwmConfig.from_dict(raw)
    config._attn_implementation = "eager"
    rope_type = (config.rope_parameters or {}).get("rope_type", "default")
    if rope_type in {"dynamic", "longrope"}:
        raise NotImplementedError("CWM requires sequence-independent rotary embeddings")
    if config.mlp_bias or getattr(config, "attention_bias", False):
        raise NotImplementedError("CWM requires bias-free decoder projections")
    length = request.max_sequence_length or 64
    if not 2 <= length <= min(512, config.max_position_embeddings):
        raise ValueError("CWM requires 2 to 512 context tokens within checkpoint limits")
    windows = [config.sliding_window if kind == "sliding_attention" else 0 for kind in config.layer_types]
    if (
        len(windows) != config.num_hidden_layers
        or any(kind not in {"full_attention", "sliding_attention"} for kind in config.layer_types)
        or any(window is None or window < 0 for window in windows)
        or ("sliding_attention" in config.layer_types and not config.sliding_window)
        or config.hidden_act != "silu"
    ):
        raise ValueError("Unknown CWM decoder geometry")
    eos_ids = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
    if not eos_ids or any(type(token) is not int or not 0 <= token < config.vocab_size for token in eos_ids):
        raise ValueError("Invalid CWM EOS token IDs")
    with torch.device("meta"):
        embedding = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        layer = DecoderGraph(CwmDecoderLayer(config, layer_idx=0))
        head = OutputGraph(
            CwmRMSNorm(config.hidden_size, eps=config.rms_norm_eps),
            torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False),
        )

    hidden = torch.zeros(1, min(length, 4), config.hidden_size)
    positions = torch.arange(length).unsqueeze(0)
    cos, sin = CwmRotaryEmbedding(config)(hidden, positions)
    sample = hidden.shape[1]
    layer_names = [name.removeprefix("decoder.") for name in layer.state_dict()]

    def layer_mapping(index):
        return {f"decoder.{name}": f"model.layers.{index}.{name}" for name in layer_names}

    writer.set_header(family="cwm", task=request.task, backend=request.backend)
    with ExitStack() as stack, TemporaryDirectory(prefix="cwm-") as tmp:
        checkpoint = Checkpoint(directory, stack)
        setup = {
            "embedding": (
                embedding,
                {"weight": "model.embed_tokens.weight"},
                (torch.zeros((1, sample), dtype=torch.int32),),
                ("input_ids",),
                {"input_ids": (1,)},
                "hidden",
            ),
            "decoder": (
                layer,
                layer_mapping(0),
                (
                    hidden,
                    torch.triu(torch.full((1, 1, sample, sample), -1e30), diagonal=1),
                    cos[:, :sample, :],
                    sin[:, :sample, :],
                ),
                ("hidden", "attention_mask", "cos", "sin"),
                {"hidden": (1,), "attention_mask": (2, 3), "cos": (1,), "sin": (1,)},
                "next_hidden",
            ),
            "head": (
                head,
                {
                    "norm.weight": "model.norm.weight",
                    "head.weight": "model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
                },
                (hidden,),
                ("hidden",),
                {"hidden": (1,)},
                "logits",
            ),
        }
        weights = {}
        for stage, (module, mapping, inputs, names, axes, output) in setup.items():
            checkpoint.initialize(module, mapping)
            engine, parameters = export_plan(
                module, inputs, names, axes, output, length, Path(tmp) / stage, verbose=request.verbose,
            )
            writer.add_bytes(stage + ".plan", engine)
            if stage == "decoder":
                weights[stage] = [
                    checkpoint.archive(writer, module, layer_mapping(index), parameters, f"layer{index}")
                    for index in range(config.num_hidden_layers)
                ]
            else:
                weights[stage] = checkpoint.archive(writer, module, mapping, parameters, stage)
            del engine
    writer.add_bytes("cos.f32", cos.detach().numpy().astype("<f4", copy=False).tobytes())
    writer.add_bytes("sin.f32", sin.detach().numpy().astype("<f4", copy=False).tobytes())
    writer.add_json("runtime.json", {
        "hidden_size": config.hidden_size,
        "vocab_size": config.vocab_size,
        "head_dim": config.head_dim,
        "max_length": length,
        "windows": windows,
        "eos_ids": eos_ids,
        "weights": weights,
    })
