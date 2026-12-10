# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local data readers for the Chinese NanoChat d22 checkpoint."""

import json
import pickletools
from dataclasses import dataclass

SPLIT_PATTERN = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
COEFFICIENTS = frozenset(("resid_lambdas", "x0_lambdas", "smear_lambda", "backout_lambda"))

SPECIAL_TOKENS = (
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"NanoChat configuration repeats {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Config:
    length: int
    vocab: int
    layers: int
    heads: int
    width: int
    bos: int

    @property
    def head_dim(self):
        return self.width // self.heads

    @classmethod
    def from_json(cls, data):
        cfg = json.loads(data, object_pairs_hook=_unique)
        if type(cfg) is not dict:
            raise ValueError("NanoChat config.json must contain an object")
        for key, value in {
            "sequence_len": 1024,
            "vocab_size": 32768,
            "n_layer": 22,
            "n_head": 22,
            "n_kv_head": 22,
            "n_embd": 1408,
            "bos_token_id": 32759,
            "eos_token_id": 32759,
            "pad_token_id": 32759,
            "model_type": "nanochat",
            "architectures": ["NanoChatForCausalLM"],
            "window_pattern": "L",
            "torch_dtype": "bfloat16",
        }.items():
            actual = cfg.get(key)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"NanoChat config requires {key}={value!r}")
        return cls(
            cfg["sequence_len"],
            cfg["vocab_size"],
            cfg["n_layer"],
            cfg["n_head"],
            cfg["n_embd"],
            cfg["bos_token_id"],
        )


def uses_value_embedding(layer, config):
    return layer % 2 == (config.layers - 1) % 2


def tensor_shapes(config):
    width = config.width
    shapes = {
        "transformer.wte.weight": (config.vocab, width),
        "lm_head.weight": (config.vocab, width),
        "resid_lambdas": (config.layers,),
        "x0_lambdas": (config.layers,),
        "smear_gate.weight": (1, 24),
        "smear_lambda": (1,),
        "backout_lambda": (1,),
        "cos": (1, config.length * 10, 1, config.head_dim // 2),
        "sin": (1, config.length * 10, 1, config.head_dim // 2),
    }
    for layer in range(config.layers):
        prefix = f"transformer.h.{layer}"
        for projection in ("q", "k", "v", "proj"):
            shapes[f"{prefix}.attn.c_{projection}.weight"] = (width, width)
        shapes[f"{prefix}.mlp.c_fc.weight"] = (4 * width, width)
        shapes[f"{prefix}.mlp.c_proj.weight"] = (width, 4 * width)
        if uses_value_embedding(layer, config):
            shapes[f"{prefix}.attn.ve_gate.weight"] = (config.heads, 12)
            shapes[f"value_embeds.{layer}.weight"] = (config.vocab, width)
    return shapes


def load_weights(path, config):
    import torch

    values = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    shapes = tensor_shapes(config)
    if not isinstance(values, dict) or set(values) != shapes.keys():
        raise ValueError("NanoChat tensor names do not match the model")
    for name, shape in shapes.items():
        tensor = values[name]
        if (
            type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(
                f"NanoChat tensor {name} must be a BF16 or FP32 tensor of shape {shape}"
            )
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"NanoChat tensor {name} contains a non-finite value")
        if name not in ("cos", "sin") and tensor.dtype == torch.float32:
            rounded = tensor.detach().to(torch.bfloat16)
            if not torch.isfinite(rounded).all().item():
                raise ValueError(f"NanoChat tensor {name} converts to a non-finite BF16 value")
            if name in COEFFICIENTS:
                values[name] = rounded
    return values


def _tokenizer_state(data):
    """Read the protocol-4 encoding state without constructing pickle objects."""
    marker, encoding_type, encoding_instance = object(), object(), object()
    stack, marks = [], []
    for opcode, argument, position in pickletools.genops(data):
        name = opcode.name
        if name == "PROTO" and position == 0 and argument == 4:
            continue
        if name in ("FRAME", "MEMOIZE"):
            continue
        if name in ("SHORT_BINUNICODE", "SHORT_BINBYTES", "BININT1", "BININT2"):
            stack.append(argument)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "MARK":
            marks.append(len(stack))
            stack.append(marker)
        elif name == "SETITEMS":
            start = marks.pop()
            destination = stack[start - 1]
            entries = stack[start + 1 :]
            if start < 1 or type(destination) is not dict or len(entries) % 2:
                raise ValueError("invalid mapping")
            for key, value in zip(entries[::2], entries[1::2], strict=True):
                if type(key) not in (str, bytes) or key in destination:
                    raise ValueError("invalid or repeated mapping key")
                destination[key] = value
            del stack[start:]
        elif name == "STACK_GLOBAL" and stack == ["tiktoken.core", "Encoding"]:
            stack[:] = [encoding_type]
        elif name == "NEWOBJ" and stack == [encoding_type, ()]:
            stack[:] = [encoding_instance]
        elif name == "BUILD" and len(stack) == 2 and stack[0] is encoding_instance:
            if type(stack[1]) is not dict or marks:
                raise ValueError("invalid encoding state")
        elif (
            name == "STOP"
            and position + 1 == len(data)
            and len(stack) == 2
            and stack[0] is encoding_instance
            and type(stack[1]) is dict
            and not marks
        ):
            return stack[1]
        else:
            raise ValueError(f"unexpected tokenizer opcode {name}")
    raise ValueError("missing tokenizer encoding state")


def parse_tokenizer(data):
    """Extract ranked bytes without importing or invoking the checkpoint's classes."""
    if len(data) > 1024 * 1024:
        raise ValueError("NanoChat tokenizer pickle exceeds 1 MiB")
    try:
        state = _tokenizer_state(data)
    except (ValueError, TypeError, IndexError, OverflowError) as error:
        raise ValueError(f"invalid NanoChat tokenizer pickle: {error}") from error
    if set(state) != {"name", "pat_str", "mergeable_ranks", "special_tokens"}:
        raise ValueError("invalid NanoChat tokenizer state")
    pattern = state["pat_str"]
    if pattern != SPLIT_PATTERN:
        raise ValueError("NanoChat tokenizer has an unsupported split pattern")
    ranks = state["mergeable_ranks"]
    specials = state["special_tokens"]
    if (
        state["name"] != "rustbpe"
        or type(ranks) is not dict
        or type(specials) is not dict
        or len(ranks) != 32759
        or len(specials) != 9
    ):
        raise ValueError("invalid NanoChat tokenizer encoding metadata")
    if any(type(key) is not bytes or not 1 <= len(key) <= 255 for key in ranks):
        raise ValueError("invalid NanoChat byte token")
    if any(type(key) is not str or not 1 <= len(key) <= 64 for key in specials):
        raise ValueError("invalid NanoChat special token")
    if any(type(rank) is not int for table in (ranks, specials) for rank in table.values()):
        raise ValueError("invalid NanoChat tokenizer vocabulary ranks")
    if (
        set(ranks.values()) != set(range(32759))
        or specials != {token: 32759 + i for i, token in enumerate(SPECIAL_TOKENS)}
        or any(ranks.get(bytes([byte])) != byte for byte in range(256))
    ):
        raise ValueError("invalid NanoChat tokenizer vocabulary ranks")
    return pattern, ranks, specials


def tokenizer_metadata(pattern, ranks, specials):
    return {
        "pattern": pattern,
        "bytes_by_id": [piece.hex() for piece in sorted(ranks, key=ranks.__getitem__)],
        "specials_by_id": sorted(specials, key=specials.__getitem__),
    }
