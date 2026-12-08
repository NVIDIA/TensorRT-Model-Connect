# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zamba2 hybrid decoder topology and its checkpoint tensor contract."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


MAX_CAPACITY = 4096
PREFILL_CHUNK = 64
INT32_MAX = (1 << 31) - 1

DEFAULT_LAYERS_BLOCK_TYPE = (
    ("mamba",)
    + (("mamba",) * 5 + ("hybrid",)) * 7
    + ("mamba",) * 4
    + ("hybrid",)
    + ("mamba",) * 3
    + ("hybrid",)
    + ("mamba",) * 2
)


@dataclass(frozen=True)
class Config:
    width: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    layers_block_type: tuple[str, ...]
    hybrid_layer_ids: tuple[int, ...]
    num_mem_blocks: int
    adapter_rank: int
    mamba_expand: int
    mamba_d_state: int
    mamba_d_conv: int
    mamba_ngroups: int
    n_mamba_heads: int
    mamba_headdim: int
    vocab: int
    capacity: int
    bos: int
    eos: int
    epsilon: float
    theta: float
    time_step_min: float
    use_mem_rope: bool
    tie_word_embeddings: bool

    @property
    def attention_hidden_size(self) -> int:
        return 2 * self.width

    @property
    def query_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def mamba_inner(self) -> int:
        return self.mamba_expand * self.width

    @property
    def conv_dim(self) -> int:
        return self.mamba_inner + 2 * self.mamba_ngroups * self.mamba_d_state

    @property
    def mamba_in_proj_width(self) -> int:
        return self.mamba_inner + self.conv_dim + self.n_mamba_heads

    @property
    def num_hybrid_layers(self) -> int:
        return len(self.hybrid_layer_ids)


def unique_object(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _integer(value: object, label: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer in [{lo}, {hi}]")
    return value


def _boolean(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")
    return value


def _float(value: object, label: str, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{label} must be finite and in [{lo}, {hi}]")
    return float(value)


def _parse_block_types(raw: dict, layers: int) -> tuple[str, ...]:
    if "layers_block_type" not in raw or raw["layers_block_type"] is None:
        block_types = DEFAULT_LAYERS_BLOCK_TYPE
    else:
        raw_types = raw["layers_block_type"]
        if not isinstance(raw_types, list):
            raise ValueError("layers_block_type must be a list of layer type strings")
        normalized = []
        for idx, item in enumerate(raw_types):
            if item in ("mamba", "linear_attention"):
                normalized.append("mamba")
            elif item == "hybrid":
                normalized.append("hybrid")
            else:
                raise ValueError(f"Unsupported Zamba2 layers_block_type[{idx}]={item!r}")
        block_types = tuple(normalized)
    if len(block_types) != layers:
        raise ValueError(
            f"layers_block_type length ({len(block_types)}) must equal num_hidden_layers ({layers})"
        )
    if "hybrid" not in block_types:
        raise ValueError("Zamba2 requires at least one hybrid layer")
    return block_types


def _parse_rope_theta(raw: dict) -> float:
    theta: object = raw.get("rope_theta", 10000.0)
    if "rope_scaling" in raw and raw["rope_scaling"] is not None:
        if "rope_parameters" in raw and raw["rope_parameters"] is not None:
            raise ValueError("Zamba2 cannot specify both rope_scaling and rope_parameters")
    for field in ("rope_scaling", "rope_parameters"):
        if field not in raw or raw[field] is None:
            continue
        rope = raw[field]
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type") != "default"
            or rope.keys() - {"rope_type", "rope_theta"}
        ):
            raise ValueError("Zamba2 supports only default RoPE parameters")
        if "rope_theta" in rope:
            theta = rope["rope_theta"]
    return _float(theta, "rope_theta", 1.0, 2.0**32)


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "zamba2" or raw.get("architectures") != ["Zamba2ForCausalLM"]:
        raise ValueError("Expected a Zamba2ForCausalLM checkpoint")
    if "quantization_config" in raw and raw["quantization_config"] is not None:
        raise ValueError("Zamba2 requires an unquantized BF16 checkpoint")

    hidden_act = raw.get("hidden_act", "gelu")
    if hidden_act != "gelu":
        raise ValueError(f"Zamba2 supports only hidden_act='gelu', got {hidden_act!r}")

    for field, required in (
        ("add_bias_linear", False),
        ("use_conv_bias", True),
        ("use_long_context", False),
        ("use_shared_attention_adapter", False),
    ):
        value = raw.get(field, required)
        if _boolean(value, field) != required:
            raise ValueError(f"Zamba2 requires {field}={required!r}")

    if "use_shared_mlp_adapter" in raw:
        if not _boolean(raw["use_shared_mlp_adapter"], "use_shared_mlp_adapter"):
            raise ValueError("Zamba2 requires use_shared_mlp_adapter=True")

    if "time_step_limit" in raw and raw["time_step_limit"] is not None:
        raise ValueError("Zamba2 supports only time_step_limit=None")

    use_mem_rope = _boolean(raw.get("use_mem_rope", False), "use_mem_rope")
    tie_word_embeddings = _boolean(raw.get("tie_word_embeddings", True), "tie_word_embeddings")

    width = _integer(raw.get("hidden_size", 2560), "hidden_size", 2, 32768)
    raw_inter = raw.get("intermediate_size", None)
    intermediate = (
        4 * width
        if raw_inter is None
        else _integer(raw_inter, "intermediate_size", 1, 131072)
    )
    if "ffn_hidden_size" in raw and raw["ffn_hidden_size"] is not None:
        if _integer(raw["ffn_hidden_size"], "ffn_hidden_size", 1, 131072) != intermediate:
            raise ValueError("Zamba2 ffn_hidden_size must match intermediate_size")

    heads = _integer(raw.get("num_attention_heads", 32), "num_attention_heads", 1, 256)
    raw_kv_heads = raw.get("num_key_value_heads", None)
    kv_heads = heads if raw_kv_heads is None else _integer(raw_kv_heads, "num_key_value_heads", 1, heads)
    if heads % kv_heads != 0:
        raise ValueError("Zamba2 num_attention_heads must be divisible by num_key_value_heads")
    if (2 * width) % heads != 0:
        raise ValueError("Zamba2 2 * hidden_size must be divisible by num_attention_heads")
    head_dim = (2 * width) // heads
    if head_dim < 2 or head_dim > 512 or (use_mem_rope and head_dim % 2 != 0):
        raise ValueError("Zamba2 attention_head_dim must be in [2, 512] and even for RoPE")

    if "attention_hidden_size" in raw and raw["attention_hidden_size"] is not None:
        if _integer(raw["attention_hidden_size"], "attention_hidden_size", 2, 65536) != 2 * width:
            raise ValueError("Zamba2 attention_hidden_size must equal 2 * hidden_size")
    if "attention_head_dim" in raw and raw["attention_head_dim"] is not None:
        if _integer(raw["attention_head_dim"], "attention_head_dim", 2, 512) != head_dim:
            raise ValueError("Zamba2 attention_head_dim must equal 2 * hidden_size // num_attention_heads")

    layers = _integer(raw.get("num_hidden_layers", 54), "num_hidden_layers", 1, 128)
    layers_block_type = _parse_block_types(raw, layers)
    hybrid_layer_ids = tuple(idx for idx, kind in enumerate(layers_block_type) if kind == "hybrid")
    if "hybrid_layer_ids" in raw and raw["hybrid_layer_ids"] is not None:
        raw_hids = raw["hybrid_layer_ids"]
        if (
            not isinstance(raw_hids, list)
            or any(type(v) is not int for v in raw_hids)
            or tuple(raw_hids) != hybrid_layer_ids
        ):
            raise ValueError("Zamba2 hybrid_layer_ids must match hybrid positions in layers_block_type")

    num_mem_blocks = _integer(raw.get("num_mem_blocks", 1), "num_mem_blocks", 1, len(hybrid_layer_ids))
    adapter_rank = _integer(raw.get("adapter_rank", 128), "adapter_rank", 1, 4096)

    mamba_expand = _integer(raw.get("mamba_expand", 2), "mamba_expand", 1, 8)
    mamba_d_state = _integer(raw.get("mamba_d_state", 64), "mamba_d_state", 1, 256)
    mamba_d_conv = _integer(raw.get("mamba_d_conv", 4), "mamba_d_conv", 2, 16)
    mamba_ngroups = _integer(raw.get("mamba_ngroups", 1), "mamba_ngroups", 1, 64)
    n_mamba_heads = _integer(raw.get("n_mamba_heads", 8), "n_mamba_heads", 1, 256)

    mamba_inner = mamba_expand * width
    if mamba_inner % n_mamba_heads != 0:
        raise ValueError("Zamba2 mamba_expand * hidden_size must be divisible by n_mamba_heads")
    if n_mamba_heads % mamba_ngroups != 0:
        raise ValueError("Zamba2 n_mamba_heads must be divisible by mamba_ngroups")
    if mamba_inner % mamba_ngroups != 0:
        raise ValueError("Zamba2 mamba_inner must be divisible by mamba_ngroups")
    mamba_headdim = mamba_inner // n_mamba_heads
    if not 1 <= mamba_headdim <= 1024:
        raise ValueError("Zamba2 mamba_headdim must be in [1, 1024]")
    if "mamba_headdim" in raw and raw["mamba_headdim"] is not None:
        if _integer(raw["mamba_headdim"], "mamba_headdim", 1, 1024) != mamba_headdim:
            raise ValueError("Zamba2 mamba_headdim must equal (mamba_expand * hidden_size) // n_mamba_heads")
    conv_dim = mamba_inner + 2 * mamba_ngroups * mamba_d_state
    if not 1 <= conv_dim <= 262144:
        raise ValueError("Zamba2 conv_dim must be in [1, 262144]")

    vocab = _integer(raw.get("vocab_size", 32000), "vocab_size", 1, 262144)
    positional = _integer(
        raw.get("max_position_embeddings", 4096), "max_position_embeddings", 2, INT32_MAX
    )
    maximum = min(MAX_CAPACITY, positional)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )

    bos = _integer(raw.get("bos_token_id", 1), "bos_token_id", 0, vocab - 1)
    eos = _integer(raw.get("eos_token_id", 2), "eos_token_id", 0, vocab - 1)
    eps = _float(raw.get("rms_norm_eps", 1e-5), "rms_norm_eps", 2.0**-126, 1.0)
    theta = _parse_rope_theta(raw)
    time_step_min = _float(raw.get("time_step_min", 0.001), "time_step_min", 0.0, 100.0)

    return Config(
        width=width,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        layers_block_type=layers_block_type,
        hybrid_layer_ids=hybrid_layer_ids,
        num_mem_blocks=num_mem_blocks,
        adapter_rank=adapter_rank,
        mamba_expand=mamba_expand,
        mamba_d_state=mamba_d_state,
        mamba_d_conv=mamba_d_conv,
        mamba_ngroups=mamba_ngroups,
        n_mamba_heads=n_mamba_heads,
        mamba_headdim=mamba_headdim,
        vocab=vocab,
        capacity=capacity,
        bos=bos,
        eos=eos,
        epsilon=eps,
        theta=theta,
        time_step_min=time_step_min,
        use_mem_rope=use_mem_rope,
        tie_word_embeddings=tie_word_embeddings,
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab, cfg.width),
        "model.final_layernorm.weight": (cfg.width,),
    }
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab, cfg.width)

    mamba_shapes = {
        "input_layernorm.weight": (cfg.width,),
        "mamba.in_proj.weight": (cfg.mamba_in_proj_width, cfg.width),
        "mamba.out_proj.weight": (cfg.width, cfg.mamba_inner),
        "mamba.conv1d.weight": (cfg.conv_dim, 1, cfg.mamba_d_conv),
        "mamba.conv1d.bias": (cfg.conv_dim,),
        "mamba.dt_bias": (cfg.n_mamba_heads,),
        "mamba.A_log": (cfg.n_mamba_heads,),
        "mamba.D": (cfg.n_mamba_heads,),
        "mamba.norm.weight": (cfg.mamba_inner,),
    }

    for layer_idx, kind in enumerate(cfg.layers_block_type):
        if kind == "mamba":
            prefix = f"model.layers.{layer_idx}."
        else:
            shapes[f"model.layers.{layer_idx}.linear.weight"] = (cfg.width, cfg.width)
            prefix = f"model.layers.{layer_idx}.mamba_decoder."
        for key, shape in mamba_shapes.items():
            shapes[prefix + key] = shape

    for block_id in range(cfg.num_mem_blocks):
        owner_layer = cfg.hybrid_layer_ids[block_id]
        st = f"model.layers.{owner_layer}.shared_transformer."
        shapes[st + "input_layernorm.weight"] = (cfg.attention_hidden_size,)
        shapes[st + "pre_ff_layernorm.weight"] = (cfg.width,)
        shapes[st + "self_attn.q_proj.weight"] = (cfg.query_width, cfg.attention_hidden_size)
        shapes[st + "self_attn.k_proj.weight"] = (cfg.kv_width, cfg.attention_hidden_size)
        shapes[st + "self_attn.v_proj.weight"] = (cfg.kv_width, cfg.attention_hidden_size)
        shapes[st + "self_attn.o_proj.weight"] = (cfg.width, cfg.query_width)
        shapes[st + "feed_forward.gate_up_proj.weight"] = (2 * cfg.intermediate, cfg.width)
        shapes[st + "feed_forward.down_proj.weight"] = (cfg.width, cfg.intermediate)
        for hybrid_idx in range(cfg.num_hybrid_layers):
            if hybrid_idx % cfg.num_mem_blocks == block_id:
                adapter = f"{st}feed_forward.gate_up_proj_adapter_list.{hybrid_idx}."
                shapes[adapter + "0.weight"] = (cfg.adapter_rank, cfg.width)
                shapes[adapter + "1.weight"] = (2 * cfg.intermediate, cfg.adapter_rank)

    return shapes
