# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Header-validated lazy per-layer weight reader for GLM-4 MoE checkpoints."""

from __future__ import annotations

import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from .checkpoint_json import decode_object
from .config import Glm4MoeConfig

BF16 = np.dtype(ml_dtypes.bfloat16)
_SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
_FLOAT_DTYPES = frozenset({"BF16", "F32"})


@dataclass(frozen=True)
class MlpWeights:
    gate_proj: np.ndarray
    up_proj: np.ndarray
    down_proj: np.ndarray


@dataclass(frozen=True)
class MoeWeights:
    gate_weight: np.ndarray
    e_score_correction_bias: np.ndarray
    experts_gate_up: np.ndarray
    experts_down: np.ndarray
    shared_experts: MlpWeights | None


@dataclass(frozen=True)
class LayerWeights:
    input_norm: np.ndarray
    post_attention_norm: np.ndarray
    q_proj: np.ndarray
    k_proj: np.ndarray
    v_proj: np.ndarray
    o_proj: np.ndarray
    q_bias: np.ndarray | None
    k_bias: np.ndarray | None
    v_bias: np.ndarray | None
    q_norm: np.ndarray | None
    k_norm: np.ndarray | None
    dense_mlp: MlpWeights | None
    moe: MoeWeights | None


def _open_readers(model_dir: Path, stack: ExitStack) -> dict:
    single = model_dir / "model.safetensors"
    if single.is_file():
        reader = stack.enter_context(safe_open(str(single), framework="numpy"))
        return dict.fromkeys(reader.keys(), reader)
    index = decode_object((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or any(
            not isinstance(shard, str) or _SHARD_NAME.fullmatch(shard) is None
            for shard in weight_map.values()
        )
    ):
        raise ValueError("GLM-4 MoE checkpoint index contains an invalid shard mapping")
    readers = {}
    for shard in sorted(set(weight_map.values())):
        reader = stack.enter_context(safe_open(str(model_dir / shard), framework="numpy"))
        for key in reader.keys():
            if weight_map.get(key) != shard or key in readers:
                raise ValueError(f"GLM-4 MoE shard and index disagree for {key}")
            readers[key] = reader
    if readers.keys() != weight_map.keys():
        raise ValueError("GLM-4 MoE checkpoint index refers to missing tensors")
    return readers


def _is_mtp_tensor(name: str, config: Glm4MoeConfig) -> bool:
    if config.num_nextn_predict_layers <= 0 or not name.startswith("model.layers."):
        return False
    parts = name.split(".", 3)
    if len(parts) < 4 or not parts[2].isdigit():
        return False
    layer_idx = int(parts[2])
    return (
        str(layer_idx) == parts[2]
        and config.num_hidden_layers
        <= layer_idx
        < config.num_hidden_layers + config.num_nextn_predict_layers
    )


class CheckpointWeights:
    """Validate all safetensors headers up front and load one layer at a time."""

    def __init__(self, model_dir: Path, config: Glm4MoeConfig) -> None:
        self._model_dir = Path(model_dir)
        self._config = config
        self._stack = ExitStack()
        self._readers: dict = {}
        self._packed_experts: dict[int, bool] = {}
        self._tied_lm_head = False
        try:
            self._readers = _open_readers(self._model_dir, self._stack)
            self._validate_headers()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> CheckpointWeights:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()
        self._readers = {}

    def _validate_headers(self) -> None:
        cfg = self._config
        if 2 * cfg.moe_intermediate_size > 2**31 - 1:
            raise ValueError("GLM-4 MoE packed expert intermediate width overflows int32")
        hidden = cfg.hidden_size
        attn = cfg.attention_size
        kv = cfg.kv_size
        base_tensors = 2 if cfg.tie_word_embeddings and "lm_head.weight" not in self._readers else 3
        per_layer_common = 6 + (3 if cfg.attention_bias else 0) + (2 if cfg.use_qk_norm else 0)
        dense_layers = cfg.first_k_dense_replace
        moe_layers = cfg.num_hidden_layers - dense_layers
        min_moe_extra = 2 + (3 if cfg.n_shared_experts > 0 else 0) + 2
        min_required = (
            base_tensors
            + dense_layers * (per_layer_common + 3)
            + moe_layers * (per_layer_common + min_moe_extra)
        )
        if len(self._readers) < min_required:
            raise ValueError(
                f"GLM-4 MoE checkpoint has {len(self._readers)} tensors, fewer than the minimum "
                f"{min_required} required for {cfg.num_hidden_layers} layers"
            )
        expected: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (cfg.vocab_size, hidden),
            "model.norm.weight": (hidden,),
        }
        if "lm_head.weight" in self._readers:
            expected["lm_head.weight"] = (cfg.vocab_size, hidden)
            self._tied_lm_head = False
        elif cfg.tie_word_embeddings:
            self._tied_lm_head = True
        else:
            expected["lm_head.weight"] = (cfg.vocab_size, hidden)

        unpacked_layers = 0
        for layer in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
            if f"model.layers.{layer}.mlp.experts.gate_up_proj" not in self._readers:
                unpacked_layers += 1
        if unpacked_layers:
            exact_min = min_required + unpacked_layers * (3 * cfg.n_routed_experts - 2)
            if len(self._readers) < exact_min:
                raise ValueError(
                    f"GLM-4 MoE checkpoint has {len(self._readers)} tensors, fewer than the "
                    f"{exact_min} required for {cfg.n_routed_experts} unpacked routed experts"
                )

        for layer in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{layer}"
            expected[f"{prefix}.input_layernorm.weight"] = (hidden,)
            expected[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
            expected[f"{prefix}.self_attn.q_proj.weight"] = (attn, hidden)
            expected[f"{prefix}.self_attn.k_proj.weight"] = (kv, hidden)
            expected[f"{prefix}.self_attn.v_proj.weight"] = (kv, hidden)
            expected[f"{prefix}.self_attn.o_proj.weight"] = (hidden, attn)
            if cfg.attention_bias:
                expected[f"{prefix}.self_attn.q_proj.bias"] = (attn,)
                expected[f"{prefix}.self_attn.k_proj.bias"] = (kv,)
                expected[f"{prefix}.self_attn.v_proj.bias"] = (kv,)
            if cfg.use_qk_norm:
                expected[f"{prefix}.self_attn.q_norm.weight"] = (cfg.head_dim,)
                expected[f"{prefix}.self_attn.k_norm.weight"] = (cfg.head_dim,)
            if layer < cfg.first_k_dense_replace:
                expected[f"{prefix}.mlp.gate_proj.weight"] = (cfg.intermediate_size, hidden)
                expected[f"{prefix}.mlp.up_proj.weight"] = (cfg.intermediate_size, hidden)
                expected[f"{prefix}.mlp.down_proj.weight"] = (hidden, cfg.intermediate_size)
            else:
                expected[f"{prefix}.mlp.gate.weight"] = (cfg.n_routed_experts, hidden)
                expected[f"{prefix}.mlp.gate.e_score_correction_bias"] = (cfg.n_routed_experts,)
                if cfg.n_shared_experts > 0:
                    shared_inter = cfg.shared_intermediate_size
                    expected[f"{prefix}.mlp.shared_experts.gate_proj.weight"] = (
                        shared_inter,
                        hidden,
                    )
                    expected[f"{prefix}.mlp.shared_experts.up_proj.weight"] = (shared_inter, hidden)
                    expected[f"{prefix}.mlp.shared_experts.down_proj.weight"] = (
                        hidden,
                        shared_inter,
                    )
                packed_key = f"{prefix}.mlp.experts.gate_up_proj"
                if packed_key in self._readers:
                    self._packed_experts[layer] = True
                    expected[packed_key] = (
                        cfg.n_routed_experts,
                        2 * cfg.moe_intermediate_size,
                        hidden,
                    )
                    expected[f"{prefix}.mlp.experts.down_proj"] = (
                        cfg.n_routed_experts,
                        hidden,
                        cfg.moe_intermediate_size,
                    )
                else:
                    self._packed_experts[layer] = False
                    for expert in range(cfg.n_routed_experts):
                        ep = f"{prefix}.mlp.experts.{expert}"
                        expected[f"{ep}.gate_proj.weight"] = (cfg.moe_intermediate_size, hidden)
                        expected[f"{ep}.up_proj.weight"] = (cfg.moe_intermediate_size, hidden)
                        expected[f"{ep}.down_proj.weight"] = (hidden, cfg.moe_intermediate_size)

        non_mtp_keys = {k for k in self._readers if not _is_mtp_tensor(k, cfg)}
        missing = expected.keys() - non_mtp_keys
        unused = non_mtp_keys - expected.keys()
        if missing or unused:
            raise ValueError(
                f"GLM-4 MoE checkpoint tensor inventory differs: missing={sorted(missing)[:8]}, "
                f"unused={sorted(unused)[:8]}"
            )
        for name, shape in expected.items():
            header = self._readers[name].get_slice(name)
            if tuple(header.get_shape()) != shape or header.get_dtype() not in _FLOAT_DTYPES:
                raise ValueError(f"GLM-4 MoE {name} must be BF16 or FP32 with shape {shape}")

    def tensor_names(self) -> list[str]:
        """Names of every tensor in the checkpoint."""
        return list(self._readers)

    def _bf16(self, name: str) -> np.ndarray:
        raw = self._readers[name].get_tensor(name)
        arr = np.ascontiguousarray(raw, dtype=BF16)
        if not np.isfinite(arr.astype(np.float32, copy=False)).all():
            raise ValueError(f"GLM-4 MoE weight {name} contains non-finite BF16 values")
        return arr

    def _fp32(self, name: str) -> np.ndarray:
        arr = np.ascontiguousarray(self._readers[name].get_tensor(name), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"GLM-4 MoE weight {name} contains non-finite FP32 values")
        return arr

    def load_embedding(self) -> np.ndarray:
        return self._bf16("model.embed_tokens.weight")

    def load_head(self) -> tuple[np.ndarray, np.ndarray]:
        final_norm = self._bf16("model.norm.weight")
        if self._config.tie_word_embeddings:
            embed = self._bf16("model.embed_tokens.weight")
            if "lm_head.weight" in self._readers:
                head = self._bf16("lm_head.weight")
                if not np.array_equal(head.view(np.uint16), embed.view(np.uint16)):
                    raise ValueError(
                        "GLM-4 MoE tie_word_embeddings=true conflicts with a distinct lm_head.weight"
                    )
            return final_norm, embed
        return final_norm, self._bf16("lm_head.weight")

    def load_layer(self, layer: int) -> LayerWeights:
        cfg = self._config
        if not 0 <= layer < cfg.num_hidden_layers:
            raise IndexError(f"GLM-4 MoE layer index {layer} out of range")
        prefix = f"model.layers.{layer}"
        q_bias = self._bf16(f"{prefix}.self_attn.q_proj.bias") if cfg.attention_bias else None
        k_bias = self._bf16(f"{prefix}.self_attn.k_proj.bias") if cfg.attention_bias else None
        v_bias = self._bf16(f"{prefix}.self_attn.v_proj.bias") if cfg.attention_bias else None
        q_norm = self._bf16(f"{prefix}.self_attn.q_norm.weight") if cfg.use_qk_norm else None
        k_norm = self._bf16(f"{prefix}.self_attn.k_norm.weight") if cfg.use_qk_norm else None

        dense_mlp: MlpWeights | None = None
        moe: MoeWeights | None = None
        if layer < cfg.first_k_dense_replace:
            dense_mlp = MlpWeights(
                gate_proj=self._bf16(f"{prefix}.mlp.gate_proj.weight"),
                up_proj=self._bf16(f"{prefix}.mlp.up_proj.weight"),
                down_proj=self._bf16(f"{prefix}.mlp.down_proj.weight"),
            )
        else:
            shared: MlpWeights | None = None
            if cfg.n_shared_experts > 0:
                sp = f"{prefix}.mlp.shared_experts"
                shared = MlpWeights(
                    gate_proj=self._bf16(f"{sp}.gate_proj.weight"),
                    up_proj=self._bf16(f"{sp}.up_proj.weight"),
                    down_proj=self._bf16(f"{sp}.down_proj.weight"),
                )
            if self._packed_experts[layer]:
                gate_up = self._bf16(f"{prefix}.mlp.experts.gate_up_proj")
                down = self._bf16(f"{prefix}.mlp.experts.down_proj")
            else:
                n_exp = cfg.n_routed_experts
                inter = cfg.moe_intermediate_size
                hidden = cfg.hidden_size
                gate_up = np.empty((n_exp, 2 * inter, hidden), dtype=BF16)
                down = np.empty((n_exp, hidden, inter), dtype=BF16)
                for expert in range(n_exp):
                    ep = f"{prefix}.mlp.experts.{expert}"
                    gate_up[expert, :inter] = self._bf16(f"{ep}.gate_proj.weight")
                    gate_up[expert, inter:] = self._bf16(f"{ep}.up_proj.weight")
                    down[expert] = self._bf16(f"{ep}.down_proj.weight")
            moe = MoeWeights(
                gate_weight=self._bf16(f"{prefix}.mlp.gate.weight"),
                e_score_correction_bias=self._fp32(f"{prefix}.mlp.gate.e_score_correction_bias"),
                experts_gate_up=gate_up,
                experts_down=down,
                shared_experts=shared,
            )

        return LayerWeights(
            input_norm=self._bf16(f"{prefix}.input_layernorm.weight"),
            post_attention_norm=self._bf16(f"{prefix}.post_attention_layernorm.weight"),
            q_proj=self._bf16(f"{prefix}.self_attn.q_proj.weight"),
            k_proj=self._bf16(f"{prefix}.self_attn.k_proj.weight"),
            v_proj=self._bf16(f"{prefix}.self_attn.v_proj.weight"),
            o_proj=self._bf16(f"{prefix}.self_attn.o_proj.weight"),
            q_bias=q_bias,
            k_bias=k_bias,
            v_bias=v_bias,
            q_norm=q_norm,
            k_norm=k_norm,
            dense_mlp=dense_mlp,
            moe=moe,
        )
