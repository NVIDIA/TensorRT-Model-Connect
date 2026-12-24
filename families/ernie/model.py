# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an ERNIE encoder bundle as a strongly typed TensorRT network (fp16 or fp32)."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .quantization import (
    FORMATS,
    load_activation_scales,
    quantize_fp8_weight,
    reject_quantized_checkpoint,
)
from .support import TASKS, is_ernie_model_config

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

_INT32_MAX = (1 << 31) - 1
PRECISIONS = ("fp16", "fp32")
_DEFAULT_MAX_SEQUENCE_LENGTH = 512
_OPT_SEQUENCE_LENGTH = 64


@dataclass(frozen=True)
class ErnieConfig:
    """Validated ERNIE encoder architecture settings."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    type_vocab_size: int
    pad_token_id: int
    layer_norm_eps: float
    use_task_id: bool
    task_type_vocab_size: int
    default_max_sequence_length: int


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate ERNIE JSON key: {key}")
        result[key] = value
    return result


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"ERNIE checkpoint lacks {label}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise ValueError(f"ERNIE {label} must be a JSON object")
    return data


def _require_int(obj: dict[str, object], key: str, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    value = obj.get(key)
    if type(value) is not int or not (minimum <= value <= maximum):
        raise ValueError(f"ERNIE config requires integer {key} in [{minimum}, {maximum}], got {value!r}")
    return value


def _require_bool(obj: dict[str, object], key: str, *, default: bool | None = None) -> bool:
    if key not in obj:
        if default is None:
            raise ValueError(f"ERNIE config requires boolean {key}")
        return default
    value = obj[key]
    if type(value) is not bool:
        raise ValueError(f"ERNIE config requires boolean {key}, got {value!r}")
    return value


def _require_positive_float(obj: dict[str, object], key: str) -> float:
    value = obj.get(key)
    if type(value) not in (int, float):
        raise ValueError(f"ERNIE config requires numeric {key}, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 1.0:
        raise ValueError(f"ERNIE config requires {key} in (0, 1], got {value!r}")
    f32 = float(np.float32(numeric))
    if not math.isfinite(f32) or f32 < float(np.finfo(np.float32).tiny):
        raise ValueError(f"ERNIE config {key} underflows normal float32: {value!r}")
    return f32


def _validate_sentence_transformer_metadata(
    model_dir: Path, hidden_size: int, max_position_embeddings: int
) -> int | None:
    pooling_dir: Path | None = None
    modules_path = model_dir / "modules.json"
    if modules_path.is_file():
        modules = json.loads(
            modules_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
        )
        if not isinstance(modules, list) or len(modules) != 2:
            raise ValueError("ERNIE modules.json must list exactly [Transformer, Pooling]")
        first, second = modules
        if (
            not isinstance(first, dict)
            or not isinstance(second, dict)
            or first.get("type") != "sentence_transformers.models.Transformer"
            or first.get("path") != ""
            or second.get("type") != "sentence_transformers.models.Pooling"
            or not isinstance(second.get("path"), str)
            or not second["path"]
        ):
            raise ValueError(
                "ERNIE supports only [Transformer, Pooling] Sentence Transformers modules"
            )
        pooling_rel = Path(second["path"])
        if pooling_rel.is_absolute() or ".." in pooling_rel.parts:
            raise ValueError(f"ERNIE pooling path must stay inside checkpoint: {second['path']!r}")
        pooling_dir = model_dir / pooling_rel
    elif (model_dir / "1_Pooling" / "config.json").is_file():
        pooling_dir = model_dir / "1_Pooling"

    if pooling_dir is not None:
        pooling_cfg = _load_json_object(pooling_dir / "config.json", "pooling config.json")
        dim = pooling_cfg.get("word_embedding_dimension")
        if type(dim) is not int or dim != hidden_size:
            raise ValueError(
                f"ERNIE pooling word_embedding_dimension must match hidden_size={hidden_size}, got {dim!r}"
            )
        if _require_bool(pooling_cfg, "pooling_mode_mean_tokens") is not True:
            raise ValueError("ERNIE supports only mean-token Sentence Transformers pooling")
        for key, value in pooling_cfg.items():
            if key.startswith("pooling_mode_") and key != "pooling_mode_mean_tokens":
                if type(value) is not bool or value is not False:
                    raise ValueError(f"ERNIE does not support pooling option {key}={value!r}")

    sbert_path = model_dir / "sentence_bert_config.json"
    if sbert_path.is_file():
        sbert_cfg = _load_json_object(sbert_path, "sentence_bert_config.json")
        if "do_lower_case" in sbert_cfg and sbert_cfg["do_lower_case"] is not False:
            raise ValueError(
                "ERNIE sentence_bert_config.json requires do_lower_case=false "
                "(lowercasing is owned by tokenizer.json)"
            )
        if "max_seq_length" in sbert_cfg:
            return _require_int(
                sbert_cfg, "max_seq_length", minimum=2, maximum=max_position_embeddings
            )
    return None


def _read_config(model_dir: Path) -> ErnieConfig:
    config = _load_json_object(model_dir / "config.json", "config.json")
    if not is_ernie_model_config(config):
        raise ValueError(
            "ERNIE requires model_type='ernie' and architectures list containing 'ErnieModel', "
            f"got model_type={config.get('model_type')!r}, architectures={config.get('architectures')!r}"
        )
    if config.get("hidden_act") != "gelu":
        raise ValueError(f"ERNIE requires hidden_act='gelu', got {config.get('hidden_act')!r}")
    if config.get("position_embedding_type", "absolute") != "absolute":
        raise ValueError("ERNIE requires absolute position embeddings")
    if _require_bool(config, "is_decoder", default=False):
        raise ValueError("ERNIE supports only encoder-only checkpoints (is_decoder=false)")
    if _require_bool(config, "add_cross_attention", default=False):
        raise ValueError("ERNIE does not support cross-attention")

    hidden_size = _require_int(config, "hidden_size", minimum=1)
    num_hidden_layers = _require_int(config, "num_hidden_layers", minimum=1)
    num_attention_heads = _require_int(config, "num_attention_heads", minimum=1)
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"ERNIE hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        )
    intermediate_size = _require_int(config, "intermediate_size", minimum=1)
    vocab_size = _require_int(config, "vocab_size", minimum=1)
    max_position_embeddings = _require_int(config, "max_position_embeddings", minimum=2)
    type_vocab_size = _require_int(config, "type_vocab_size", minimum=1)
    pad_token_id = _require_int(config, "pad_token_id", minimum=0, maximum=vocab_size - 1)
    layer_norm_eps = _require_positive_float(config, "layer_norm_eps")
    use_task_id = _require_bool(config, "use_task_id", default=False)
    task_type_vocab_size = (
        _require_int(config, "task_type_vocab_size", minimum=1) if use_task_id else 0
    )

    sbert_max_seq = _validate_sentence_transformer_metadata(
        model_dir, hidden_size, max_position_embeddings
    )
    default_max_seq = (
        sbert_max_seq
        if sbert_max_seq is not None
        else min(_DEFAULT_MAX_SEQUENCE_LENGTH, max_position_embeddings)
    )
    return ErnieConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        pad_token_id=pad_token_id,
        layer_norm_eps=layer_norm_eps,
        use_task_id=use_task_id,
        task_type_vocab_size=task_type_vocab_size,
        default_max_sequence_length=default_max_seq,
    )


def _validate_post_processor(
    post: object, vocab: dict[str, int], vocab_size: int
) -> tuple[int, int]:
    if not isinstance(post, dict):
        raise ValueError("ERNIE tokenizer.json requires a post_processor object")
    pp_type = post.get("type")
    if pp_type == "TemplateProcessing":
        single = post.get("single")
        special_tokens = post.get("special_tokens")
        if (
            not isinstance(single, list)
            or len(single) != 3
            or not isinstance(special_tokens, dict)
            or not all(isinstance(item, dict) and len(item) == 1 for item in single)
        ):
            raise ValueError("ERNIE TemplateProcessing requires [CLS] Sequence(A) [SEP]")
        cls_spec = single[0].get("SpecialToken")
        seq_spec = single[1].get("Sequence")
        sep_spec = single[2].get("SpecialToken")
        if (
            not isinstance(cls_spec, dict)
            or not isinstance(seq_spec, dict)
            or not isinstance(sep_spec, dict)
            or seq_spec.get("id") != "A"
            or type(seq_spec.get("type_id")) is not int
            or seq_spec.get("type_id") != 0
            or type(cls_spec.get("type_id")) is not int
            or cls_spec.get("type_id") != 0
            or type(sep_spec.get("type_id")) is not int
            or sep_spec.get("type_id") != 0
            or not isinstance(cls_spec.get("id"), str)
            or not cls_spec["id"]
            or not isinstance(sep_spec.get("id"), str)
            or not sep_spec["id"]
        ):
            raise ValueError("ERNIE TemplateProcessing single template does not match [CLS] A [SEP]")
        ids_out: list[int] = []
        for key in (cls_spec["id"], sep_spec["id"]):
            entry = special_tokens.get(key)
            if not isinstance(entry, dict):
                raise ValueError(f"ERNIE TemplateProcessing lacks special_tokens[{key!r}]")
            entry_ids = entry.get("ids")
            if (
                not isinstance(entry_ids, list)
                or len(entry_ids) != 1
                or type(entry_ids[0]) is not int
                or not (0 <= entry_ids[0] < vocab_size)
            ):
                raise ValueError(f"ERNIE TemplateProcessing has invalid special token id for {key!r}")
            if key in vocab and vocab[key] != entry_ids[0]:
                raise ValueError(f"ERNIE TemplateProcessing id for {key!r} disagrees with vocab")
            ids_out.append(entry_ids[0])
        return ids_out[0], ids_out[1]

    if pp_type == "BertProcessing":
        ids_out = []
        for field in ("cls", "sep"):
            pair = post.get(field)
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not pair[0]
                or type(pair[1]) is not int
                or not (0 <= pair[1] < vocab_size)
            ):
                raise ValueError(f"ERNIE BertProcessing has invalid {field} specification")
            if pair[0] in vocab and vocab[pair[0]] != pair[1]:
                raise ValueError(f"ERNIE BertProcessing {field} id disagrees with vocab")
            ids_out.append(pair[1])
        return ids_out[0], ids_out[1]

    raise ValueError(f"ERNIE tokenizer.json requires TemplateProcessing or BertProcessing, got {pp_type!r}")


def _validate_tokenizer_json(tokenizer: dict[str, object], vocab_size: int) -> tuple[int, int]:
    """Verify the WordPiece tokenizer.json matches the native C++ tokenizer contract."""
    version = tokenizer.get("version")
    if version is not None and version != "1.0":
        raise ValueError(f"ERNIE tokenizer.json version must be '1.0', got {version!r}")

    normalizer = tokenizer.get("normalizer")
    if not isinstance(normalizer, dict) or normalizer.get("type") != "BertNormalizer":
        raise ValueError("ERNIE tokenizer.json requires a BertNormalizer")
    for flag in ("clean_text", "handle_chinese_chars", "lowercase"):
        if type(normalizer.get(flag)) is not bool:
            raise ValueError(f"ERNIE BertNormalizer requires boolean {flag}")
    strip_accents = normalizer.get("strip_accents")
    if strip_accents is not None and type(strip_accents) is not bool:
        raise ValueError("ERNIE BertNormalizer strip_accents must be boolean or null")

    pre_tokenizer = tokenizer.get("pre_tokenizer")
    if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "BertPreTokenizer":
        raise ValueError("ERNIE tokenizer.json requires a BertPreTokenizer")

    model = tokenizer.get("model")
    if not isinstance(model, dict) or model.get("type") != "WordPiece":
        raise ValueError("ERNIE tokenizer.json requires a WordPiece model")
    unk_token = model.get("unk_token")
    if not isinstance(unk_token, str) or not unk_token:
        raise ValueError("ERNIE WordPiece model requires a non-empty unk_token")
    prefix = model.get("continuing_subword_prefix")
    if not isinstance(prefix, str):
        raise ValueError("ERNIE WordPiece model requires a string continuing_subword_prefix")
    max_chars = model.get("max_input_chars_per_word")
    if type(max_chars) is not int or not (1 <= max_chars <= 1024):
        raise ValueError("ERNIE WordPiece max_input_chars_per_word must be an integer in [1, 1024]")

    vocab_obj = model.get("vocab")
    if not isinstance(vocab_obj, dict) or not vocab_obj:
        raise ValueError("ERNIE WordPiece model requires a non-empty vocab object")
    seen_ids: set[int] = set()
    vocab: dict[str, int] = {}
    for token, token_id in vocab_obj.items():
        if not isinstance(token, str) or not token:
            raise ValueError("ERNIE WordPiece vocab tokens must be non-empty strings")
        if type(token_id) is not int or not (0 <= token_id < vocab_size):
            raise ValueError(
                f"ERNIE WordPiece vocab id for {token!r} must be in [0, {vocab_size}), got {token_id!r}"
            )
        if token_id in seen_ids:
            raise ValueError(f"ERNIE WordPiece vocab has duplicate token id {token_id}")
        seen_ids.add(token_id)
        vocab[token] = token_id

    if unk_token not in vocab:
        raise ValueError(f"ERNIE WordPiece unk_token {unk_token!r} is missing from vocab")

    added = tokenizer.get("added_tokens")
    if added is None:
        added = []
    if not isinstance(added, list):
        raise ValueError("ERNIE tokenizer.json added_tokens must be a list")
    all_tokens = dict(vocab)
    seen_added: set[str] = set()
    next_added_id = len(vocab)
    for entry in added:
        if not isinstance(entry, dict):
            raise ValueError("ERNIE added_tokens entries must be objects")
        content = entry.get("content")
        token_id = entry.get("id")
        if not isinstance(content, str) or not content:
            raise ValueError("ERNIE added token content must be a non-empty string")
        if content in seen_added:
            raise ValueError(f"ERNIE added_tokens has duplicate content {content!r}")
        seen_added.add(content)
        if type(token_id) is not int or not (0 <= token_id < vocab_size):
            raise ValueError(f"ERNIE added token {content!r} id out of range [0, {vocab_size})")
        for key in ("special", "single_word", "lstrip", "rstrip", "normalized"):
            if type(entry.get(key)) is not bool:
                raise ValueError(f"ERNIE added token {content!r} requires boolean {key}")
        if entry["single_word"] or entry["lstrip"] or entry["rstrip"] or entry["normalized"]:
            raise ValueError(
                f"ERNIE added token {content!r} uses unsupported matching flags "
                "(single_word/lstrip/rstrip/normalized)"
            )
        if content in vocab:
            if vocab[content] != token_id:
                raise ValueError(f"ERNIE added token {content!r} id disagrees with vocab")
        else:
            if token_id != next_added_id or token_id in seen_ids:
                raise ValueError(
                    f"ERNIE added token {content!r} must have sequential id {next_added_id}, "
                    f"got {token_id}"
                )
            all_tokens[content] = token_id
            seen_ids.add(token_id)
            next_added_id += 1

    return _validate_post_processor(tokenizer.get("post_processor"), all_tokens, vocab_size)


class _WeightStore:
    """Validated reader over single-file or sharded safetensors checkpoints."""

    def __init__(self, handles: list[object], key_map: dict[str, tuple[object, str]], prefix: str):
        self._handles = handles
        self._key_map = key_map
        self._prefix = prefix

    @classmethod
    def open(cls, stack: ExitStack, model_dir: Path) -> "_WeightStore":
        from safetensors import safe_open

        index_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"
        handles = []
        raw_map: dict[str, tuple[object, str]] = {}
        if index_path.is_file():
            index = _load_json_object(index_path, "model.safetensors.index.json")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("ERNIE safetensors index weight_map must be a non-empty object")
            shard_handles: dict[str, tuple[object, set[str]]] = {}
            for key, shard_name in weight_map.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"ERNIE safetensors index tensor key is invalid: {key!r}")
                if (
                    not isinstance(shard_name, str)
                    or not shard_name
                    or Path(shard_name).is_absolute()
                    or ".." in Path(shard_name).parts
                ):
                    raise ValueError(f"ERNIE safetensors shard name is invalid: {shard_name!r}")
                if shard_name not in shard_handles:
                    shard = model_dir / shard_name
                    if not shard.is_file():
                        raise ValueError(f"ERNIE safetensors shard is missing: {shard}")
                    handle = stack.enter_context(safe_open(shard, framework="np"))
                    handles.append(handle)
                    shard_handles[shard_name] = (handle, set(handle.keys()))
                handle, available_keys = shard_handles[shard_name]
                if key not in available_keys:
                    raise ValueError(
                        f"ERNIE safetensors index maps {key!r} to {shard_name!r}, "
                        "but that shard does not contain it"
                    )
                raw_map[key] = (handle, key)
        elif single_path.is_file():
            handle = stack.enter_context(safe_open(single_path, framework="np"))
            handles.append(handle)
            for key in handle.keys():
                raw_map[key] = (handle, key)
        else:
            raise ValueError(f"ERNIE checkpoint lacks model.safetensors in {model_dir}")

        has_plain = "embeddings.word_embeddings.weight" in raw_map
        has_prefixed = "ernie.embeddings.word_embeddings.weight" in raw_map
        if has_plain and has_prefixed:
            raise ValueError("ERNIE checkpoint mixes prefixed and unprefixed tensor names")
        if not has_plain and not has_prefixed:
            raise ValueError("ERNIE checkpoint lacks embeddings.word_embeddings.weight")
        prefix = "ernie." if has_prefixed else ""
        return cls(handles, raw_map, prefix)

    def read_fp32(self, key: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        full_key = self._prefix + key
        entry = self._key_map.get(full_key)
        if entry is None:
            raise ValueError(f"ERNIE checkpoint lacks required weight: {full_key}")
        handle, raw_key = entry
        tensor = handle.get_slice(raw_key)
        if tensor.get_dtype() != "F32" or tuple(tensor.get_shape()) != expected_shape:
            raise ValueError(
                f"ERNIE weight {full_key} must be F32 with shape {expected_shape}, "
                f"got {tensor.get_dtype()} {tuple(tensor.get_shape())}"
            )
        value = np.ascontiguousarray(tensor[:], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"ERNIE weight {full_key} contains non-finite values")
        return value


class _Graph:
    """The encoder graph. ``precision`` fp16 runs the linears, the attention core and the GELU in
    fp16; the embeddings sum, every residual sum, the LayerNorms and both outputs stay fp32."""

    def __init__(
        self,
        trt,
        network,
        weights: _WeightStore,
        cfg: ErnieConfig,
        precision: str = "fp32",
        fp8_scales: dict[str, float] | None = None,
    ):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.cfg = cfg
        self.ew = trt.ElementWiseOperation
        self.mm = trt.MatrixOperation
        self.dtype = np.float16 if precision == "fp16" else np.float32
        self.compute = trt.float16 if precision == "fp16" else trt.float32
        self.fp8_scales = fp8_scales or {}
        self._keep: list[np.ndarray] = []  # FP8 weight bytes referenced until the build ends

    def constant(self, data: np.ndarray):
        data = np.ascontiguousarray(data)
        return self.network.add_constant(data.shape, data).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def fp8_constant(self, data: np.ndarray, dtype):
        data = np.ascontiguousarray(data)
        self._keep.append(data)
        return self.network.add_constant(
            data.shape, self.trt.Weights(dtype, data.ctypes.data, data.size)
        ).get_output(0)

    def fp8_matmul(self, x, weight: np.ndarray, input_scale: float):
        """FP8 W8A8 ``x @ weight.T``: static input scale, per-tensor weight scale, fp16 out."""
        trt = self.trt
        packed, weight_scale = quantize_fp8_weight(weight)
        stored = self.fp8_constant(packed, trt.DataType.FP8)
        weight_dq = self.network.add_dequantize(
            stored, self.constant(np.array([weight_scale], dtype=np.float32)), trt.float16
        ).get_output(0)
        scale = self.constant(np.array([input_scale], dtype=np.float32))
        quantized = self.network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        x_dq = self.network.add_dequantize(quantized, scale, trt.float16).get_output(0)
        return self.network.add_matrix_multiply(
            x_dq, self.mm.NONE, weight_dq, self.mm.TRANSPOSE
        ).get_output(0)

    def elementwise(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def reshape(self, tensor, shape):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, tensor, axes):
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = self.trt.Permutation(axes)
        return layer.get_output(0)

    def gather(self, table, indices):
        return self.network.add_gather(table, indices, 0).get_output(0)

    def prefix_like(self, tensor, like, max_length: int):
        layer = self.network.add_slice(tensor, (0,), (max_length,), (1,))
        layer.set_input(2, self.network.add_shape(like).get_output(0))
        return layer.get_output(0)

    def linear(self, x, key: str, in_width: int, out_width: int):
        """``x @ weight.T + bias`` in the compute type."""
        weight = self.weights.read_fp32(f"{key}.weight", (out_width, in_width))
        bias = self.weights.read_fp32(f"{key}.bias", (out_width,))[None, :]
        bias = self.constant(bias.astype(self.dtype))
        x = self.cast(x, self.compute)
        input_scale = self.fp8_scales.get(key)
        if input_scale is not None:
            projected = self.fp8_matmul(x, weight, input_scale)
        else:
            projected = self.network.add_matrix_multiply(
                x, self.mm.NONE, self.constant(weight.astype(self.dtype)), self.mm.TRANSPOSE
            ).get_output(0)
        return self.elementwise(projected, bias, self.ew.SUM)

    def norm(self, x, key: str):
        width = self.cfg.hidden_size
        scale = self.constant(self.weights.read_fp32(f"{key}.weight", (width,))[None, :])
        bias = self.constant(self.weights.read_fp32(f"{key}.bias", (width,))[None, :])
        layer = self.network.add_normalization_v2(x, scale, bias, 1 << 1)
        layer.epsilon = self.cfg.layer_norm_eps
        return layer.get_output(0)

    def encoder_layer(self, x, index: int):
        width = self.cfg.hidden_size
        heads = self.cfg.num_attention_heads
        head_dim = width // heads
        prefix = f"encoder.layer.{index}"
        attention = f"{prefix}.attention"

        query, keys, values = [
            self.transpose(
                self.reshape(
                    self.linear(x, f"{attention}.self.{name}", width, width), (-1, heads, head_dim)
                ),
                (1, 0, 2),
            )
            for name in ("query", "key", "value")
        ]
        scale = self.constant(np.full((1, 1, 1), head_dim**-0.5, dtype=self.dtype))
        query = self.elementwise(query, scale, self.ew.PROD)
        scores = self.network.add_matrix_multiply(query, self.mm.NONE, keys, self.mm.TRANSPOSE)
        softmax = self.network.add_softmax(scores.get_output(0))
        softmax.axes = 1 << 2
        context = self.network.add_matrix_multiply(
            softmax.get_output(0), self.mm.NONE, values, self.mm.NONE
        )
        attn_rows = self.reshape(self.transpose(context.get_output(0), (1, 0, 2)), (-1, width))
        attn_out = self.linear(attn_rows, f"{attention}.output.dense", width, width)
        x = self.norm(
            self.elementwise(x, self.cast(attn_out, self.trt.float32), self.ew.SUM),
            f"{attention}.output.LayerNorm",
        )

        intermediate = self.network.add_activation(
            self.linear(x, f"{prefix}.intermediate.dense", width, self.cfg.intermediate_size),
            self.trt.ActivationType.GELU_ERF,
        ).get_output(0)
        ffn_out = self.linear(intermediate, f"{prefix}.output.dense", self.cfg.intermediate_size, width)
        return self.norm(
            self.elementwise(x, self.cast(ffn_out, self.trt.float32), self.ew.SUM),
            f"{prefix}.output.LayerNorm",
        )


def _build_ernie_graph(g: _Graph, input_ids, max_length: int):
    cfg = g.cfg
    word_table = g.weights.read_fp32("embeddings.word_embeddings.weight", (cfg.vocab_size, cfg.hidden_size))
    pos_table = g.weights.read_fp32(
        "embeddings.position_embeddings.weight", (cfg.max_position_embeddings, cfg.hidden_size)
    )
    type_table = g.weights.read_fp32(
        "embeddings.token_type_embeddings.weight", (cfg.type_vocab_size, cfg.hidden_size)
    )

    def table_rows(table, indices):
        # The tables are stored in the compute type; the embedding sum runs in fp32.
        rows = g.gather(g.constant(table.astype(g.dtype)), indices)
        return g.cast(rows, g.trt.float32)

    hidden = table_rows(word_table, input_ids)
    hidden = g.elementwise(hidden, g.constant(type_table[0:1]), g.ew.SUM)
    positions = g.prefix_like(
        g.constant(np.arange(max_length, dtype=np.int32)), input_ids, max_length
    )
    hidden = g.elementwise(hidden, table_rows(pos_table[:max_length], positions), g.ew.SUM)
    if cfg.use_task_id:
        task_table = g.weights.read_fp32(
            "embeddings.task_type_embeddings.weight", (cfg.task_type_vocab_size, cfg.hidden_size)
        )
        hidden = g.elementwise(hidden, g.constant(task_table[0:1]), g.ew.SUM)
    hidden = g.norm(hidden, "embeddings.LayerNorm")

    for index in range(cfg.num_hidden_layers):
        hidden = g.encoder_layer(hidden, index)

    cls_index = g.constant(np.array([0], dtype=np.int32))
    cls_token = g.gather(hidden, cls_index)
    pooled = g.network.add_activation(
        g.linear(cls_token, "pooler.dense", cfg.hidden_size, cfg.hidden_size),
        g.trt.ActivationType.TANH,
    ).get_output(0)
    return hidden, g.cast(pooled, g.trt.float32)


def _build_engine(
    cfg: ErnieConfig,
    weights: _WeightStore,
    max_length: int,
    verbose: bool,
    precision: str = "fp32",
    fp8_scales: dict[str, float] | None = None,
) -> bytes:
    """Serialize the plan. ``fp8_scales`` (fp16 only) maps a projection module name to its
    static FP8 input scale; those projections run as FP8 W8A8 (see ``quantization.py``)."""
    import tensorrt as trt

    if fp8_scales and precision != "fp16":
        raise ValueError("ERNIE FP8 quantization requires precision fp16")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    profile = builder.create_optimization_profile()
    input_ids = network.add_input("input_ids", trt.int32, (-1,))
    profile.set_shape("input_ids", (1,), (min(_OPT_SEQUENCE_LENGTH, max_length),), (max_length,))
    config.add_optimization_profile(profile)

    graph = _Graph(trt, network, weights, cfg, precision, fp8_scales)
    last_hidden, pooler_output = _build_ernie_graph(graph, input_ids, max_length)
    for output, name, shape in (
        (last_hidden, "last_hidden_state", (-1, cfg.hidden_size)),
        (pooler_output, "pooler_output", (1, cfg.hidden_size)),
    ):
        if output.dtype != trt.float32 or tuple(output.shape) != shape:
            raise RuntimeError(f"ERNIE graph produced unexpected {name} dtype or shape")
        output.name = name
        network.mark_output(output)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("ERNIE engine build failed")
    return bytes(plan)


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one self-contained ERNIE feature and embedding bundle."""
    if request.family != "ernie" or request.task not in TASKS:
        raise ValueError(f"ERNIE requires family='ernie' and task in {TASKS}")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in PRECISIONS:
        raise ValueError("ERNIE requires the trt backend and fp16 or fp32 precision")
    if request.fp32_layers:
        raise ValueError("ERNIE does not support per-layer precision overrides")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"ernie quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and precision != "fp16":
        raise ValueError(f"ernie quantization={quantization} requires precision fp16")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("ERNIE requires batch, tensor, and context parallel sizes of 1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ernie does not support dynamic_kv_cache")
    if any(
        value is not None
        for value in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise ValueError("ERNIE supports only text requests without media or speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ernie does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    cfg = _read_config(model_dir)
    max_length = (
        cfg.default_max_sequence_length
        if request.max_sequence_length is None
        else request.max_sequence_length
    )
    if type(max_length) is not int or not (2 <= max_length <= cfg.max_position_embeddings):
        raise ValueError(
            f"ERNIE max_sequence_length must be an integer in [2, {cfg.max_position_embeddings}], "
            f"got {max_length!r}"
        )

    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ValueError(f"ERNIE checkpoint lacks tokenizer.json: {tokenizer_path}")
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer_json = json.loads(
        tokenizer_bytes.decode("utf-8"), object_pairs_hook=_unique_fields
    )
    if not isinstance(tokenizer_json, dict):
        raise ValueError("ERNIE tokenizer.json must be a JSON object")
    cls_token_id, sep_token_id = _validate_tokenizer_json(tokenizer_json, cfg.vocab_size)

    fp8_scales = None
    if quantization is not None:
        reject_quantized_checkpoint(
            _load_json_object(model_dir / "config.json", "config.json"), model_dir
        )
        fp8_scales = load_activation_scales(cfg)
    with ExitStack() as stack:
        weights = _WeightStore.open(stack, model_dir)
        plan = _build_engine(
            cfg, weights, max_length, bool(request.verbose), precision, fp8_scales
        )

    writer.set_header(family="ernie", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_json(
        "runtime.json",
        {
            "hidden_size": cfg.hidden_size,
            "vocab_size": cfg.vocab_size,
            "max_sequence_length": max_length,
            "cls_token_id": cls_token_id,
            "sep_token_id": sep_token_id,
            "pad_token_id": cfg.pad_token_id,
            "use_task_id": cfg.use_task_id,
            "precision": precision,
        },
    )
