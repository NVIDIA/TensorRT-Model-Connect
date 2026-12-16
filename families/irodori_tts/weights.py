# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight loading and weight-norm folding for Irodori-TTS v5 Small and DACVAE."""

from __future__ import annotations

import math
import pickletools
import re
import struct
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import ml_dtypes
import numpy as np

from .config import (
    DacvaeCodecConfig,
    IrodoriModelConfig,
    ModernBertBackboneConfig,
    parse_dacvae_config,
    projector_hidden_dim,
    read_safetensors_header,
)
from .support import CODEC_COMMIT_SHA, CODEC_REPO_ID, CODEC_WEIGHTS_FILE

_ALLOWED_FLOAT_SAFETENSORS_DTYPES = frozenset({"F32", "F16", "BF16", "F64"})
_ALLOWED_FLOAT_NUMPY_DTYPES = frozenset({np.float16, np.float32, np.float64})
_MAX_DACVAE_PKL_BYTES = 4 * 1024 * 1024
_MAX_DACVAE_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
_MAX_DACVAE_TENSOR_BYTES = 512 * 1024 * 1024
_MAX_DACVAE_DECODED_BYTES = 2 * 1024 * 1024 * 1024
_MAX_DACVAE_ZIP_ENTRIES = 4096
_MAX_DACVAE_CD_BYTES = 4 * 1024 * 1024
_MAX_DACVAE_KEY_LEN = 512
_MAX_DACVAE_DICT_ENTRIES = 65_536
_MAX_DACVAE_PICKLE_OPS = 500_000
_MAX_DACVAE_STACK_DEPTH = 10_000
_MAX_DACVAE_MEMO_ENTRIES = 200_000
_ALLOWED_ZIP_COMPRESS_TYPES = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
_STORAGE_KEY_RE = re.compile(r"^[0-9A-Za-z_.-]+$")
_FLOAT_STORAGE_DTYPES: dict[str, np.dtype] = {
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": np.dtype(ml_dtypes.bfloat16),
    "DoubleStorage": np.dtype("<f8"),
}
_INT_STORAGE_DTYPES: dict[str, np.dtype] = {
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


def _expected_checkpoint_tensors(
    model_cfg: IrodoriModelConfig,
    backbone_cfg: ModernBertBackboneConfig,
) -> dict[str, tuple[tuple[int, ...], frozenset[str]]]:
    """Return every required checkpoint tensor's expected ``(shape, allowed_safetensors_dtypes)``."""
    specs: dict[str, tuple[tuple[int, ...], frozenset[str]]] = {}
    flt = _ALLOWED_FLOAT_SAFETENSORS_DTYPES

    def _req(name: str, shape: tuple[int, ...], dtypes: frozenset[str] = flt) -> None:
        specs[name] = (shape, dtypes)

    h = backbone_cfg.hidden_size
    inter = backbone_cfg.intermediate_size
    for prefix in ("pretrained_text_backbone.backbone", "pretrained_caption_backbone.backbone"):
        _req(f"{prefix}.embeddings.tok_embeddings.weight", (backbone_cfg.vocab_size, h))
        _req(f"{prefix}.embeddings.norm.weight", (h,))
        for layer_idx in range(backbone_cfg.num_hidden_layers):
            lp = f"{prefix}.layers.{layer_idx}"
            if layer_idx > 0:
                _req(f"{lp}.attn_norm.weight", (h,))
            _req(f"{lp}.attn.Wqkv.weight", (3 * h, h))
            _req(f"{lp}.attn.Wo.weight", (h, h))
            _req(f"{lp}.mlp_norm.weight", (h,))
            _req(f"{lp}.mlp.Wi.weight", (2 * inter, h))
            _req(f"{lp}.mlp.Wo.weight", (h, inter))
        _req(f"{prefix}.final_norm.weight", (h,))

    for proj_prefix, norm_prefix, out_dim in (
        ("text_encoder", "text_norm", model_cfg.text_dim),
        ("caption_encoder", "caption_norm", model_cfg.caption_dim),
        ("style_encoder", "style_norm", model_cfg.caption_dim),
    ):
        res_dim = projector_hidden_dim(out_dim, model_cfg.pretrained_projector_hidden_ratio)
        _req(f"{proj_prefix}.projector.weight", (out_dim, h))
        _req(f"{proj_prefix}.projector.bias", (out_dim,))
        _req(f"{proj_prefix}.residual_norm.weight", (h,))
        _req(f"{proj_prefix}.residual_up.weight", (res_dim, h))
        _req(f"{proj_prefix}.residual_up.bias", (res_dim,))
        _req(f"{proj_prefix}.residual_down.weight", (out_dim, res_dim))
        _req(f"{proj_prefix}.residual_down.bias", (out_dim,))
        _req(f"{norm_prefix}.weight", (out_dim,))

    dp = "duration_predictor"
    dh = model_cfg.duration_hidden_dim
    _req(f"{dp}.bracket_codes", (model_cfg.vocab_size_resolved,), frozenset({"I8"}))
    _req(f"{dp}.null_speaker", (model_cfg.speaker_dim,))
    _req(f"{dp}.token_input_proj.weight", (dh, model_cfg.text_dim))
    _req(f"{dp}.token_input_proj.bias", (dh,))
    for idx in range(model_cfg.duration_layers):
        bp = f"{dp}.token_blocks.{idx}"
        _req(f"{bp}.modulation.weight", (3 * dh, model_cfg.speaker_dim))
        _req(f"{bp}.modulation.bias", (3 * dh,))
        _req(f"{bp}.voice_modulation.weight", (3 * dh, model_cfg.caption_dim))
        _req(f"{bp}.style_modulation.weight", (3 * dh, model_cfg.caption_dim))
        _req(f"{bp}.norm.weight", (dh,))
        _req(f"{bp}.mlp.w1.weight", (dh, dh))
        _req(f"{bp}.mlp.w2.weight", (dh, dh))
        _req(f"{bp}.mlp.w3.weight", (dh, dh))
    for head in ("token_out", "scope_rate_out", "unit_out"):
        norm_name = "scope_rate_norm" if head == "scope_rate_out" else f"{head}_norm"
        _req(f"{dp}.{norm_name}.weight", (dh,))
        _req(f"{dp}.{head}_proj.weight", (1, dh))
        _req(f"{dp}.{head}_proj.bias", (1,))

    d = model_cfg.model_dim
    heads = model_cfg.num_heads
    hd = model_cfg.head_dim
    mlp_h = model_cfg.mlp_hidden_dim
    rank = model_cfg.adaln_rank
    _req("in_proj.weight", (d, model_cfg.latent_dim))
    _req("in_proj.bias", (d,))
    _req("cond_module.0.weight", (d, model_cfg.timestep_embed_dim))
    _req("cond_module.2.weight", (d, d))
    _req("cond_module.4.weight", (3 * d, d))
    _req("out_norm.weight", (d,))
    _req("out_proj.weight", (model_cfg.latent_dim, d))
    _req("out_proj.bias", (model_cfg.latent_dim,))
    for layer_idx in range(model_cfg.num_layers):
        bp = f"blocks.{layer_idx}"
        ap = f"{bp}.attention"
        for proj in ("wq", "wk", "wv", "wo", "gate"):
            _req(f"{ap}.{proj}.weight", (d, d))
        _req(f"{ap}.q_norm.weight", (heads, hd))
        _req(f"{ap}.k_norm.weight", (heads, hd))
        _req(f"{ap}.wk_text.weight", (d, model_cfg.text_dim))
        _req(f"{ap}.wv_text.weight", (d, model_cfg.text_dim))
        for cond in ("voice", "style"):
            _req(f"{ap}.wk_{cond}.weight", (d, model_cfg.caption_dim))
            _req(f"{ap}.wv_{cond}.weight", (d, model_cfg.caption_dim))
        for adaln in ("attention_adaln", "mlp_adaln"):
            for kind in ("shift", "scale", "gate"):
                _req(f"{bp}.{adaln}.{kind}_down.weight", (rank, d))
                _req(f"{bp}.{adaln}.{kind}_up.weight", (d, rank))
                _req(f"{bp}.{adaln}.{kind}_up.bias", (d,))
        _req(f"{bp}.mlp.w1.weight", (mlp_h, d))
        _req(f"{bp}.mlp.w2.weight", (d, mlp_h))
        _req(f"{bp}.mlp.w3.weight", (mlp_h, d))
    return specs


class CheckpointReader:
    """Lazy safetensors reader that loads only the requested prefix per engine."""

    def __init__(self, path: Path) -> None:
        from safetensors import safe_open

        self._path = path
        self._header = read_safetensors_header(path)
        self._handle = safe_open(str(path), framework="numpy", device="cpu")
        self._keys = set(self._handle.keys())

    def __enter__(self) -> CheckpointReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._handle = None

    def has(self, key: str) -> bool:
        return key in self._keys

    def tensor_meta(self, key: str) -> tuple[str, tuple[int, ...]]:
        entry = self._header.get(key)
        if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry:
            raise KeyError(f"Missing Irodori-TTS tensor: {key}")
        return str(entry["dtype"]), tuple(int(dim) for dim in entry["shape"])

    def validate_checkpoint_tensors(
        self,
        model_cfg: IrodoriModelConfig,
        backbone_cfg: ModernBertBackboneConfig,
    ) -> None:
        """Validate every required tensor's existence, dtype, and exact shape against configs."""
        for prefix in ("pretrained_text_backbone.backbone", "pretrained_caption_backbone.backbone"):
            forbidden = f"{prefix}.layers.0.attn_norm.weight"
            if forbidden in self._keys:
                raise ValueError(
                    f"Unexpected layer-0 attention norm tensor in Irodori-TTS checkpoint: {forbidden}"
                )
        specs = _expected_checkpoint_tensors(model_cfg, backbone_cfg)
        for name, (expected_shape, allowed_dtypes) in specs.items():
            if name not in self._keys:
                raise KeyError(f"Missing Irodori-TTS tensor: {name}")
            dtype, shape = self.tensor_meta(name)
            if dtype not in allowed_dtypes:
                raise ValueError(
                    f"Irodori-TTS tensor {name} has unsupported dtype {dtype!r}; "
                    f"expected one of {sorted(allowed_dtypes)}"
                )
            if shape != expected_shape:
                raise ValueError(
                    f"Irodori-TTS tensor {name} has shape {shape}; expected {expected_shape}"
                )

    def get_f32(self, key: str) -> np.ndarray:
        if key not in self._keys:
            raise KeyError(f"Missing Irodori-TTS tensor: {key}")
        dtype_name, _ = self.tensor_meta(key)
        if dtype_name not in _ALLOWED_FLOAT_SAFETENSORS_DTYPES:
            raise ValueError(f"Irodori-TTS tensor {key} has non-float dtype {dtype_name!r}")
        raw = self._handle.get_tensor(key)
        if raw.dtype.type not in _ALLOWED_FLOAT_NUMPY_DTYPES and str(raw.dtype) != "bfloat16":
            raise ValueError(f"Irodori-TTS tensor {key} has non-float numpy dtype {raw.dtype}")
        arr = np.asarray(raw, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in Irodori-TTS tensor: {key}")
        return np.ascontiguousarray(arr)

    def get_i8(self, key: str) -> np.ndarray:
        if key not in self._keys:
            raise KeyError(f"Missing Irodori-TTS tensor: {key}")
        dtype_name, _ = self.tensor_meta(key)
        if dtype_name != "I8":
            raise ValueError(f"Irodori-TTS tensor {key} must have dtype I8, got {dtype_name!r}")
        raw = self._handle.get_tensor(key)
        return np.ascontiguousarray(np.asarray(raw, dtype=np.int8))


def resolve_dacvae_weights_path(model_dir: Path) -> Path:
    """Locate local staged DACVAE ``weights.pth`` or resolve the pinned HF commit."""
    for candidate in (model_dir / CODEC_WEIGHTS_FILE, model_dir / "dacvae_weights.pth"):
        if candidate.is_file():
            return candidate
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hf_hub_download(
            CODEC_REPO_ID,
            CODEC_WEIGHTS_FILE,
            revision=CODEC_COMMIT_SHA,
            local_files_only=True,
            token=False,
        )
    except LocalEntryNotFoundError:
        path = hf_hub_download(
            CODEC_REPO_ID,
            CODEC_WEIGHTS_FILE,
            revision=CODEC_COMMIT_SHA,
            token=False,
        )
    return Path(path)


def fold_weight_norm(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
    """Fold PyTorch ``weight_norm(dim=0)`` parameters into a single FP32 kernel."""
    g = np.asarray(weight_g, dtype=np.float64)
    v = np.asarray(weight_v, dtype=np.float64)
    if g.size == 0 or v.size == 0:
        raise ValueError("Empty tensor while folding DACVAE weight_norm")
    if not np.isfinite(g).all() or not np.isfinite(v).all():
        raise ValueError("Non-finite weights while folding DACVAE weight_norm")
    axes = tuple(range(1, v.ndim))
    scale = np.max(np.abs(v), axis=axes, keepdims=True)
    if np.any(scale == 0.0) or not np.isfinite(scale).all():
        raise ValueError("Zero or non-finite channel norm while folding DACVAE weight_norm")
    v_scaled = v / scale
    norm_scaled = np.sqrt(np.sum(v_scaled * v_scaled, axis=axes, keepdims=True))
    if np.any(norm_scaled == 0.0) or not np.isfinite(norm_scaled).all():
        raise ValueError("Zero or non-finite channel norm while folding DACVAE weight_norm")
    folded = (g * (v_scaled / norm_scaled)).astype(np.float32)
    if not np.isfinite(folded).all():
        raise ValueError("Non-finite weights produced while folding DACVAE weight_norm")
    return np.ascontiguousarray(folded)


def _rebuild_tensor_array(
    storage: tuple[np.dtype, bytes, int],
    storage_offset: Any,
    size: Any,
    stride: Any,
    _requires_grad: Any,
    _backward_hooks: Any,
    *,
    remaining_decoded_bytes: int,
) -> tuple[np.ndarray, int]:
    dtype, raw, numel = storage
    if (
        isinstance(storage_offset, bool)
        or not isinstance(storage_offset, int)
        or storage_offset < 0
    ):
        raise ValueError(
            f"Invalid DACVAE tensor storage_offset type: {type(storage_offset).__name__}"
        )
    if not isinstance(size, tuple) or not isinstance(stride, tuple) or len(size) != len(stride):
        raise ValueError("Invalid DACVAE tensor size/stride metadata")
    dims: list[int] = []
    strides_elems: list[int] = []
    for dim, st in zip(size, stride, strict=True):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Invalid DACVAE tensor dimension type: {type(dim).__name__}")
        if isinstance(st, bool) or not isinstance(st, int) or st < 0:
            raise ValueError(f"Invalid DACVAE tensor stride type: {type(st).__name__}")
        dims.append(dim)
        strides_elems.append(st)
    if any(d == 0 for d in dims):
        return np.empty(tuple(dims), dtype=dtype), 0
    logical_elems = math.prod(dims)
    if logical_elems > numel:
        raise ValueError(
            f"DACVAE tensor logical size exceeds backing storage: {logical_elems} > {numel}"
        )
    decoded_bytes = logical_elems * dtype.itemsize
    if decoded_bytes > _MAX_DACVAE_TENSOR_BYTES:
        raise ValueError(
            f"DACVAE tensor decoded size {decoded_bytes} exceeds per-tensor limit "
            f"{_MAX_DACVAE_TENSOR_BYTES}"
        )
    if decoded_bytes > remaining_decoded_bytes:
        raise ValueError("DACVAE cumulative decoded tensor bytes exceed archive limit")
    max_idx = storage_offset + sum((d - 1) * s for d, s in zip(dims, strides_elems, strict=True))
    if max_idx >= numel:
        raise ValueError(
            f"DACVAE tensor slice out of storage bounds: max_idx={max_idx}, numel={numel}"
        )
    base = np.frombuffer(raw, dtype=dtype, count=numel)
    view = np.lib.stride_tricks.as_strided(
        base[storage_offset:],
        shape=tuple(dims),
        strides=tuple(s * dtype.itemsize for s in strides_elems),
    )
    return np.ascontiguousarray(view), decoded_bytes


def _validate_dict_key(key: Any) -> str:
    if isinstance(key, str):
        if len(key) > _MAX_DACVAE_KEY_LEN:
            raise ValueError(f"DACVAE dictionary key exceeds {_MAX_DACVAE_KEY_LEN} char limit")
        return key
    raise ValueError(f"Unsupported DACVAE dictionary key type: {type(key).__name__}")


def _validate_zip_eocd(stream: Any, path: Path) -> None:
    stream.seek(0, 2)
    file_size = stream.tell()
    if file_size < 22:
        raise ValueError(f"DACVAE checkpoint must be a ZIP archive: {path}")
    if file_size > _MAX_DACVAE_ARCHIVE_BYTES:
        raise ValueError("DACVAE ZIP archive exceeds maximum file size limit")
    stream.seek(file_size - 22)
    eocd = stream.read(22)
    if len(eocd) != 22 or eocd[:4] != b"PK\x05\x06":
        raise ValueError(f"DACVAE checkpoint must be a comment-free ZIP archive: {path}")
    disk, cd_disk, n_disk, n_total, cd_size, cd_off, comment_len = struct.unpack_from(
        "<HHHHIIH", eocd, 4
    )
    if comment_len != 0:
        raise ValueError("ZIP archive comments are not supported for DACVAE checkpoints")
    has_zip64 = False
    end_boundary = file_size - 22
    if file_size >= 42:
        stream.seek(file_size - 42)
        loc = stream.read(20)
        if len(loc) == 20 and loc[:4] == b"PK\x06\x07":
            has_zip64 = True
            loc_disk, z64_off, total_disks = struct.unpack_from("<IQI", loc, 4)
            expected_z64_off = file_size - 98
            if file_size < 98 or loc_disk != 0 or total_disks != 1 or z64_off != expected_z64_off:
                raise ValueError("Unsupported or malformed ZIP64 locator in DACVAE archive")
            end_boundary = expected_z64_off
            stream.seek(expected_z64_off)
            z64 = stream.read(56)
            if len(z64) != 56 or z64[:4] != b"PK\x06\x06":
                raise ValueError("Malformed ZIP64 EOCD record in DACVAE archive")
            rec_sz, _vm, _vn, z_disk, z_cd_disk, z_n_disk, z_n_total, z_cd_size, z_cd_off = (
                struct.unpack_from("<QHHIIQQQQ", z64, 4)
            )
            if rec_sz != 44:
                raise ValueError("Unsupported ZIP64 EOCD record size in DACVAE archive")
            disk, cd_disk, n_disk, n_total, cd_size, cd_off = (
                z_disk,
                z_cd_disk,
                z_n_disk,
                z_n_total,
                z_cd_size,
                z_cd_off,
            )
    if not has_zip64 and (n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF):
        raise ValueError("Truncated ZIP64 metadata in DACVAE archive")
    if disk != 0 or cd_disk != 0 or n_disk != n_total:
        raise ValueError("Multi-disk ZIP archives are not supported for DACVAE checkpoints")
    if n_total > _MAX_DACVAE_ZIP_ENTRIES:
        raise ValueError(
            f"DACVAE ZIP entry count {n_total} exceeds limit {_MAX_DACVAE_ZIP_ENTRIES}"
        )
    if cd_size > _MAX_DACVAE_CD_BYTES or cd_off + cd_size != end_boundary:
        raise ValueError("DACVAE ZIP central directory offset or size is invalid")
    stream.seek(cd_off)
    cd_bytes = stream.read(cd_size)
    if len(cd_bytes) != cd_size:
        raise ValueError("Truncated DACVAE ZIP central directory")
    pos = 0
    actual_entries = 0
    while pos < cd_size:
        if pos + 46 > cd_size or cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError("Malformed DACVAE ZIP central directory entry")
        name_len, extra_len, cmt_len = struct.unpack_from("<HHH", cd_bytes, pos + 28)
        step = 46 + name_len + extra_len + cmt_len
        if pos + step > cd_size:
            raise ValueError("Truncated DACVAE ZIP central directory entry")
        actual_entries += 1
        if actual_entries > _MAX_DACVAE_ZIP_ENTRIES:
            raise ValueError(
                f"DACVAE ZIP entry count {actual_entries} exceeds limit {_MAX_DACVAE_ZIP_ENTRIES}"
            )
        pos += step
    if actual_entries != n_total:
        raise ValueError(
            f"DACVAE ZIP central directory entry count {actual_entries} does not match EOCD {n_total}"
        )
    stream.seek(0)


def _read_zip_member_bounded(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, label: str
) -> bytes:
    if info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
        raise ValueError(
            f"Unsupported ZIP compression method {info.compress_type} for DACVAE {label}"
        )
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            step = min(65536, limit + 1 - total)
            chunk = stream.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"DACVAE {label} exceeds {limit} byte limit")
            chunks.append(chunk)
    return b"".join(chunks)


def read_torch_zip_checkpoint(path: Path) -> dict[str, Any]:
    """Read a PyTorch ZIP checkpoint without invoking pickle or torch.load."""
    with path.open("rb") as raw_file:
        _validate_zip_eocd(raw_file, path)
        return _read_torch_zip_stream(raw_file, path)


def _read_torch_zip_stream(raw_file: Any, path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(raw_file, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_DACVAE_ZIP_ENTRIES:
            raise ValueError(
                f"DACVAE ZIP entry count {len(infos)} exceeds limit {_MAX_DACVAE_ZIP_ENTRIES}"
            )
        total_declared = 0
        pkl_members: list[zipfile.ZipInfo] = []
        members_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            name = info.filename
            if name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts:
                raise ValueError(f"Unsafe ZIP member path in DACVAE archive: {name!r}")
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Symlink entry disallowed in DACVAE archive: {name!r}")
            if info.compress_type not in _ALLOWED_ZIP_COMPRESS_TYPES:
                raise ValueError(
                    f"Unsupported ZIP compression method {info.compress_type} in DACVAE archive"
                )
            total_declared += info.file_size
            if total_declared > _MAX_DACVAE_ARCHIVE_BYTES:
                raise ValueError("DACVAE ZIP archive exceeds maximum uncompressed size limit")
            if name in members_by_name:
                raise ValueError(f"Duplicate ZIP member name in DACVAE archive: {name!r}")
            members_by_name[name] = info
            if PurePosixPath(name).name == "data.pkl":
                pkl_members.append(info)

        if len(pkl_members) != 1:
            raise ValueError(f"DACVAE archive must contain exactly one data.pkl: {path}")
        pkl_info = pkl_members[0]
        if pkl_info.file_size > _MAX_DACVAE_PKL_BYTES:
            raise ValueError(f"DACVAE data.pkl exceeds {_MAX_DACVAE_PKL_BYTES} byte limit")
        root = str(PurePosixPath(pkl_info.filename).parent)
        prefix = "" if root in ("", ".") else f"{root}/"

        bo_info = members_by_name.get(f"{prefix}byteorder")
        if bo_info is not None:
            bo = _read_zip_member_bounded(zf, bo_info, 64, "byteorder").strip()
            if bo != b"little":
                raise ValueError(f"Unsupported DACVAE byteorder {bo!r}; expected little-endian")

        pkl_bytes = _read_zip_member_bounded(zf, pkl_info, _MAX_DACVAE_PKL_BYTES, "data.pkl")
        bytes_read = len(pkl_bytes)
        decoded_bytes_total = 0
        storages: dict[str, tuple[np.dtype, bytes, int]] = {}
        mark = object()
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        op_count = 0

        def _pop() -> Any:
            if not stack:
                raise ValueError("Malformed DACVAE archive: stack underflow")
            val = stack.pop()
            if val is mark:
                raise ValueError("Malformed DACVAE archive: unexpected MARK on stack")
            return val

        def _peek() -> Any:
            if not stack or stack[-1] is mark:
                raise ValueError("Malformed DACVAE archive: missing stack operand")
            return stack[-1]

        def _push(val: Any) -> None:
            if len(stack) >= _MAX_DACVAE_STACK_DEPTH:
                raise ValueError("DACVAE data.pkl exceeds maximum stack depth")
            stack.append(val)

        total_dict_entries = 0

        def _memo_set(idx: int, val: Any) -> None:
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or idx < 0
                or idx >= _MAX_DACVAE_MEMO_ENTRIES
            ):
                raise ValueError("DACVAE data.pkl memo index out of bounds")
            if idx not in memo and len(memo) >= _MAX_DACVAE_MEMO_ENTRIES:
                raise ValueError("DACVAE data.pkl exceeds maximum memo entries")
            memo[idx] = val

        def _dict_insert(target: dict[str, Any], key: Any, val: Any) -> None:
            nonlocal total_dict_entries
            vkey = _validate_dict_key(key)
            if vkey not in target:
                total_dict_entries += 1
                if total_dict_entries > _MAX_DACVAE_DICT_ENTRIES:
                    raise ValueError("DACVAE dictionary entry limit exceeded")
            target[vkey] = val

        def _pop_mark() -> list[Any]:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] is mark:
                    items = stack[idx + 1 :]
                    del stack[idx:]
                    return items
            raise ValueError("Malformed DACVAE archive: unmatched MARK")

        def _resolve_global(mod: str, name: str) -> Any:
            if mod == "collections" and name == "OrderedDict":
                return ("global", "OrderedDict")
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return ("global", "_rebuild_tensor_v2")
            if mod == "torch" and name in _FLOAT_STORAGE_DTYPES:
                return ("storage_dtype", _FLOAT_STORAGE_DTYPES[name])
            if mod == "torch" and name in _INT_STORAGE_DTYPES:
                return ("storage_dtype", _INT_STORAGE_DTYPES[name])
            raise ValueError(f"Disallowed global {mod}.{name} in DACVAE archive")

        stopped = False
        for op, arg, _ in pickletools.genops(pkl_bytes):
            op_count += 1
            if op_count > _MAX_DACVAE_PICKLE_OPS:
                raise ValueError("DACVAE data.pkl exceeds maximum opcode limit")
            name = op.name
            if name in ("PROTO", "FRAME"):
                continue
            if name == "STOP":
                stopped = True
                break
            if name == "MARK":
                _push(mark)
            elif name == "EMPTY_DICT":
                _push({})
            elif name == "EMPTY_LIST":
                _push([])
            elif name == "EMPTY_TUPLE":
                _push(())
            elif name == "TUPLE":
                _push(tuple(_pop_mark()))
            elif name == "TUPLE1":
                _push((_pop(),))
            elif name == "TUPLE2":
                b, a = _pop(), _pop()
                _push((a, b))
            elif name == "TUPLE3":
                c, b, a = _pop(), _pop(), _pop()
                _push((a, b, c))
            elif name == "APPEND":
                val = _pop()
                target = _peek()
                if not isinstance(target, list):
                    raise ValueError("Malformed APPEND target in DACVAE archive")
                target.append(val)
            elif name == "APPENDS":
                items = _pop_mark()
                target = _peek()
                if not isinstance(target, list):
                    raise ValueError("Malformed APPENDS target in DACVAE archive")
                target.extend(items)
            elif name == "SETITEM":
                val = _pop()
                key = _pop()
                target = _peek()
                if not isinstance(target, dict):
                    raise ValueError("Malformed SETITEM target in DACVAE archive")
                _dict_insert(target, key, val)
            elif name == "SETITEMS":
                items = _pop_mark()
                if len(items) % 2 != 0:
                    raise ValueError("Malformed SETITEMS in DACVAE archive")
                target = _peek()
                if not isinstance(target, dict):
                    raise ValueError("Malformed SETITEMS target in DACVAE archive")
                for i in range(0, len(items), 2):
                    _dict_insert(target, items[i], items[i + 1])
            elif name == "NEWTRUE":
                _push(True)
            elif name == "NEWFALSE":
                _push(False)
            elif name == "NONE":
                _push(None)
            elif name in (
                "BININT",
                "BININT1",
                "BININT2",
                "INT",
                "LONG1",
                "BINFLOAT",
                "SHORT_BINUNICODE",
                "BINUNICODE",
            ):
                _push(arg)
            elif name in ("BINGET", "LONG_BINGET"):
                if arg not in memo:
                    raise ValueError(f"Unknown memo index ({type(arg).__name__}) in DACVAE archive")
                _push(memo[arg])
            elif name in ("BINPUT", "LONG_BINPUT"):
                _memo_set(arg, _peek())
            elif name == "MEMOIZE":
                _memo_set(len(memo), _peek())
            elif name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise ValueError("Malformed GLOBAL opcode in DACVAE archive")
                mod, attr = arg.split(" ", 1)
                _push(_resolve_global(mod, attr))
            elif name == "STACK_GLOBAL":
                attr = _pop()
                mod = _pop()
                if not isinstance(mod, str) or not isinstance(attr, str):
                    raise ValueError("Malformed STACK_GLOBAL in DACVAE archive")
                _push(_resolve_global(mod, attr))
            elif name == "BINPERSID":
                pid = _pop()
                if (
                    not isinstance(pid, tuple)
                    or len(pid) != 5
                    or pid[0] != "storage"
                    or not isinstance(pid[1], tuple)
                    or len(pid[1]) != 2
                    or pid[1][0] != "storage_dtype"
                    or not isinstance(pid[2], str)
                    or not _STORAGE_KEY_RE.fullmatch(pid[2])
                    or isinstance(pid[4], bool)
                    or not isinstance(pid[4], int)
                    or pid[4] < 0
                ):
                    raise ValueError(
                        f"Unsupported storage descriptor in DACVAE archive: {type(pid).__name__}"
                    )
                dtype: np.dtype = pid[1][1]
                key: str = pid[2]
                numel: int = pid[4]
                if key in storages:
                    cached_dtype, _, cached_numel = storages[key]
                    if cached_dtype != dtype or cached_numel != numel:
                        raise ValueError(
                            f"Conflicting storage descriptor for key {key!r}: "
                            f"({dtype}, {numel}) vs ({cached_dtype}, {cached_numel})"
                        )
                else:
                    member_name = f"{prefix}data/{key}"
                    if member_name not in members_by_name:
                        raise ValueError(
                            f"Missing storage member {member_name!r} in DACVAE archive"
                        )
                    expected_bytes = numel * dtype.itemsize
                    remaining = _MAX_DACVAE_ARCHIVE_BYTES - bytes_read
                    if expected_bytes > remaining:
                        raise ValueError("DACVAE storage exceeds archive byte budget")
                    raw = _read_zip_member_bounded(
                        zf, members_by_name[member_name], expected_bytes, f"storage {key!r}"
                    )
                    if len(raw) != expected_bytes:
                        raise ValueError(
                            f"DACVAE storage {key!r} size mismatch: {len(raw)} vs {expected_bytes}"
                        )
                    bytes_read += len(raw)
                    storages[key] = (dtype, raw, numel)
                _push(storages[key])
            elif name == "REDUCE":
                args = _pop()
                fn = _pop()
                if fn == ("global", "OrderedDict"):
                    if args != ():
                        raise ValueError("Unsupported OrderedDict arguments in DACVAE archive")
                    _push({})
                elif fn == ("global", "_rebuild_tensor_v2"):
                    if not isinstance(args, tuple) or len(args) < 6:
                        raise ValueError("Invalid _rebuild_tensor_v2 arguments in DACVAE archive")
                    arr, tensor_bytes = _rebuild_tensor_array(
                        *args[:6],
                        remaining_decoded_bytes=_MAX_DACVAE_DECODED_BYTES - decoded_bytes_total,
                    )
                    decoded_bytes_total += tensor_bytes
                    _push(arr)
                else:
                    raise ValueError(
                        f"Disallowed REDUCE callable in DACVAE archive: {type(fn).__name__}"
                    )
            elif name == "BUILD":
                state = _pop()
                target = _peek()
                if state in ({}, (None, {})):
                    continue
                if (
                    isinstance(target, dict)
                    and isinstance(state, dict)
                    and set(state.keys()) <= {"_metadata"}
                ):
                    continue
                raise ValueError(
                    f"Unsupported BUILD state in DACVAE archive: {type(state).__name__}"
                )
            else:
                raise ValueError(f"Disallowed opcode {name!r} in DACVAE archive")

        if not stopped or len(stack) != 1 or not isinstance(stack[0], dict):
            raise ValueError(f"Unexpected DACVAE checkpoint payload in {path}")
        return stack[0]


def load_dacvae_decoder_weights(path: Path) -> tuple[DacvaeCodecConfig, dict[str, np.ndarray]]:
    """Load DACVAE decoder state dict and fold every weight-normalized convolution."""
    payload: dict[str, Any] = read_torch_zip_checkpoint(path)
    if not isinstance(payload, dict) or "state_dict" not in payload or "metadata" not in payload:
        raise ValueError(f"Unexpected DACVAE checkpoint structure: {path}")
    codec_cfg = parse_dacvae_config(payload["metadata"])
    sd = payload["state_dict"]
    if not isinstance(sd, dict):
        raise ValueError(f"DACVAE state_dict must be a mapping: {path}")

    def _np_raw(name: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        if name not in sd:
            raise KeyError(f"Missing DACVAE tensor: {name}")
        tensor = sd[name]
        if not isinstance(tensor, np.ndarray) or (
            tensor.dtype.type not in _ALLOWED_FLOAT_NUMPY_DTYPES and str(tensor.dtype) != "bfloat16"
        ):
            raise ValueError(f"DACVAE tensor {name} must be a floating-point tensor")
        if expected_shape is not None and tensor.shape != expected_shape:
            raise ValueError(
                f"DACVAE tensor {name} has shape {tensor.shape}; expected {expected_shape}"
            )
        target_dtype = np.float64 if tensor.dtype == np.float64 else np.float32
        arr = np.asarray(tensor, dtype=target_dtype)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in DACVAE tensor: {name}")
        return np.ascontiguousarray(arr)

    def _np(name: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        arr = _np_raw(name, expected_shape)
        if arr.dtype != np.float32:
            arr = np.asarray(arr, dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in DACVAE tensor after FP32 cast: {name}")
        return np.ascontiguousarray(arr)

    def _conv(
        prefix: str,
        weight_shape: tuple[int, int, int],
        bias_shape: tuple[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        has_g = f"{prefix}.weight_g" in sd
        has_v = f"{prefix}.weight_v" in sd
        has_w = f"{prefix}.weight" in sd
        if has_g != has_v:
            raise ValueError(
                f"Incomplete weight_norm tensors for DACVAE convolution {prefix}: "
                f"weight_g={has_g}, weight_v={has_v}"
            )
        if has_g and has_w:
            raise ValueError(
                f"Ambiguous DACVAE convolution weights for {prefix}: "
                "both plain weight and weight_norm tensors are present"
            )
        if has_g:
            w = fold_weight_norm(
                _np_raw(f"{prefix}.weight_g", (weight_shape[0], 1, 1)),
                _np_raw(f"{prefix}.weight_v", weight_shape),
            )
        else:
            w = _np(f"{prefix}.weight", weight_shape)
        b = _np(f"{prefix}.bias", bias_shape)
        return w, b

    weights: dict[str, np.ndarray] = {}
    weights["out_proj.weight"], weights["out_proj.bias"] = _conv(
        "quantizer.out_proj",
        (codec_cfg.latent_dim, codec_cfg.codebook_dim, 1),
        (codec_cfg.latent_dim,),
    )
    weights["model.0.weight"], weights["model.0.bias"] = _conv(
        "decoder.model.0",
        (codec_cfg.decoder_dim, codec_cfg.latent_dim, 7),
        (codec_cfg.decoder_dim,),
    )

    in_ch = codec_cfg.decoder_dim
    for stage_idx, stride in enumerate(codec_cfg.decoder_rates, start=1):
        out_ch = in_ch // 2
        sp = f"decoder.model.{stage_idx}.block"
        weights[f"stage.{stage_idx}.snake.alpha"] = _np(f"{sp}.0.alpha", (1, in_ch, 1))
        w_t, b_t = _conv(f"{sp}.1", (in_ch, out_ch, 2 * stride), (out_ch,))
        weights[f"stage.{stage_idx}.up.weight"] = w_t
        weights[f"stage.{stage_idx}.up.bias"] = b_t
        for ru_idx in (4, 5, 8):
            rp = f"{sp}.{ru_idx}.block"
            weights[f"stage.{stage_idx}.ru.{ru_idx}.snake0.alpha"] = _np(
                f"{rp}.0.alpha", (1, out_ch, 1)
            )
            w1, b1 = _conv(f"{rp}.1", (out_ch, out_ch, 7), (out_ch,))
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.weight"] = w1
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.bias"] = b1
            weights[f"stage.{stage_idx}.ru.{ru_idx}.snake2.alpha"] = _np(
                f"{rp}.2.alpha", (1, out_ch, 1)
            )
            w3, b3 = _conv(f"{rp}.3", (out_ch, out_ch, 1), (out_ch,))
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.weight"] = w3
            weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.bias"] = b3
        in_ch = out_ch

    # Unwatermarked mono output path: WatermarkEncoderBlock.forward_no_conv runs pre[0..2].
    weights["head.snake.alpha"] = _np("decoder.wm_model.encoder_block.pre.0.alpha", (1, in_ch, 1))
    w_h, b_h = _conv("decoder.wm_model.encoder_block.pre.1", (1, in_ch, 7), (1,))
    weights["head.conv.weight"] = w_h
    weights["head.conv.bias"] = b_h
    return codec_cfg, weights
