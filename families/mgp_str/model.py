# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an MGP-STR scene-text recognition bundle."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from . import config as config_module

SUPPORTED_PRECISIONS = frozenset({"fp32", "fp16", "bf16"})

BPE_REPOSITORY = "openai-community/gpt2"
BPE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
BPE_FILES = ("vocab.json",)
PINNED_BPE_FILE_BYTES = {
    "config.json": 665,
    "vocab.json": 1042301,
    "merges.txt": 456318,
    "tokenizer.json": 1355256,
    "tokenizer_config.json": 26,
}

WP_REPOSITORY = "google-bert/bert-base-uncased"
WP_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
WP_FILES = ("vocab.txt",)
PINNED_WP_FILE_BYTES = {
    "config.json": 570,
    "vocab.txt": 231508,
    "tokenizer.json": 466062,
    "tokenizer_config.json": 48,
}

MAX_RUNTIME_JSON_BYTES = 64 * 1024
MAX_VOCAB_JSON_BYTES = 8 * 1024 * 1024
MAX_PLAN_BYTES = 4 << 30


def _read_apache_license_bytes(family_dir: Path) -> bytes:
    """Read the Apache-2.0 LICENSE from installed wheel metadata or a source checkout."""
    try:
        dist = importlib_metadata.distribution("tensorrt-model-connect")
        for entry in dist.files or ():
            parts = Path(str(entry)).parts
            if parts[-1] == "LICENSE" and (len(parts) == 1 or "licenses" in parts):
                data = entry.locate().read_bytes()
                if b"Apache License" in data:
                    return data
    except importlib_metadata.PackageNotFoundError:
        pass
    checkout_license = family_dir.parents[1] / "LICENSE"
    if checkout_license.is_file():
        return checkout_license.read_bytes()
    raise FileNotFoundError(
        "mgp_str could not locate Apache-2.0 LICENSE in wheel metadata or checkout"
    )


def _verified_local_tokenizer_dir(
    model_dir: Path, subdir: str, expected_sizes: dict[str, int]
) -> dict[str, bytes] | None:
    """Read and size-check all required tokenizer files from model_dir/subdir when present."""
    sub_path = model_dir / subdir
    if not sub_path.exists():
        return None
    root_real = model_dir.resolve()
    sub_real = sub_path.resolve()
    if not sub_real.is_dir() or root_real not in sub_real.parents:
        raise ValueError(f"mgp_str local auxiliary directory escapes model_dir: {sub_path}")
    payloads: dict[str, bytes] = {}
    for filename, expected_bytes in expected_sizes.items():
        candidate = sub_path / filename
        if not candidate.exists():
            raise FileNotFoundError(
                f"mgp_str incomplete colocated tokenizer directory missing {subdir}/{filename}"
            )
        cand_real = candidate.resolve()
        if not cand_real.is_file() or root_real not in cand_real.parents:
            raise ValueError(
                f"mgp_str local auxiliary tokenizer file escapes model_dir: {candidate}"
            )
        raw = config_module._read_bounded_bytes(
            cand_real, config_module.MAX_VOCAB_FILE_BYTES, f"{subdir}/{filename}"
        )
        if len(raw) != expected_bytes:
            raise ValueError(
                f"mgp_str {subdir}/{filename} is {len(raw)} bytes, expected pinned {expected_bytes}"
            )
        payloads[filename] = raw
    return payloads


def _resolve_aux_vocab_file(repo_id: str, revision: str, filename: str) -> Path:
    """Resolve an auxiliary subword vocabulary exclusively from its pinned HF snapshot."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        root = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=[filename],
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            f"mgp_str requires cached {repo_id}/{filename} at {revision}; "
            f"fetch it with: hf download {repo_id} {filename} --revision {revision}"
        ) from error

    candidate = root / filename
    if not candidate.is_file():
        raise FileNotFoundError(
            f"mgp_str requires cached {repo_id}/{filename} at {revision}; "
            f"fetch it with: hf download {repo_id} {filename} --revision {revision}"
        )
    return candidate


def _load_weights(model_dir: Path, cfg: config_module.MgpstrBundleConfig) -> dict[str, np.ndarray]:
    expected = config_module.expected_weight_shapes(cfg)
    safetensors_path = model_dir / "model.safetensors"
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"mgp_str safetensors checkpoint is missing: {safetensors_path}")

    weights: dict[str, np.ndarray] = {}
    with safe_open(str(safetensors_path), framework="numpy") as archive:
        names = set(archive.keys())
        missing = sorted(expected.keys() - names)
        extra = sorted(names - expected.keys())
        if missing or extra:
            raise ValueError(
                f"mgp_str checkpoint tensor mismatch: missing={missing[:8]}, extra={extra[:8]}"
            )
        total_fp32_bytes = 0
        for name, want_shape in expected.items():
            sliced = archive.get_slice(name)
            got_shape = tuple(int(dim) for dim in sliced.get_shape())
            got_dtype = sliced.get_dtype()
            if got_shape != want_shape:
                raise ValueError(
                    f"mgp_str tensor {name} shape {got_shape} does not match config {want_shape}"
                )
            if got_dtype not in {"F32", "F16", "BF16"}:
                raise ValueError(f"mgp_str tensor {name} has unsupported dtype {got_dtype!r}")
            elem_count = 1
            for dim in got_shape:
                elem_count *= dim
            total_fp32_bytes += elem_count * 4
            if total_fp32_bytes > config_module.MAX_FP32_WEIGHT_BYTES:
                raise ValueError(
                    f"mgp_str checkpoint FP32 weight bytes exceed {config_module.MAX_FP32_WEIGHT_BYTES}"
                )
        for name in expected:
            sliced = archive.get_slice(name)
            if sliced.get_dtype() == "BF16":
                import ml_dtypes  # noqa: F401

            tensor = np.asarray(archive.get_tensor(name), dtype=np.float32)
            if not np.isfinite(tensor).all():
                raise ValueError(f"mgp_str tensor {name} contains non-finite values")
            weights[name] = tensor
    return weights


def _runtime_json(cfg: config_module.MgpstrBundleConfig, precision: str) -> dict:
    pre = cfg.preprocess
    return {
        "precision": precision,
        "image_height": pre.height,
        "image_width": pre.width,
        "resample": pre.resample,
        "rescale_factor": pre.rescale_factor,
        "do_normalize": pre.do_normalize,
        "image_mean": list(pre.image_mean),
        "image_std": list(pre.image_std),
        "max_token_length": cfg.max_token_length,
        "num_character_labels": cfg.num_character_labels,
        "num_bpe_labels": cfg.num_bpe_labels,
        "num_wordpiece_labels": cfg.num_wordpiece_labels,
    }


def build(request, writer) -> None:
    """Build one MGP-STR bundle."""
    if request.task != "images_text_to_text":
        raise ValueError(f"mgp_str supports only task='images_text_to_text', got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"mgp_str supports only backend='trt', got {request.backend!r}")
    if not isinstance(request.precision, str):
        raise ValueError("mgp_str precision must be a string")
    precision = request.precision.lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"mgp_str supports precision in {sorted(SUPPORTED_PRECISIONS)}, got {request.precision!r}"
        )
    if request.quantization not in (None, "none"):
        raise NotImplementedError("mgp_str does not support quantized builds")
    if request.fp32_layers:
        raise NotImplementedError("mgp_str does not support custom fp32_layers")
    if request.max_batch_size != 1:
        raise NotImplementedError("mgp_str requires max_batch_size=1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("mgp_str requires tensor_parallel_size=1")
    if request.context_parallel_size != 1:
        raise NotImplementedError("mgp_str requires context_parallel_size=1")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mgp_str does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mgp_str does not support max_prefill_tokens")
    if request.video_num_frames is not None:
        raise NotImplementedError("mgp_str does not support video_num_frames")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("mgp_str does not support mtp_seq_len")
    if request.graph_transform is not None:
        raise NotImplementedError("mgp_str does not support graph_transform")

    model_dir = Path(request.model_dir)
    cfg = config_module.resolve_config(model_dir)

    if request.image_height is not None:
        if type(request.image_height) is not int or request.image_height != cfg.image_height:
            raise ValueError(
                f"mgp_str image_height must equal checkpoint height {cfg.image_height}"
            )
    if request.image_width is not None:
        if type(request.image_width) is not int or request.image_width != cfg.image_width:
            raise ValueError(f"mgp_str image_width must equal checkpoint width {cfg.image_width}")
    if request.max_sequence_length is not None:
        if (
            type(request.max_sequence_length) is not int
            or request.max_sequence_length != cfg.max_token_length
        ):
            raise ValueError(
                f"mgp_str max_sequence_length must equal checkpoint max_token_length {cfg.max_token_length}"
            )

    gpt2_local = _verified_local_tokenizer_dir(model_dir, "gpt2", PINNED_BPE_FILE_BYTES)
    gpt2_vocab: Path | bytes = (
        gpt2_local["vocab.json"]
        if gpt2_local is not None
        else _resolve_aux_vocab_file(BPE_REPOSITORY, BPE_REVISION, BPE_FILES[0])
    )
    bert_local = _verified_local_tokenizer_dir(model_dir, "bert", PINNED_WP_FILE_BYTES)
    bert_vocab: Path | bytes = (
        bert_local["vocab.txt"]
        if bert_local is not None
        else _resolve_aux_vocab_file(WP_REPOSITORY, WP_REVISION, WP_FILES[0])
    )
    vocabs = config_module.resolve_vocabularies(model_dir, gpt2_vocab, bert_vocab, cfg)
    if gpt2_local is not None:
        config_module.validate_bpe_tokenizer_bundle(gpt2_local, vocabs.bpe_tokens)
    if bert_local is not None:
        config_module.validate_wp_tokenizer_bundle(bert_local, vocabs.wp_tokens)

    family_dir = Path(__file__).resolve().parent
    notice_bytes = (family_dir / "NOTICE").read_bytes()
    apache_license_bytes = _read_apache_license_bytes(family_dir)
    runtime_bytes = json.dumps(
        _runtime_json(cfg, precision), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    vocab_bytes = json.dumps(
        {
            "char": list(vocabs.char_tokens),
            "bpe": list(vocabs.bpe_tokens),
            "wp": list(vocabs.wp_tokens),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    if len(runtime_bytes) > MAX_RUNTIME_JSON_BYTES:
        raise ValueError(f"mgp_str runtime.json exceeds {MAX_RUNTIME_JSON_BYTES} bytes")
    if len(vocab_bytes) > MAX_VOCAB_JSON_BYTES:
        raise ValueError(f"mgp_str vocabularies.json exceeds {MAX_VOCAB_JSON_BYTES} bytes")

    weights = _load_weights(model_dir, cfg)

    from . import graph as graph_module

    plan_buf = (
        graph_module.build_engine_buffer(
            weights, cfg, precision=precision, verbose=bool(request.verbose)
        )
        if hasattr(graph_module, "build_engine_buffer")
        else graph_module.build_engine(
            weights, cfg, precision=precision, verbose=bool(request.verbose)
        )
    )
    plan_view = memoryview(plan_buf)
    if plan_view.nbytes == 0 or plan_view.nbytes > MAX_PLAN_BYTES:
        raise ValueError(
            f"mgp_str serialized TensorRT plan size {plan_view.nbytes} is out of bounds"
        )

    bpe_prov = (
        {
            "source": "colocated_model_dir",
            "expected_upstream_repo_id": BPE_REPOSITORY,
            "expected_upstream_revision": BPE_REVISION,
            "license": "MIT",
        }
        if gpt2_local is not None
        else {
            "source": "pinned_hf_snapshot",
            "repo_id": BPE_REPOSITORY,
            "revision": BPE_REVISION,
            "license": "MIT",
        }
    )
    wp_prov = (
        {
            "source": "colocated_model_dir",
            "expected_upstream_repo_id": WP_REPOSITORY,
            "expected_upstream_revision": WP_REVISION,
            "license": "Apache-2.0",
            "license_section": "APACHE_LICENSE_2_0.txt",
        }
        if bert_local is not None
        else {
            "source": "pinned_hf_snapshot",
            "repo_id": WP_REPOSITORY,
            "revision": WP_REVISION,
            "license": "Apache-2.0",
            "license_section": "APACHE_LICENSE_2_0.txt",
        }
    )
    writer.set_header(family="mgp_str", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan_view)
    writer.add_bytes("runtime.json", runtime_bytes)
    writer.add_bytes("vocabularies.json", vocab_bytes)
    writer.add_json(
        "vocabulary_provenance.json",
        {
            "char": {
                "source": "user-supplied checkpoint vocab.json (governed by checkpoint publisher terms)"
            },
            "bpe": bpe_prov,
            "wp": wp_prov,
        },
    )
    writer.add_bytes("NOTICE", notice_bytes)
    writer.add_bytes("APACHE_LICENSE_2_0.txt", apache_license_bytes)
