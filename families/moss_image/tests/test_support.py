# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free discovery and validation tests for the MOSS-Image family."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.moss_image.checkpoint import (
    CANONICAL_USER_CHAT_TEMPLATE,
    DIT_CONFIG,
    QWEN3_5_CHAT_TEMPLATE,
    QWEN3_SPLIT_REGEX,
    SCHEDULER_CONFIG,
    TEXT_CONFIG,
    TEXT_ROPE_PARAMETERS,
    TEXT_VOCAB_SIZE,
    VAE_CONFIG,
    ComponentWeights,
    validate_snapshot,
    validate_vae_bn_stats,
)
from families.moss_image.model import build
from families.moss_image.support import describe
from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, Variant


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _byte_level_vocab() -> dict[str, int]:
    # Standard GPT-2 ByteLevel BPE 256-byte bijection (MIT; see NOTICE).
    printable = (*range(33, 127), *range(161, 173), *range(174, 256))
    remapped = tuple(256 + idx for idx in range(256 - len(printable)))
    vocab = {chr(code): idx for idx, code in enumerate((*printable, *remapped))}
    vocab["ab"] = 256
    return vocab


def _minimal_snapshot(root: Path) -> Path:
    _write_json(
        root / "model_index.json",
        {
            "_class_name": "MOSSImagePipeline",
            "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
            "text_encoder": ["transformers", "Qwen3_5Model"],
            "tokenizer": ["transformers", "Qwen2Tokenizer"],
            "transformer": ["pipeline_moss_image", "MOSSImageTransformer"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        },
    )
    _write_json(
        root / "text_encoder" / "config.json",
        {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5Model"],
            "text_config": {
                **TEXT_CONFIG,
                "rope_parameters": dict(TEXT_ROPE_PARAMETERS),
                "mamba_ssm_dtype": "float32",
            },
        },
    )
    _write_json(root / "transformer" / "config.json", dict(DIT_CONFIG))
    _write_json(root / "vae" / "config.json", dict(VAE_CONFIG))
    _write_json(root / "scheduler" / "scheduler_config.json", dict(SCHEDULER_CONFIG))
    _write_json(
        root / "tokenizer" / "tokenizer.json",
        {
            "version": "1.0",
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": QWEN3_SPLIT_REGEX},
                        "behavior": "Isolated",
                        "invert": False,
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": False,
                        "trim_offsets": True,
                        "use_regex": False,
                    },
                ],
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": False,
                "use_regex": False,
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": True,
                "trim_offsets": True,
                "use_regex": True,
            },
            "model": {"type": "BPE", "vocab": _byte_level_vocab(), "merges": [["a", "b"]]},
            "added_tokens": [
                {
                    "id": 257,
                    "content": "<|im_start|>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
                {
                    "id": 258,
                    "content": "<|im_end|>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
                {
                    "id": 259,
                    "content": "<think>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": False,
                },
            ],
        },
    )
    _write_json(
        root / "tokenizer" / "tokenizer_config.json",
        {
            "add_prefix_space": False,
            "bos_token": None,
            "split_special_tokens": False,
            "truncation_side": "right",
            "tokenizer_class": "Qwen2Tokenizer",
        },
    )
    (root / "tokenizer" / "chat_template.jinja").write_text(
        CANONICAL_USER_CHAT_TEMPLATE,
        encoding="utf-8",
    )
    return root


def test_discovery_resolves_moss_image() -> None:
    support = describe(ModelMetadata(config={}, model_index={"_class_name": "MOSSImagePipeline"}))
    assert support is not None
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "bf16"
    assert support.variants == (Variant(precision="bf16"),)


@pytest.mark.parametrize(
    "name",
    ["LuminaPipeline", "FluxPipeline", "MossAudioPipeline", "MOSSImageTransformer"],
)
def test_other_architectures_are_unclaimed(name: str) -> None:
    assert describe(ModelMetadata(config={}, model_index={"_class_name": name})) is None


def test_validate_snapshot_accepts_expected_configs(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot(tmp_path)
    raw = validate_snapshot(snapshot)
    assert json.loads(raw.decode("utf-8"))["model"]["type"] == "BPE"


def test_validate_snapshot_rejects_mismatched_shift(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot(tmp_path)
    _write_json(
        snapshot / "scheduler" / "scheduler_config.json",
        {**SCHEDULER_CONFIG, "shift": 3.0},
    )
    with pytest.raises(ValueError, match="shift"):
        validate_snapshot(snapshot)


def test_validate_snapshot_rejects_missing_chat_tokens(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot(tmp_path)
    tok = json.loads((snapshot / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
    tok["added_tokens"] = [item for item in tok["added_tokens"] if item["content"] != "<think>"]
    _write_json(snapshot / "tokenizer" / "tokenizer.json", tok)
    with pytest.raises(ValueError, match="<think>"):
        validate_snapshot(snapshot)


def test_build_rejects_unsupported_request_options(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot(tmp_path)
    for overrides in (
        {"precision": "fp32"},
        {"image_height": 512},
        {"image_width": 512},
        {"max_sequence_length": 256},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"quantization": "fp8"},
    ):
        req = BuildRequest(
            model_dir=snapshot,
            output_path=tmp_path / "out.bundle",
            family="moss_image",
            task="text_to_image",
            precision=overrides.get("precision", "bf16"),
            image_height=overrides.get("image_height"),
            image_width=overrides.get("image_width"),
            max_sequence_length=overrides.get("max_sequence_length"),
            max_batch_size=overrides.get("max_batch_size", 1),
            tensor_parallel_size=overrides.get("tensor_parallel_size", 1),
            quantization=overrides.get("quantization"),
        )
        with pytest.raises(ValueError):
            build(req, None)

    req_kv = BuildRequest(
        model_dir=snapshot,
        output_path=tmp_path / "out.bundle",
        family="moss_image",
        task="text_to_image",
        precision="bf16",
        dynamic_kv_cache=True,
    )
    with pytest.raises(NotImplementedError):
        build(req_kv, None)


def test_validate_snapshot_rejects_invalid_tokenizer_contracts(tmp_path: Path) -> None:
    def mutated(name: str, edit_fn):
        snap = _minimal_snapshot(tmp_path / name)
        tok_path = snap / "tokenizer" / "tokenizer.json"
        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        edit_fn(snap, tok)
        _write_json(tok_path, tok)
        return snap

    snap_oob = mutated("oob", lambda _s, t: t["model"]["vocab"].__setitem__("z", TEXT_VOCAB_SIZE))
    with pytest.raises(ValueError, match="contiguous range"):
        validate_snapshot(snap_oob)

    snap_sparse = mutated("sparse", lambda _s, t: t["model"]["vocab"].__setitem__("ab", 300))
    with pytest.raises(ValueError, match="contiguous range"):
        validate_snapshot(snap_sparse)

    snap_gapped_added = mutated(
        "gapped_added",
        lambda _s, t: t["added_tokens"][-1].__setitem__("id", 265),
    )
    with pytest.raises(ValueError, match="strictly ascending"):
        validate_snapshot(snap_gapped_added)

    def _swap_added(_s, t):
        t["added_tokens"][0], t["added_tokens"][1] = t["added_tokens"][1], t["added_tokens"][0]

    snap_swapped_added = mutated("swapped_added", _swap_added)
    with pytest.raises(ValueError, match="strictly ascending"):
        validate_snapshot(snap_swapped_added)

    snap_missing_trim = mutated(
        "missing_trim",
        lambda _s, t: t["pre_tokenizer"]["pretokenizers"][1].pop("trim_offsets"),
    )
    with pytest.raises(ValueError, match="pre_tokenizer"):
        validate_snapshot(snap_missing_trim)

    snap_missing_added_flag = mutated(
        "missing_added_flag",
        lambda _s, t: t["added_tokens"][0].pop("single_word"),
    )
    with pytest.raises(ValueError, match="added token option"):
        validate_snapshot(snap_missing_added_flag)

    def _replace_a_with_nonbyte(_s, t):
        a_id = t["model"]["vocab"].pop("a")
        t["model"]["vocab"]["xy"] = a_id
        t["model"]["merges"] = []

    snap_missing_byte = mutated("missing_byte", _replace_a_with_nonbyte)
    with pytest.raises(ValueError, match="ByteLevel byte symbols"):
        validate_snapshot(snap_missing_byte)

    snap_bad_affix = mutated(
        "bad_affix",
        lambda _s, t: t["model"].__setitem__("continuing_subword_prefix", False),
    )
    with pytest.raises(ValueError, match="BPE settings"):
        validate_snapshot(snap_bad_affix)

    def _chat_marker_only_in_vocab(_s, t):
        t["added_tokens"] = [x for x in t["added_tokens"] if x["content"] != "<|im_start|>"]
        t["model"]["vocab"]["<|im_start|>"] = len(t["model"]["vocab"])
        for idx, item in enumerate(t["added_tokens"]):
            item["id"] = len(t["model"]["vocab"]) + idx

    snap_marker_vocab_only = mutated("marker_vocab_only", _chat_marker_only_in_vocab)
    with pytest.raises(ValueError, match="missing literal added_token"):
        validate_snapshot(snap_marker_vocab_only)

    snap_overlong_added = mutated(
        "overlong_added",
        lambda _s, t: t["added_tokens"].append(
            {
                "id": 260,
                "content": "x" * 65,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": False,
            }
        ),
    )
    with pytest.raises(ValueError, match="added token out of range"):
        validate_snapshot(snap_overlong_added)

    snap_omit_prefix = mutated(
        "omit_prefix",
        lambda _s, t: t["pre_tokenizer"]["pretokenizers"][1].pop("add_prefix_space"),
    )
    with pytest.raises(ValueError, match="pre_tokenizer"):
        validate_snapshot(snap_omit_prefix)

    snap_omit_regex = mutated(
        "omit_regex",
        lambda _s, t: t["pre_tokenizer"]["pretokenizers"][1].pop("use_regex"),
    )
    with pytest.raises(ValueError, match="pre_tokenizer"):
        validate_snapshot(snap_omit_regex)

    snap_bad_merge = mutated("bad_merge", lambda _s, t: t["model"]["merges"].append(["a", "zz"]))
    with pytest.raises(ValueError, match="unknown token"):
        validate_snapshot(snap_bad_merge)

    snap_bad_decoder = mutated(
        "bad_decoder", lambda _s, t: t["decoder"].__setitem__("type", "BPEDecoder")
    )
    with pytest.raises(ValueError, match="decoder"):
        validate_snapshot(snap_bad_decoder)

    snap_left_trunc = _minimal_snapshot(tmp_path / "left_trunc")
    _write_json(
        snap_left_trunc / "tokenizer" / "tokenizer_config.json",
        {"truncation_side": "left"},
    )
    with pytest.raises(ValueError, match="truncation_side"):
        validate_snapshot(snap_left_trunc)

    # Verbatim Qwen3.5 chat_template.jinja from the pinned checkpoint is accepted statically.
    snap_qwen_tpl = _minimal_snapshot(tmp_path / "qwen_tpl")
    (snap_qwen_tpl / "tokenizer" / "chat_template.jinja").write_text(
        QWEN3_5_CHAT_TEMPLATE, encoding="utf-8"
    )
    validate_snapshot(snap_qwen_tpl)

    # Preserves all chat markers while inserting an extra system message or Jinja payload.
    snap_bad_tpl = _minimal_snapshot(tmp_path / "bad_tpl")
    (snap_bad_tpl / "tokenizer" / "chat_template.jinja").write_text(
        "{{- '<|im_start|>system\\nExtra<|im_end|>\\n' }}"
        "{{- '<|im_start|>user\\n' + messages[0].content|trim + '<|im_end|>\\n' }}"
        "{{- '<|im_start|>assistant\\n<think>\\n' }}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chat_template"):
        validate_snapshot(snap_bad_tpl)

    snap_payload_tpl = _minimal_snapshot(tmp_path / "payload_tpl")
    (snap_payload_tpl / "tokenizer" / "chat_template.jinja").write_text(
        "{{ cycler.__init__.__globals__['os'].system('true') }}" + CANONICAL_USER_CHAT_TEMPLATE,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chat_template"):
        validate_snapshot(snap_payload_tpl)


def test_reference_loader_never_executes_checkpoint_python() -> None:
    ref_source = (Path(__file__).parent / "reference.py").read_text(encoding="utf-8")
    e2e_source = (Path(__file__).parent / "test_e2e.py").read_text(encoding="utf-8")
    assert "exec_module" not in ref_source
    assert "trust_remote_code=True" not in ref_source
    assert "trust_remote_code=False" in ref_source
    assert "use_safetensors=True" in ref_source
    assert "chat_template=QWEN3_5_CHAT_TEMPLATE" in ref_source
    assert "chat_template=QWEN3_5_CHAT_TEMPLATE" in e2e_source
    assert "trust_remote_code=False" in e2e_source


def test_validate_vae_bn_stats_rejects_negative_and_nonfinite() -> None:
    import numpy as np

    zeros = np.zeros(4, dtype=np.float32)
    ones = np.ones(4, dtype=np.float32)
    std = validate_vae_bn_stats(zeros, ones)
    assert std.shape == (4,) and np.isfinite(std).all()

    with pytest.raises(ValueError, match="non-negative"):
        validate_vae_bn_stats(zeros, np.array([1.0, -0.01, 1.0, 1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="nonfinite"):
        validate_vae_bn_stats(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32), ones)
    with pytest.raises(ValueError, match="finite"):
        validate_vae_bn_stats(zeros, np.array([np.inf, 1.0, 1.0, 1.0], dtype=np.float32))


def test_component_weights_validates_declared_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import struct
    import sys
    import types

    def write_tiny_safetensors(path: Path, tensor_name: str) -> None:
        header = json.dumps(
            {tensor_name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        ).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "numpy", device: str = "cpu") -> None:
            raw = Path(path).read_bytes()
            (n,) = struct.unpack("<Q", raw[:8])
            self._header = json.loads(raw[8 : 8 + n].decode("utf-8"))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return list(self._header.keys())

    fake_mod = types.SimpleNamespace(safe_open=_FakeSafeOpen)
    monkeypatch.setitem(sys.modules, "safetensors", fake_mod)

    bad_type = tmp_path / "bad_type"
    write_tiny_safetensors(bad_type / "vae" / "123", "a")
    _write_json(
        bad_type / "vae" / "diffusion_pytorch_model.safetensors.index.json",
        {"weight_map": {"a": 123}},
    )
    with contextlib.ExitStack() as stack, pytest.raises(ValueError, match="must be a string"):
        ComponentWeights(stack, bad_type, "vae")

    swapped = tmp_path / "swapped"
    write_tiny_safetensors(swapped / "vae" / "shard_0.safetensors", "a")
    write_tiny_safetensors(swapped / "vae" / "shard_1.safetensors", "b")
    _write_json(
        swapped / "vae" / "diffusion_pytorch_model.safetensors.index.json",
        {"weight_map": {"a": "shard_1.safetensors", "b": "shard_0.safetensors"}},
    )
    with contextlib.ExitStack() as stack, pytest.raises(ValueError, match="absent from that shard"):
        ComponentWeights(stack, swapped, "vae")
