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
    assert support.variants == (
        Variant(precision="bf16"),
        Variant(precision="bf16", quantization="fp8"),
    )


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
        {"quantization": "int8"},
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


def test_reference_loader_enforces_local_safetensors_and_no_remote_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast
    import sys
    import types

    from families.moss_image.tests import reference

    calls: list[tuple[str, Path, dict[str, object]]] = []

    class _FakeModule:
        def __init__(self, name: str) -> None:
            self.name = name
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

    def _make_loader(label: str):
        class _Loader:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                calls.append((label, Path(path), dict(kwargs)))
                return _FakeModule(label)

        return _Loader

    class _FakePipeline:
        def __init__(self, **components) -> None:
            self.components = components
            self.progress_disabled = False

        def set_progress_bar_config(self, *, disable: bool) -> None:
            self.progress_disabled = disable

    fake_torch = types.SimpleNamespace(float32="fp32", bfloat16="bf16")
    fake_transformers = types.SimpleNamespace(
        AutoModel=_make_loader("text_encoder"),
        AutoTokenizer=_make_loader("tokenizer"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        reference,
        "_build_reference_classes",
        lambda: (
            _make_loader("vae"),
            _make_loader("transformer"),
            _make_loader("scheduler"),
            _FakePipeline,
        ),
    )

    pipe = reference.load_reference_pipeline(tmp_path)
    assert pipe.progress_disabled is True

    by_label = {label: (path, kwargs) for label, path, kwargs in calls}
    assert set(by_label) == {"vae", "text_encoder", "tokenizer", "transformer", "scheduler"}
    assert by_label["vae"] == (
        tmp_path / "vae",
        {"local_files_only": True, "use_safetensors": True, "torch_dtype": "fp32"},
    )
    assert by_label["text_encoder"] == (
        tmp_path / "text_encoder",
        {
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
            "dtype": "bf16",
        },
    )
    assert by_label["tokenizer"] == (
        tmp_path / "tokenizer",
        {"local_files_only": True, "trust_remote_code": False},
    )
    assert by_label["transformer"] == (
        tmp_path / "transformer",
        {"local_files_only": True, "use_safetensors": True, "torch_dtype": "bf16"},
    )
    assert by_label["scheduler"] == (
        tmp_path / "scheduler",
        {"local_files_only": True},
    )

    # Verify AST call sites across reference.py and test_e2e.py never execute checkpoint code
    # and always pass the pinned chat template and trust_remote_code=False.
    for filename in ("reference.py", "test_e2e.py"):
        tree = ast.parse((Path(__file__).parent / filename).read_text(encoding="utf-8"))
        apply_calls = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
            assert attr != "exec_module"
            kw = {item.arg: item.value for item in node.keywords if item.arg is not None}
            if attr == "from_pretrained":
                assert isinstance(kw.get("local_files_only"), ast.Constant)
                assert kw["local_files_only"].value is True
                owner = (
                    node.func.value.id
                    if isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    else None
                )
                if owner in {"AutoModel", "AutoTokenizer"} or "trust_remote_code" in kw:
                    assert isinstance(kw.get("trust_remote_code"), ast.Constant)
                    assert kw["trust_remote_code"].value is False
            if attr == "apply_chat_template":
                apply_calls += 1
                tpl = kw.get("chat_template")
                assert isinstance(tpl, ast.Name) and tpl.id == "QWEN3_5_CHAT_TEMPLATE"
        assert apply_calls >= 1


def test_validate_tokenizer_enforces_size_limit_and_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from families.moss_image import checkpoint as ckpt

    snap_ok = _minimal_snapshot(tmp_path / "tok_exact")
    tok_path = snap_ok / "tokenizer" / "tokenizer.json"
    original_bytes = tok_path.read_bytes()
    monkeypatch.setattr(ckpt, "MAX_TOKENIZER_BYTES", len(original_bytes))
    assert ckpt.validate_tokenizer(snap_ok / "tokenizer") == original_bytes

    monkeypatch.setattr(ckpt, "MAX_TOKENIZER_BYTES", len(original_bytes) - 1)
    with pytest.raises(ValueError, match="byte limit"):
        ckpt.validate_tokenizer(snap_ok / "tokenizer")

    monkeypatch.undo()
    snap_nan = _minimal_snapshot(tmp_path / "tok_nan")
    nan_text = (snap_nan / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
    assert nan_text.rstrip().endswith("}")
    (snap_nan / "tokenizer" / "tokenizer.json").write_text(
        nan_text.rstrip()[:-1] + ', "ignored_extra": NaN}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nonstandard numeric literal"):
        ckpt.validate_tokenizer(snap_nan / "tokenizer")

    snap_inf = _minimal_snapshot(tmp_path / "cfg_inf")
    cfg_text = (snap_inf / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8")
    (snap_inf / "scheduler" / "scheduler_config.json").write_text(
        cfg_text.rstrip()[:-1] + ', "extra": Infinity}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nonstandard numeric literal"):
        validate_snapshot(snap_inf)

    snap_ovf = _minimal_snapshot(tmp_path / "tok_overflow")
    ovf_text = (snap_ovf / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
    (snap_ovf / "tokenizer" / "tokenizer.json").write_text(
        ovf_text.rstrip()[:-1] + ', "extra": 1e999}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overflows IEEE-754 double"):
        ckpt.validate_tokenizer(snap_ovf / "tokenizer")

    snap_zero = _minimal_snapshot(tmp_path / "tok_cfg_zero")
    tok_cfg = json.loads(
        (snap_zero / "tokenizer" / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    tok_cfg["add_prefix_space"] = 0
    _write_json(snap_zero / "tokenizer" / "tokenizer_config.json", tok_cfg)
    with pytest.raises(ValueError, match="add_prefix_space"):
        validate_snapshot(snap_zero)

    snap_null = _minimal_snapshot(tmp_path / "tok_cfg_null")
    tok_cfg_null = json.loads(
        (snap_null / "tokenizer" / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    tok_cfg_null["truncation_side"] = None
    _write_json(snap_null / "tokenizer" / "tokenizer_config.json", tok_cfg_null)
    with pytest.raises(ValueError, match="truncation_side"):
        validate_snapshot(snap_null)

    snap_surr = _minimal_snapshot(tmp_path / "tok_surrogate")
    surr_text = (snap_surr / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
    (snap_surr / "tokenizer" / "tokenizer.json").write_text(
        surr_text.rstrip()[:-1] + ', "extra": "\\ud800"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lone UTF-16 surrogate"):
        ckpt.validate_tokenizer(snap_surr / "tokenizer")

    snap_surr_key = _minimal_snapshot(tmp_path / "tok_surrogate_key")
    surr_key_text = (snap_surr_key / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8")
    (snap_surr_key / "tokenizer" / "tokenizer.json").write_text(
        surr_key_text.rstrip()[:-1] + ', "\\ud800": "ok"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lone UTF-16 surrogate"):
        ckpt.validate_tokenizer(snap_surr_key / "tokenizer")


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
