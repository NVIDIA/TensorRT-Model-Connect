# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free CPU checks of the minicpm_ocr family: identity, default task and the checkpoint contract
the builder enforces (no quantized checkpoints, the tokenizer pipeline the native runtime implements)."""

import json
from pathlib import Path

import pytest

from families.minicpm_ocr.support import describe
from families.minicpm_ocr.checkpoint_contract import SPLIT_PATTERN, require_unquantized, tokenizer_bytes
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

_CONFIG = {
    "model_type": "minicpm_ocr",
    "architectures": ["MiniCPMOcrForConditionalGeneration"],
    "text_config": {"model_type": "qwen3_5_text"},
    "vision_config": {"model_type": "minicpm_ocr_vision"},
}


def test_checkpoint_identity_selects_images_text_to_text() -> None:
    support = describe(ModelMetadata(dict(_CONFIG), {}))
    assert support is not None
    assert support.tasks == ("images_text_to_text",)
    assert support.default_task == "images_text_to_text"
    assert support.default_precision == "fp16"


def test_resolution_owns_the_checkpoint_alone() -> None:
    family, support = resolve_family(ModelMetadata(dict(_CONFIG), {}))
    assert family == "minicpm_ocr"
    assert support.default_task == "images_text_to_text"


def test_architecture_alone_identifies_the_checkpoint() -> None:
    support = describe(ModelMetadata({"architectures": ["MiniCPMOcrForConditionalGeneration"]}, {}))
    assert support is not None and support.default_task == "images_text_to_text"


def test_related_identities_are_not_claimed() -> None:
    for config in (
        {},
        {"model_type": "minicpmv4_6", "architectures": ["MiniCPMV4_6ForConditionalGeneration"]},
        {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]},
        {"model_type": "qwen3_5_text"},
        {"model_type": "minicpm_ocr_vision"},
    ):
        assert describe(ModelMetadata(config, {}, ("model.pt",))) is None


def _tokenizer(**overrides) -> dict:
    tokenizer = {
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "byte_fallback": False, "ignore_merges": False, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "vocab": {}, "merges": []},
    }
    tokenizer.update(overrides)
    return tokenizer


def _model_dir(tmp_path: Path, tokenizer: dict) -> Path:
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return tmp_path


def test_the_checkpoint_tokenizer_pipeline_is_accepted(tmp_path: Path) -> None:
    data = tokenizer_bytes(_model_dir(tmp_path, _tokenizer()))
    assert json.loads(data)["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == SPLIT_PATTERN


@pytest.mark.parametrize("override", [
    {"normalizer": None},
    {"normalizer": {"type": "NFKC"}},
    {"decoder": {"type": "Metaspace"}},
    {"model": {"type": "BPE", "byte_fallback": True, "vocab": {}, "merges": []}},
    {"model": {"type": "BPE", "ignore_merges": True, "vocab": {}, "merges": []}},
    {"model": {"type": "BPE", "continuing_subword_prefix": "##", "vocab": {}, "merges": []}},
    {"model": {"type": "BPE", "end_of_word_suffix": "</w>", "vocab": {}, "merges": []}},
    {"model": {"type": "WordPiece", "vocab": {}}},
    {"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}},
], ids=["no-normalizer", "nfkc", "metaspace-decoder", "byte-fallback", "ignore-merges", "subword-prefix",
        "word-suffix", "wordpiece", "bytelevel-regex"])
def test_other_tokenizer_pipelines_are_refused(tmp_path: Path, override: dict) -> None:
    with pytest.raises(ValueError, match="native tokenizer"):
        tokenizer_bytes(_model_dir(tmp_path, _tokenizer(**override)))


def test_a_different_split_pattern_is_refused(tmp_path: Path) -> None:
    tokenizer = _tokenizer()
    grouped_digits = SPLIT_PATTERN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
    assert grouped_digits != SPLIT_PATTERN
    tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {"Regex": grouped_digits}
    with pytest.raises(ValueError, match="native tokenizer"):
        tokenizer_bytes(_model_dir(tmp_path, tokenizer))


@pytest.mark.parametrize("config", [
    {**_CONFIG, "quantization_config": {"quant_method": "awq", "bits": 4}},
    {**_CONFIG, "text_config": {"model_type": "qwen3_5_text", "quantization_config": {"quant_method": "gptq"}}},
], ids=["awq", "gptq-text"])
def test_quantized_derivatives_are_refused(config: dict) -> None:
    with pytest.raises(ValueError, match="quantized checkpoints are not supported"):
        require_unquantized(config)


def test_the_bf16_release_is_not_refused() -> None:
    require_unquantized(_CONFIG)


def test_native_kernels_discovers_cli_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from families.minicpm_ocr import native_kernels

    prefix = tmp_path / "opt_trtmc"
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    cli = bin_dir / "trtmc"
    cli.write_text("", encoding="utf-8")
    family_lib = lib_dir / "libtrtmc_model_minicpm_ocr.so"
    bridge_lib = lib_dir / "libtrtmc_byok_tvm_ffi.so"
    family_lib.write_bytes(b"")
    bridge_lib.write_bytes(b"")

    monkeypatch.setattr(native_kernels, "cmake_prefixes", lambda: [])
    monkeypatch.setattr(native_kernels.byok, "__file__", str(tmp_path / "pkg" / "byok.py"))
    monkeypatch.setattr(native_kernels.shutil, "which", lambda _name: str(cli))
    orig_get_path = native_kernels.sysconfig.get_path
    monkeypatch.setattr(
        native_kernels.sysconfig,
        "get_path",
        lambda name, *args, **kwargs: None if name == "platlib" else orig_get_path(name, *args, **kwargs),
    )

    got_family, got_bridge = native_kernels._resolve_libraries()
    assert got_family == family_lib
    assert got_bridge == bridge_lib


def test_native_kernels_missing_exports_fall_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from families.minicpm_ocr import native_kernels

    family = tmp_path / "libtrtmc_model_minicpm_ocr.so"
    bridge = tmp_path / "libtrtmc_byok_tvm_ffi.so"
    family.write_bytes(b"")
    bridge.write_bytes(b"")

    # 1. Family DSO missing workspace query export -> unavailable (fallback, not RuntimeError).
    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(native_kernels, "_resolve_libraries", lambda: (family, bridge))
    monkeypatch.setattr(
        native_kernels.ctypes,
        "CDLL",
        lambda path, mode=None: SimpleNamespace(
            trtmc_minicpm_ocr_has_gdn_kernels=lambda: 1,
            trtmc_minicpm_ocr_initialize_gdn_kernels=lambda: None,
        )
        if Path(path) == family
        else SimpleNamespace(
            trtmc_load_byok_kernel=object(),
            TVMFFIEnvGetStream=object(),
            TVMFFIErrorSetRaisedFromCStr=object(),
        ),
    )
    assert native_kernels.gdn_kernels_available() is False

    # 2. Family DSO missing TVM-FFI kernel export -> unavailable (fallback, not RuntimeError).
    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(
        native_kernels.ctypes,
        "CDLL",
        lambda path, mode=None: SimpleNamespace(
            trtmc_minicpm_ocr_has_gdn_kernels=lambda: 1,
            trtmc_minicpm_ocr_initialize_gdn_kernels=lambda: None,
            trtmc_minicpm_ocr_gdn_workspace_bytes=object(),
        )
        if Path(path) == family
        else SimpleNamespace(
            trtmc_load_byok_kernel=object(),
            TVMFFIEnvGetStream=object(),
            TVMFFIErrorSetRaisedFromCStr=object(),
        ),
    )
    assert native_kernels.gdn_kernels_available() is False

    # 3. Bridge missing loader export -> unavailable (fallback, not RuntimeError).
    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(
        native_kernels.ctypes,
        "CDLL",
        lambda path, mode=None: SimpleNamespace(
            trtmc_minicpm_ocr_has_gdn_kernels=lambda: 1,
            trtmc_minicpm_ocr_initialize_gdn_kernels=lambda: None,
            trtmc_minicpm_ocr_gdn_workspace_bytes=object(),
            __tvm_ffi_minicpm_ocr_gdn_forward=object(),
        )
        if Path(path) == family
        else SimpleNamespace(),
    )
    assert native_kernels.gdn_kernels_available() is False
    native_kernels._libraries.cache_clear()


def test_e2e_runtime_metadata_reader_round_trip_and_staged_bridge(tmp_path: Path) -> None:
    from families.minicpm_ocr.tests import test_e2e
    from tensorrt_model_connect.bundle_writer import BundleWriter

    bundle = tmp_path / "minicpm_ocr.bundle"
    expected = {"decoder_mode": "dual_profile", "max_prefill_chunk": 512}
    writer = BundleWriter(bundle)
    writer.set_header(family="minicpm_ocr", task="images_text_to_text", backend="tensorrt")
    writer.add_json("runtime.json", expected)
    writer.finish()
    assert test_e2e._read_runtime_metadata(bundle) == expected

    backing = tmp_path / "backing"
    staged = tmp_path / "staged"
    backing.mkdir()
    staged.mkdir()
    (backing / "libtrtmc_model_minicpm_ocr.so").write_bytes(b"")
    (backing / "libtrtmc_byok_tvm_ffi.so").write_bytes(b"")
    (staged / "libtrtmc_model_minicpm_ocr.so").symlink_to(backing / "libtrtmc_model_minicpm_ocr.so")
    assert test_e2e._runtime_root_has_byok_bridge(staged) is True
    assert test_e2e._runtime_root_has_byok_bridge(tmp_path) is False


def test_dynamic_decoder_uses_explicit_native_kv_masking() -> None:
    source = (Path(__file__).resolve().parents[1] / "decoder.py").read_text(encoding="utf-8")
    assert "add_kv_cache_update" in source
    assert "key_value_lengths" not in source
    assert "CausalMaskKind" not in source
