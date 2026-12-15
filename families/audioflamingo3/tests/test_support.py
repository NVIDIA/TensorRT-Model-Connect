# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free CPU checks of the audioflamingo3 family: identity, default task and the checkpoint contract the
builder enforces (the tokenizer pipeline, chat template and audio processor the native runtime implements; no
quantized checkpoints)."""

import json
from pathlib import Path

import pytest

from families.audioflamingo3.checkpoint_contract import (
    CHAT_TEMPLATE,
    SPLIT_PATTERN,
    audio_settings,
    chat_template,
    require_tokenizer_config,
    require_unquantized,
    tokenizer_bytes,
)
from families.audioflamingo3.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

_CONFIG = {
    "model_type": "audioflamingo3",
    "architectures": ["AudioFlamingo3ForConditionalGeneration"],
    "audio_config": {"model_type": "audioflamingo3_encoder"},
    "text_config": {"model_type": "qwen2"},
}

# processor_config.json of the checkpoint (nvidia/music-flamingo-hf).
_PROCESSOR = {
    "audio_token": "<sound>",
    "feature_extractor": {
        "chunk_length": 30, "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128,
        "hop_length": 160, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000, "padding_side": "right",
        "padding_value": 0.0, "processor_class": "AudioFlamingo3Processor", "return_attention_mask": True,
        "sampling_rate": 16000,
    },
    "processor_class": "AudioFlamingo3Processor",
}


def test_checkpoint_identity_selects_audio_text_to_text() -> None:
    support = describe(ModelMetadata(dict(_CONFIG), {}))
    assert support is not None
    assert support.tasks == ("audio_text_to_text",)
    assert support.default_task == "audio_text_to_text"
    assert support.default_precision == "bf16"


def test_resolution_owns_the_checkpoint_alone() -> None:
    family, support = resolve_family(ModelMetadata(dict(_CONFIG), {}))
    assert family == "audioflamingo3"
    assert support.default_task == "audio_text_to_text"


def test_architecture_alone_identifies_the_checkpoint() -> None:
    support = describe(ModelMetadata({"architectures": ["AudioFlamingo3ForConditionalGeneration"]}, {}))
    assert support is not None and support.default_task == "audio_text_to_text"


def test_related_identities_are_not_claimed() -> None:
    for config in (
        {},
        {"model_type": "musicflamingo", "architectures": ["MusicFlamingoForConditionalGeneration"]},
        {"model_type": "qwen2_audio", "architectures": ["Qwen2AudioForConditionalGeneration"]},
        {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]},
        {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
        {"model_type": "audioflamingo3_encoder"},
    ):
        assert describe(ModelMetadata(config, {}, ("model.safetensors",))) is None


def _tokenizer(**overrides) -> dict:
    tokenizer = {
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                           "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "byte_fallback": False, "ignore_merges": False, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "vocab": {}, "merges": []},
    }
    tokenizer.update(overrides)
    return tokenizer


def _model_dir(tmp_path: Path, tokenizer: dict | None = None, processor: dict | None = None,
               template: str = CHAT_TEMPLATE, tokenizer_config: dict | None = None) -> Path:
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer or _tokenizer()), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps(processor or _PROCESSOR), encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")
    config = {"add_bos_token": False, "clean_up_tokenization_spaces": False, "model_max_length": 24000}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config or config), encoding="utf-8")
    return tmp_path


def test_the_checkpoint_contract_is_accepted(tmp_path: Path) -> None:
    model_dir = _model_dir(tmp_path)
    assert json.loads(tokenizer_bytes(model_dir))["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == \
        SPLIT_PATTERN
    require_tokenizer_config(model_dir)
    assert chat_template(model_dir) == CHAT_TEMPLATE
    assert audio_settings(model_dir) == {
        "sampling_rate": 16000, "n_fft": 400, "hop_length": 160, "num_mel_bins": 128, "window_samples": 480000,
        "window_frames": 3000, "max_windows": 20,
    }


@pytest.mark.parametrize("override", [
    {"normalizer": None},
    {"normalizer": {"type": "NFKC"}},
    {"decoder": {"type": "Metaspace"}},
    {"model": {"type": "BPE", "byte_fallback": True, "vocab": {}, "merges": []}},
    {"model": {"type": "BPE", "continuing_subword_prefix": "##", "vocab": {}, "merges": []}},
    {"model": {"type": "WordPiece", "vocab": {}}},
    {"pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}},
], ids=["no-normalizer", "nfkc", "metaspace-decoder", "byte-fallback", "subword-prefix", "wordpiece",
        "bytelevel-regex"])
def test_other_tokenizer_pipelines_are_refused(tmp_path: Path, override: dict) -> None:
    with pytest.raises(ValueError, match="native tokenizer"):
        tokenizer_bytes(_model_dir(tmp_path, _tokenizer(**override)))


@pytest.mark.parametrize("config", [
    {"add_bos_token": True},
    {"add_bos_token": False, "clean_up_tokenization_spaces": True},
], ids=["bos", "cleanup"])
def test_tokenizer_framing_changes_are_refused(tmp_path: Path, config: dict) -> None:
    with pytest.raises(ValueError, match="tokenizer_config.json"):
        require_tokenizer_config(_model_dir(tmp_path, tokenizer_config=config))


def test_a_post_processor_that_adds_tokens_is_refused(tmp_path: Path) -> None:
    tokenizer = _tokenizer(post_processor={"type": "TemplateProcessing", "single": [], "pair": []})
    with pytest.raises(ValueError, match="post-processor"):
        require_tokenizer_config(_model_dir(tmp_path, tokenizer))


def test_another_chat_template_is_refused(tmp_path: Path) -> None:
    template = CHAT_TEMPLATE.replace("You are a helpful assistant.", "You are a music expert.")
    with pytest.raises(ValueError, match="chat template"):
        chat_template(_model_dir(tmp_path, template=template))


@pytest.mark.parametrize("change", [
    {"sampling_rate": 24000},
    {"feature_size": 80},
    {"chunk_length": 10},
    {"dither": 1e-5},
    {"do_normalize": True},
    {"feature_extractor_type": "SeamlessM4TFeatureExtractor"},
], ids=["rate", "mel-bins", "window", "dither", "normalize", "extractor"])
def test_other_audio_front_ends_are_refused(tmp_path: Path, change: dict) -> None:
    processor = json.loads(json.dumps(_PROCESSOR))
    processor["feature_extractor"].update(change)
    with pytest.raises(ValueError, match="feature"):
        audio_settings(_model_dir(tmp_path, processor=processor))


def test_another_audio_cap_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_audio_len"):
        audio_settings(_model_dir(tmp_path, processor={**_PROCESSOR, "max_audio_len": 1200}))


@pytest.mark.parametrize("config", [
    {**_CONFIG, "quantization_config": {"quant_method": "awq", "bits": 4}},
    {**_CONFIG, "text_config": {"model_type": "qwen2", "quantization_config": {"quant_method": "gptq"}}},
], ids=["awq", "gptq-text"])
def test_quantized_derivatives_are_refused(config: dict) -> None:
    with pytest.raises(ValueError, match="quantized checkpoints are not supported"):
        require_unquantized(config)


def test_the_bf16_release_is_not_refused() -> None:
    require_unquantized(_CONFIG)

def test_a_missing_mel_count_does_not_describe_the_native_frontend(tmp_path: Path) -> None:
    processor = json.loads(json.dumps(_PROCESSOR))
    del processor["feature_extractor"]["feature_size"]
    with pytest.raises(ValueError, match="feature_size"):
        audio_settings(_model_dir(tmp_path, processor=processor))


@pytest.mark.parametrize("tokens", [
    [{"id": 1, "content": "<sound>", "normalized": True}],
    [{"id": 1, "content": ""}],
    [{"id": 1, "content": "a"}],
    [{"id": 2, "content": "<sound>"}],
    [{"id": 1, "content": "<sound>"}, {"id": 1, "content": "<other>"}],
    [{"id": 1, "content": "<sound>"}, {"id": 2, "content": "<sound>"}],
])
def test_unsupported_added_tokens_are_refused_before_build(tmp_path: Path, tokens: list[dict]) -> None:
    config = _tokenizer(added_tokens=tokens)
    config["model"]["vocab"] = {"a": 0}
    with pytest.raises(ValueError, match="added token"):
        tokenizer_bytes(_model_dir(tmp_path, config), vocab_size=3)


def test_legacy_scaled_rope_is_rejected() -> None:
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("numpy")
    pytest.importorskip("safetensors")
    from families.audioflamingo3.checkpoint import _text_config

    config = {
        "model_type": "qwen2", "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "vocab_size": 16, "max_position_embeddings": 64,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
    }
    assert _text_config(config).rope_theta == 10000.0
    assert _text_config({**config, "rope_parameters": {"rope_type": "default"}}).rope_theta == 10000.0
    with pytest.raises(ValueError, match="default RoPE"):
        _text_config({**config, "rope_parameters": []})
    with pytest.raises(ValueError, match="default RoPE"):
        _text_config({**config, "rope_scaling": {"type": "linear", "factor": 2}})
