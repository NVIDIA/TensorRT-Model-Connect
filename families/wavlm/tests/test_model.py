# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit checks for the rules the WavLM graph depends on.

Each rule that is read from the checkpoint rather than stated in the config has
a control here that fails when the rule is broken. The controls matter because
each of these mistakes loads without error and still produces output.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from families.wavlm import config as config_module, graph as g, model

# The geometry of the released checkpoints, as their config.json states it.
_LARGE = {
    "model_type": "wavlm", "hidden_size": 1024, "num_hidden_layers": 24,
    "num_attention_heads": 16, "intermediate_size": 4096, "layer_norm_eps": 1e-05,
    "do_stable_layer_norm": True, "feat_extract_norm": "layer", "conv_bias": False,
    "hidden_act": "gelu", "feat_extract_activation": "gelu", "add_adapter": False,
    "conv_dim": [512] * 7, "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2], "num_conv_pos_embeddings": 128,
    "num_conv_pos_embedding_groups": 16, "num_buckets": 320, "max_bucket_distance": 800,
}
_BASE_PLUS = {**_LARGE, "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
              "intermediate_size": 3072, "do_stable_layer_norm": False,
              "feat_extract_norm": "group"}
_CTC = {"architectures": ["WavLMForCTC"], "vocab_size": 31, "pad_token_id": 28,
        "tokenizer_class": "Wav2Vec2CTCTokenizer"}
_VOCAB = {"|": 0, **{chr(ord("a") + i): i + 1 for i in range(26)}, "[UNK]": 27, "[PAD]": 28}
_ADDED = {"<s>": 29, "</s>": 30}
_TOKENIZER = {"unk_token": "[UNK]", "bos_token": "<s>", "eos_token": "</s>",
              "pad_token": "[PAD]", "word_delimiter_token": "|",
              "tokenizer_class": "Wav2Vec2CTCTokenizer"}
_PRE = {"feature_size": 1, "padding_value": 0.0, "padding_side": "right",
        "sampling_rate": 16000, "do_normalize": True}


def _write(tmp_path, cfg=None, pre=None, vocab=None, added=None, tokenizer=None):
    (tmp_path / "config.json").write_text(json.dumps(cfg or {**_LARGE, **_CTC}))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre or _PRE))
    (tmp_path / "vocab.json").write_text(json.dumps(_VOCAB if vocab is None else vocab))
    (tmp_path / "added_tokens.json").write_text(json.dumps(_ADDED if added is None else added))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(_TOKENIZER if tokenizer is None else tokenizer))
    return tmp_path


def test_load_reads_original_pytorch_weights_without_changing_tensor_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    source = torch.tensor([[0.5, 1.0, 1.5]], dtype=torch.bfloat16)
    torch.save({"lm_head.weight": source}, tmp_path / "pytorch_model.bin")

    weights, shapes = model._load(tmp_path)

    assert shapes == {"lm_head.weight": (1, 3)}
    assert weights["lm_head.weight"].dtype == np.float32
    np.testing.assert_array_equal(weights["lm_head.weight"], source.float().numpy())


def test_resolve_reads_the_large_layout_and_its_tokenizer(tmp_path):
    cfg = config_module.resolve(_write(tmp_path), {"lm_head.weight": (31, 1024)})
    assert cfg["do_stable_layer_norm"] is True
    assert cfg["feat_extract_norm"] == "layer"
    assert len(cfg["tokens"]) == 31
    assert cfg["tokens"][:2] == ["|", "a"]
    assert cfg["tokens"][28:] == ["[PAD]", "<s>", "</s>"]
    # The blank is the tokenizer's [PAD], not id 0: id 0 is the word delimiter.
    assert cfg["blank_token_id"] == 28
    assert cfg["word_delimiter_token"] == "|"
    assert cfg["do_normalize"] is True
    assert (cfg["num_buckets"], cfg["max_distance"]) == (320, 800)


def test_resolve_reads_the_base_plus_layout(tmp_path):
    pre = {**_PRE, "do_normalize": False}
    cfg = config_module.resolve(_write(tmp_path, cfg={**_BASE_PLUS, **_CTC}, pre=pre),
                                {"lm_head.weight": (31, 768)})
    assert cfg["do_stable_layer_norm"] is False
    assert cfg["feat_extract_norm"] == "group"
    # The base checkpoints were trained on unnormalised waveforms.
    assert cfg["do_normalize"] is False


def test_the_pretrained_encoder_resolves_but_is_not_a_ctc_checkpoint(tmp_path):
    pretrained = {**_LARGE, "architectures": ["WavLMModel"], "vocab_size": 32, "pad_token_id": 0}
    geometry = config_module.resolve_encoder(pretrained)
    assert geometry["num_hidden_layers"] == 24 and geometry["do_stable_layer_norm"] is True
    with pytest.raises(NotImplementedError, match="WavLMForCTC, not .*WavLMModel"):
        config_module.resolve(_write(tmp_path, cfg=pretrained), {})


@pytest.mark.parametrize("overrides, fragment", [
    ({"model_type": "wav2vec2"}, "model_type 'wavlm'"),
    ({"do_stable_layer_norm": "true"}, "boolean do_stable_layer_norm"),
    ({"feat_extract_norm": "batch"}, "feat_extract_norm"),
    ({"conv_bias": "true"}, "boolean conv_bias"),
    ({"feat_extract_activation": "relu"}, "feature activation"),
    ({"add_adapter": True}, "adapters"),
    ({"adapter_attn_dim": 16}, "adapters"),
    ({"hidden_act": "gelu_new"}, "exact GELU"),
    ({"num_conv_pos_embeddings": 127}, "even num_conv_pos_embeddings"),
    ({"num_buckets": 2}, "num_buckets"),
    ({"max_bucket_distance": 80}, "max_bucket_distance"),
    ({"architectures": ["WavLMForSequenceClassification"]}, "WavLMForCTC"),
    ({"pad_token_id": 0}, "pad_token_id"),
    ({"tokenizer_class": "Wav2Vec2PhonemeCTCTokenizer"}, "Wav2Vec2CTCTokenizer"),
])
def test_resolve_refuses_the_variants_it_does_not_build(tmp_path, overrides, fragment):
    # Each of these loads without error and produces plausible output, so the
    # refusal is the only thing standing between them and a silent wrong answer.
    tokenizer = {key: value for key, value in _TOKENIZER.items() if key != "tokenizer_class"}
    with pytest.raises(NotImplementedError, match=fragment):
        config_module.resolve(
            _write(tmp_path, cfg={**_LARGE, **_CTC, **overrides}, tokenizer=tokenizer), {})


@pytest.mark.parametrize("vocab, added, fragment", [
    ({"|": 0, "a": 1}, {}, "unnamed"),
    ({**_VOCAB, "b": 2, "c": 2}, _ADDED, "two"),
    ({**_VOCAB, "z": 31}, _ADDED, "outside"),
    ({key: value for key, value in _VOCAB.items() if key != "[PAD]"},
     {**_ADDED, "<blank>": 28}, "pad token"),
])
def test_resolve_refuses_a_vocabulary_that_does_not_match(tmp_path, vocab, added, fragment):
    with pytest.raises(NotImplementedError, match=fragment):
        config_module.resolve(_write(tmp_path, vocab=vocab, added=added), {})


def test_special_tokens_map_overrides_the_legacy_configuration(tmp_path):
    # Without added_tokens_decoder the loader lets special_tokens_map.json
    # override tokenizer_config.json, and fills what the configuration omits.
    vocab = {**{key: value for key, value in _VOCAB.items() if key != "x"}, "#": 24}
    tokenizer = {key: value for key, value in _TOKENIZER.items() if key != "word_delimiter_token"}
    _write(tmp_path, vocab=vocab, tokenizer=tokenizer)
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"word_delimiter_token": "#"}))
    assert config_module.resolve(tmp_path, {})["word_delimiter_token"] == "#"
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"pad_token": {"content": "|"}}))
    with pytest.raises(NotImplementedError, match="config.pad_token_id is 28"):
        config_module.resolve(tmp_path, {})


_DECODER = {"29": {"content": "<s>", "special": True}, "30": {"content": "</s>", "special": True}}


def test_added_tokens_decoder_replaces_the_legacy_files(tmp_path):
    # With added_tokens_decoder the loader reads neither added_tokens.json nor
    # special_tokens_map.json. Both legacy files here contradict the
    # configuration (swapped ids, another delimiter), so merging either shows.
    tokenizer = {**_TOKENIZER, "added_tokens_decoder": _DECODER}
    _write(tmp_path, added={"<s>": 30, "</s>": 29}, tokenizer=tokenizer)
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"word_delimiter_token": "a"}))
    cfg = config_module.resolve(tmp_path, {})
    assert cfg["tokens"][29:] == ["<s>", "</s>"]
    assert cfg["word_delimiter_token"] == "|"


def test_added_tokens_decoder_does_not_open_the_legacy_files(tmp_path):
    # A stale, malformed legacy file next to a decoder-layout configuration does
    # not stop the build: the loader never opens it.
    _write(tmp_path, tokenizer={**_TOKENIZER, "added_tokens_decoder": _DECODER})
    for name in ("added_tokens.json", "special_tokens_map.json", "tokenizer.json"):
        (tmp_path / name).write_text("{not json")
    assert config_module.resolve(tmp_path, {})["tokens"][29:] == ["<s>", "</s>"]


def test_tokenizer_json_replaces_legacy_added_tokens_by_id(tmp_path):
    # In the legacy layout the loader reads added_tokens.json first and then lets
    # the added_tokens of tokenizer.json replace it id by id: id 30 is <eos>.
    _write(tmp_path)
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [
        {"id": 30, "content": "<eos>", "special": True}]}))
    assert config_module.resolve(tmp_path, {})["tokens"][29:] == ["<s>", "<eos>"]


@pytest.mark.parametrize("document, fragment", [
    ({}, "added_tokens list in tokenizer.json"),
    ({"added_tokens": [{"id": "30", "content": "<eos>"}]}, "integer ids"),
    ({"added_tokens": [{"id": 31, "content": "<s>"}]}, "'<s>' to two ids"),
])
def test_resolve_refuses_a_tokenizer_json_it_would_misread(tmp_path, document, fragment):
    _write(tmp_path)
    (tmp_path / "tokenizer.json").write_text(json.dumps(document))
    with pytest.raises(NotImplementedError, match=fragment):
        config_module.resolve(tmp_path, {})


def test_the_legacy_layout_still_reports_a_malformed_legacy_file(tmp_path):
    _write(tmp_path)
    (tmp_path / "special_tokens_map.json").write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        config_module.resolve(tmp_path, {})


def test_resolve_refuses_one_added_token_under_two_ids(tmp_path):
    # Transformers decodes ids 29 and 30 both as <s>. One id per token would keep
    # <s> at 30 and leave id 29 to vocab.json's </s>, a different transcript.
    tokenizer = {**_TOKENIZER, "added_tokens_decoder": {
        "29": {"content": "<s>"}, "30": {"content": "<s>"}}}
    vocab = {**_VOCAB, "</s>": 29, "<s>": 30}
    with pytest.raises(NotImplementedError, match="'<s>' to two ids"):
        config_module.resolve(_write(tmp_path, vocab=vocab, added={}, tokenizer=tokenizer), {})


@pytest.mark.parametrize("key", ["word_delimiter_token", "pad_token"])
def test_resolve_refuses_an_explicitly_unset_special_token(tmp_path, key):
    # A null leaves the token unset in Transformers: the delimiter then stays in
    # the text and the pad token is not dropped, which the runtime does not do.
    with pytest.raises(NotImplementedError, match=f"needs a {key}"):
        config_module.resolve(_write(tmp_path, tokenizer={**_TOKENIZER, key: None}), {})


def test_resolve_takes_the_default_for_an_absent_word_delimiter(tmp_path):
    tokenizer = {key: value for key, value in _TOKENIZER.items() if key != "word_delimiter_token"}
    assert config_module.resolve(_write(tmp_path, tokenizer=tokenizer),
                                 {})["word_delimiter_token"] == "|"


@pytest.mark.parametrize("override, fragment", [
    ({"sampling_rate": 0}, "positive integer sampling_rate"),
    ({"sampling_rate": -16000}, "positive integer sampling_rate"),
    ({"sampling_rate": "16000"}, "positive integer sampling_rate"),
    ({"sampling_rate": 16000.0}, "positive integer sampling_rate"),
    ({"sampling_rate": True}, "positive integer sampling_rate"),
    ({"do_normalize": "false"}, "boolean do_normalize"),
    ({"do_normalize": 0}, "boolean do_normalize"),
])
def test_resolve_refuses_preprocessor_values_it_would_misread(tmp_path, override, fragment):
    # int() and bool() would take each of these: "false" turns normalisation on,
    # and a rate of 0 builds a bundle the runtime cannot load.
    with pytest.raises(NotImplementedError, match=fragment):
        config_module.resolve(_write(tmp_path, pre={**_PRE, **override}), {})


def test_resolve_takes_the_feature_extractor_defaults(tmp_path):
    pre = {key: value for key, value in _PRE.items() if key not in ("sampling_rate", "do_normalize")}
    cfg = config_module.resolve(_write(tmp_path, pre=pre), {})
    assert (cfg["sample_rate"], cfg["do_normalize"]) == (16000, True)


def test_resolve_reads_serialised_special_tokens(tmp_path):
    tokenizer = {**_TOKENIZER, "pad_token": {"content": "[PAD]", "lstrip": False}}
    cfg = config_module.resolve(_write(tmp_path, tokenizer=tokenizer), {})
    assert cfg["blank_token_id"] == 28


@pytest.mark.parametrize("tokenizer, vocab, fragment", [
    ({**_TOKENIZER, "do_lower_case": True}, None, "do_lower_case"),
    ({**_TOKENIZER, "clean_up_tokenization_spaces": True},
     {**{key: value for key, value in _VOCAB.items() if key != "x"}, "'": 24},
     "clean_up_tokenization_spaces"),
])
def test_resolve_refuses_decoding_rules_the_runtime_does_not_apply(tmp_path, tokenizer, vocab,
                                                                    fragment):
    # Transformers lowercases the transcript, or rewrites the space before an
    # apostrophe, only when the tokenizer asks; the runtime never does.
    with pytest.raises(NotImplementedError, match=fragment):
        config_module.resolve(_write(tmp_path, vocab=vocab, tokenizer=tokenizer), {})


def test_clean_up_is_accepted_where_it_cannot_change_the_text(tmp_path):
    # The released vocabulary has letters, '|' and special tokens only, none of
    # the characters the clean-up rewrites a space around.
    tokenizer = {**_TOKENIZER, "clean_up_tokenization_spaces": True}
    assert config_module.resolve(_write(tmp_path, tokenizer=tokenizer), {})["blank_token_id"] == 28


def test_resolve_refuses_a_head_of_the_wrong_width(tmp_path):
    with pytest.raises(NotImplementedError, match="lm_head"):
        config_module.resolve(_write(tmp_path), {"lm_head.weight": (31, 768)})


def test_relative_buckets_follow_the_reference_layout():
    cfg = {"num_buckets": 320, "max_distance": 800}
    buckets = model.relative_buckets(np.array([0, -1, 1, -79, 79, -80, 80, -799, 800, 5000,
                                               -5000]), cfg)
    # Zero and the negative offsets use the lower half, positive offsets the
    # upper half; below 80 each distance is its own bucket, from 800 on every
    # distance shares the last one.
    assert buckets.tolist() == [0, 1, 161, 79, 239, 80, 240, 159, 319, 319, 159]
    offsets = np.arange(0, 3000)
    for sign in (1, -1):
        values = model.relative_buckets(sign * offsets, cfg)
        assert np.all(np.diff(values[1:]) >= 0)


def test_position_bias_table_clamps_at_the_last_bucket():
    cfg = {"num_buckets": 320, "max_distance": 800, "num_attention_heads": 2}
    embedding = np.arange(640, dtype=np.float32).reshape(320, 2)
    table = model.position_bias_table(
        {"wavlm.encoder.layers.0.attention.rel_attn_embed.weight": embedding}, cfg)
    assert table.shape == (1601, 2)
    # Offsets -800 and +800 already sit in the last bucket of their sign, so
    # clamping a longer offset to them in the graph changes nothing.
    np.testing.assert_array_equal(table[0], embedding[159])
    np.testing.assert_array_equal(table[-1], embedding[319])
    np.testing.assert_array_equal(table[800], embedding[0])
    with pytest.raises(ValueError, match="rel_attn_embed"):
        model.position_bias_table(
            {"wavlm.encoder.layers.0.attention.rel_attn_embed.weight": embedding[:, :1]}, cfg)


def test_gate_projection_sums_the_two_groups_of_four():
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(8, 6)).astype(np.float32)
    bias = rng.normal(size=8).astype(np.float32)
    rows = rng.normal(size=(5, 6)).astype(np.float32)
    folded_weight, folded_bias = model.gate_projection(
        {"x.attention.gru_rel_pos_linear.weight": weight,
         "x.attention.gru_rel_pos_linear.bias": bias}, "x.")
    expected = (rows @ weight.T + bias).reshape(5, 2, 4).sum(-1)
    np.testing.assert_allclose(rows @ folded_weight.T + folded_bias, expected, atol=1e-5)
    # Control: pairing the outputs the other way round (even/odd) is a different gate.
    interleaved = (rows @ weight.T + bias).reshape(5, 4, 2).sum(1)
    assert np.abs(interleaved - expected).max() > 1e-2


def test_weight_normed_kernel_reproduces_the_reference_formula():
    rng = np.random.default_rng(0)
    weight_v = rng.normal(size=(8, 4, 6)).astype(np.float32)
    weight_g = rng.normal(size=(1, 1, 6)).astype(np.float32)
    kernel = g.weight_normed_kernel(weight_g, weight_v)
    assert kernel.shape == weight_v.shape

    # The kernel element by element, signs included: weight_g * weight_v divided
    # by the norm of weight_v over the output and input axes. weight_g has
    # negative taps here, so a kernel built from |weight_g| or with its sign
    # flipped fails this comparison.
    assert (weight_g < 0).any() and (weight_g > 0).any()
    norm = np.sqrt((weight_v.astype(np.float64) ** 2).sum(axis=(0, 1), keepdims=True))
    np.testing.assert_allclose(kernel, weight_g * weight_v / norm, rtol=1e-6, atol=1e-6)

    # Each kernel tap ends up with the length weight_g states for it.
    lengths = np.sqrt((kernel.astype(np.float64) ** 2).sum(axis=(0, 1)))
    assert np.abs(lengths - np.abs(weight_g).reshape(-1)).max() < 1e-5

    # Controls. Using weight_v directly, or taking the norm over the output and
    # tap axes instead, both give a kernel with the wrong tap lengths.
    raw = np.sqrt((weight_v.astype(np.float64) ** 2).sum(axis=(0, 1)))
    assert np.abs(raw - np.abs(weight_g).reshape(-1)).max() > 1e-2
    wrong_axis = weight_v * (weight_g.reshape(1, 1, -1) / np.sqrt(
        (weight_v.astype(np.float64) ** 2).sum(axis=(1, 2), keepdims=True)))
    assert np.abs(np.asarray(wrong_axis) - kernel).max() > 1e-2


def test_sample_range_is_a_real_range():
    assert config_module.MIN_SAMPLES < config_module.OPT_SAMPLES < config_module.MAX_SAMPLES
    # The profile has to cover a useful clip: 30 s at 16 kHz.
    assert config_module.MAX_SAMPLES >= 30 * 16000


def test_unsupported_precision_is_refused():
    with pytest.raises(NotImplementedError, match="fp32 or fp16, not bf16"):
        model.build_engine({}, {}, max_samples=config_module.MIN_SAMPLES, precision="bf16")


def _request(**overrides):
    fields = {
        "task": "speech_transcription", "backend": "trt", "dynamic_kv_cache": False,
        "max_batch_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1,
        "video_num_frames": None, "image_height": None, "image_width": None,
        "quantization": None, "fp32_layers": (), "mtp_seq_len": None, "max_prefill_tokens": None, "precision": "fp32",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_e2e_oracle_is_exact_unless_the_case_states_a_bound():
    from families.wavlm.tests import test_e2e

    # Only the fp16 case carries a bound; both fp32 cases keep the exact gate.
    assert test_e2e._thresholds("wavlm-libri-clean-100h-large-fp16") == {
        "max_character_error_rate": 0.01}
    assert test_e2e._thresholds("wavlm-libri-clean-100h-large") == {}
    assert test_e2e._thresholds("wavlm-libri-clean-100h-base-plus") == {}

    reference = "the queen mother gave the french the most affectionate reception"
    one_edit = {"text": reference.replace("french", "frenh"), "token_ids": [1, 2]}
    with pytest.raises(AssertionError, match="transcript mismatch"):
        test_e2e._assert_parity(one_edit, reference, [1, 2], {})
    # The tokenizer strips its transcript; a space the runtime left at an edge
    # is a mismatch, not something the gate trims away.
    with pytest.raises(AssertionError, match="transcript mismatch"):
        test_e2e._assert_parity({"text": reference + " ", "token_ids": [1, 2]}, reference,
                                [1, 2], {})
    with pytest.raises(AssertionError, match="token id mismatch"):
        test_e2e._assert_parity({"text": reference, "token_ids": [1, 3]}, reference, [1, 2], {})
    # One edit in 64 characters is 0.0156: inside a 0.02 bound, outside 0.01.
    test_e2e._assert_parity(one_edit, reference, [1, 3], {"max_character_error_rate": 0.02})
    with pytest.raises(AssertionError, match="character error"):
        test_e2e._assert_parity(one_edit, reference, [1, 2], {"max_character_error_rate": 0.01})
    with pytest.raises(AssertionError, match="empty transcript"):
        test_e2e._assert_parity({"text": "", "token_ids": []}, " ", [], {})


@pytest.mark.parametrize("overrides, error, fragment", [
    ({"task": "audio_to_class_scores"}, ValueError, "speech_transcription"),
    ({"backend": "trt_rtx"}, ValueError, "backend=trt"),
    ({"max_batch_size": 2}, NotImplementedError, "max_batch_size"),
    ({"tensor_parallel_size": 2}, NotImplementedError, "tensor parallelism"),
    ({"quantization": "fp8"}, NotImplementedError, "quantization"),
    ({"image_height": 224}, NotImplementedError, "image size"),
    ({"precision": "bf16"}, NotImplementedError, "fp32 or fp16"),
])
def test_build_refuses_what_it_does_not_build(overrides, error, fragment):
    # Every refusal happens before the checkpoint is read or a writer is touched.
    with pytest.raises(error, match=fragment):
        model.build(_request(**overrides), None)


def test_build_names_a_checkpoint_without_a_ctc_head_before_reading_weights(tmp_path):
    # microsoft/wavlm-large as released: WavLMModel, a pickle and no
    # safetensors. The refusal names the missing head, not the missing file.
    pretrained = {**_LARGE, "architectures": ["WavLMModel"], "vocab_size": 32, "pad_token_id": 0}
    model_dir = _write(tmp_path, cfg=pretrained)
    (model_dir / "pytorch_model.bin").write_bytes(b"")
    request = _request(model_dir=model_dir, max_sequence_length=None, verbose=False)
    with pytest.raises(NotImplementedError, match="builds WavLMForCTC, not .*WavLMModel"):
        model.build(request, None)
