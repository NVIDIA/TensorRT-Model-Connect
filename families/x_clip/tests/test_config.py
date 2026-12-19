# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy

import pytest

from families.x_clip.config import MODEL_CONFIG, PROCESSOR_CONFIG, validate_config
from families.x_clip.weights import expected_header, validate_header


@pytest.mark.parametrize(("section", "key", "value"), [
    ("vision_config", "num_frames", 16),
    ("vision_config", "num_attention_heads", 12.0),
    ("text_config", "hidden_act", "gelu"),
    ("text_config", "max_position_embeddings", True),
    ("", "prompt_hidden_act", None),
])
def test_graph_config_rejects_incompatible_values(section, key, value):
    config = deepcopy(MODEL_CONFIG)
    target = config[section] if section else config
    target[key] = value
    with pytest.raises(ValueError, match=key):
        validate_config(config, PROCESSOR_CONFIG)


def test_processor_config_rejects_resize_mismatch():
    with pytest.raises(ValueError, match="resample"):
        validate_config(MODEL_CONFIG, {**PROCESSOR_CONFIG, "resample": 3})


@pytest.mark.parametrize("case", ["missing", "wrong_shape", "wrong_dtype", "extra"])
def test_header_checks_all_weights_before_loading(case):
    header = expected_header()
    validate_header(header)
    name = "vision_model.encoder.layers.11.message_attn.q_proj.weight"
    if case == "missing":
        del header[name]
    elif case == "wrong_shape":
        header[name] = ("F32", (768,))
    elif case == "wrong_dtype":
        header[name] = ("F16", (768, 768))
    else:
        name = "extra"
        header[name] = ("F32", (1,))
    with pytest.raises(ValueError, match=name):
        validate_header(header)


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_unqualified_precision_fails_before_engine_build(precision, tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.x_clip.model import TASK, build

    request = BuildRequest(tmp_path, tmp_path / "unused.bundle", "x_clip", TASK, precision)
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(request, object())


def _tokenizer_vocab():
    from families.x_clip import config as c

    symbols = list(c.byte_symbols())
    entries = symbols + [symbol + "</w>" for symbol in symbols] + ["ab", "ab</w>"]
    entries += [f"token-{i}" for i in range(c.BOS - len(entries))]
    entries.extend(["<|startoftext|>", "<|endoftext|>"])
    return dict(zip(entries, range(c.VOCAB), strict=True))


def test_vocabulary_validation_matches_the_runtime():
    from families.x_clip import config as c

    vocab = _tokenizer_vocab()
    c.validate_tokenizer_vocabulary(vocab, ["a b", "a b</w>"])
    for bad_id, diagnostic in (
        (True, "invalid vocabulary entry"),
        (c.VOCAB, "invalid vocabulary entry"),
        (vocab["b"], "repeats a vocabulary ID"),
    ):
        with pytest.raises(ValueError, match=diagnostic):
            c.validate_tokenizer_vocabulary({**vocab, "a": bad_id}, [])
    missing_symbol = vocab.copy()
    missing_symbol["other"] = missing_symbol.pop("a")
    with pytest.raises(ValueError, match="missing a ByteLevel symbol"):
        c.validate_tokenizer_vocabulary(missing_symbol, [])
    for rules, diagnostic in (
        ([["a", "b"]], "must be a string"),
        (["a  b"], "malformed merge"),
        (["b a"], "absent vocabulary token"),
        (["a b", "a b"], "repeats a merge"),
    ):
        with pytest.raises(ValueError, match=diagnostic):
            c.validate_tokenizer_vocabulary(vocab, rules)


def test_tokenizer_size_and_version_checked_before_model_load():
    from families.x_clip import config as c

    with pytest.raises(ValueError, match="invalid size"):
        c.validate_tokenizer(b" " * (c.MAX_TOKENIZER_BYTES + 1))
    with pytest.raises(ValueError, match="tokenizer.version"):
        c.validate_tokenizer(b'{"version":"2.0"}')


@pytest.mark.parametrize(("key", "value"), [
    ("do_rescale", False),
    ("do_rescale", 1),
    ("rescale_factor", 1.0),
    ("rescale_factor", None),
    ("crop_size", 192),
    ("crop_size", {"height": 224, "width": 192}),
    ("crop_size", {"height": 224, "width": 224, "shortest_edge": 224}),
])
def test_processor_rejects_unsupported_optional_transforms(key, value):
    with pytest.raises(ValueError, match=key):
        validate_config(MODEL_CONFIG, {**PROCESSOR_CONFIG, key: value})


def test_explicit_processor_defaults_are_supported():
    validate_config(MODEL_CONFIG, {
        **PROCESSOR_CONFIG, "do_rescale": True, "rescale_factor": 1 / 255,
        "crop_size": {"height": 224, "width": 224},
    })


def test_local_checkpoint_evidence_uses_the_override(tmp_path):
    from families.x_clip.tests.test_e2e import MANIFEST, _checkpoint_source

    assert _checkpoint_source(str(tmp_path)) == {"model_dir": str(tmp_path)}
    assert _checkpoint_source(None) == {
        "hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"],
    }


@pytest.mark.parametrize(("option", "invalid"), [
    ("use_regex", False), ("byte_fallback", True), ("ignore_merges", True),
])
def test_tokenizer_rejects_unsupported_options(option, invalid):
    from families.x_clip import config as c

    tokenizer = deepcopy(c._TOKENIZER_PROFILE)
    tokenizer["model"].update(vocab=_tokenizer_vocab(), merges=[])
    c.validate_tokenizer(json.dumps(tokenizer))
    target = tokenizer["pre_tokenizer"]["pretokenizers"][1] if option == "use_regex" else tokenizer["model"]
    target[option] = invalid
    with pytest.raises(ValueError, match=option):
        c.validate_tokenizer(json.dumps(tokenizer))
