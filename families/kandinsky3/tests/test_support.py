# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

from families.kandinsky3.support import describe


def test_pipeline_support(tmp_path):
    index = tmp_path / "model_index.json"
    index.write_text('{"_class_name": "Kandinsky3Pipeline"}', encoding="utf-8")
    family, support = resolve_family(load_model_metadata(tmp_path))
    assert family == "kandinsky3"
    assert support.tasks == ("text_to_image",)
    assert support.default_task == "text_to_image"
    assert support.default_precision == "fp32"

    for pipeline in ("Kandinsky3Img2ImgPipeline", "KandinskyPipeline", "KandinskyV22Pipeline"):
        index.write_text(f'{{"_class_name": "{pipeline}"}}', encoding="utf-8")
        assert describe(load_model_metadata(tmp_path)) is None


def test_model_index_rejects_discrete_decoder_and_wrong_vocabulary(tmp_path):
    import json

    import pytest

    from families.kandinsky3.model import _check_pipeline

    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Kandinsky3Pipeline",
                "text_encoder": ["transformers", "T5EncoderModel"],
                "tokenizer": ["transformers", "T5Tokenizer"],
                "unet": ["diffusers", "Kandinsky3UNet"],
                "movq": ["diffusers", "VQModel"],
                "scheduler": ["diffusers", "DDPMScheduler"],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "movq").mkdir()
    (tmp_path / "text_encoder").mkdir()
    movq_config = tmp_path / "movq/config.json"
    text_config = tmp_path / "text_encoder/config.json"
    movq_config.write_text('{"lookup_from_codebook": true}', encoding="utf-8")
    text_config.write_text('{"vocab_size": 32128}', encoding="utf-8")
    with pytest.raises(ValueError, match="continuous latents"):
        _check_pipeline(tmp_path)
    movq_config.write_text('{"lookup_from_codebook": false}', encoding="utf-8")
    text_config.write_text('{"vocab_size": 4096}', encoding="utf-8")
    with pytest.raises(ValueError, match="32128"):
        _check_pipeline(tmp_path)
    text_config.write_text('{"vocab_size": 32128}', encoding="utf-8")
    _check_pipeline(tmp_path)


def test_explicit_zero_image_size_is_rejected_before_loading(tmp_path):
    import json
    from types import SimpleNamespace

    import pytest

    from families.kandinsky3.model import build

    request = SimpleNamespace(
        backend="trt",
        task="text_to_image",
        precision="fp32",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization=None,
        fp32_layers=(),
        dynamic_kv_cache=False,
        video_num_frames=None,
        mtp_seq_len=None,
        graph_transform=None,
        max_sequence_length=128,
        image_height=0,
        image_width=None,
        model_dir=tmp_path,
    )
    (tmp_path / "model_index.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="square 512 or 1024"):
        build(request, None)


def test_bundle_tokenizer_layout_is_checked_during_build():
    import copy

    import pytest

    from families.kandinsky3.model import _validate_tokenizer_layout

    valid = {
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "always",
                    "split": True,
                },
            ],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [["<pad>", 0], ["</s>", 0], ["<unk>", 0]],
        },
        "added_tokens": [
            {"content": "</s>", "id": 1, "single_word": False},
            {"content": "[new_id_0]", "id": 3, "single_word": False},
        ],
    }
    _validate_tokenizer_layout(valid)
    bad = copy.deepcopy(valid)
    bad["normalizer"] = {"type": "Lowercase"}
    with pytest.raises(ValueError, match="tokenizer layout"):
        _validate_tokenizer_layout(bad)
    bad = copy.deepcopy(valid)
    bad["added_tokens"][1]["id"] = 4
    with pytest.raises(ValueError, match="contiguous"):
        _validate_tokenizer_layout(bad)
    for invalid in (["", 0], ["<pad>", 0], ["x", "score"], ["x", float("inf")]):
        bad = copy.deepcopy(valid)
        bad["model"]["vocab"][1] = invalid
        with pytest.raises(ValueError, match="Unigram vocabulary"):
            _validate_tokenizer_layout(bad)
    for invalid in (None, True, -1, 3, 1.5):
        bad = copy.deepcopy(valid)
        bad["model"]["unk_id"] = invalid
        with pytest.raises(ValueError, match="unknown token ID"):
            _validate_tokenizer_layout(bad)
    bad = copy.deepcopy(valid)
    bad["added_tokens"][0]["single_word"] = 1
    with pytest.raises(ValueError, match="added tokenizer entry"):
        _validate_tokenizer_layout(bad)
    bad = copy.deepcopy(valid)
    del bad["post_processor"]
    with pytest.raises(ValueError, match="append EOS"):
        _validate_tokenizer_layout(bad)
    bad = copy.deepcopy(valid)
    bad["post_processor"]["special_tokens"]["</s>"]["ids"] = [2]
    with pytest.raises(ValueError, match="append EOS"):
        _validate_tokenizer_layout(bad)


def test_scheduler_metadata_rejects_invalid_alpha_schedules():
    import pytest

    from families.kandinsky3.model import _checked_alphas

    valid = [0.5] * 1000
    assert _checked_alphas(valid) == valid
    for invalid in (
        [0.5] * 999,
        [1.0] + valid[1:],
        valid[:-1] + [0.0],
        valid[:-1] + [-0.1],
        [0.25] + valid[1:],
        [float("nan")] + valid[1:],
    ):
        with pytest.raises(ValueError, match="alpha schedule"):
            _checked_alphas(invalid)


def test_unicode_word_ranges_include_alphabetic_symbols():
    import pytest

    pytest.importorskip("regex")
    from families.kandinsky3.model import _unicode_word_ranges

    ranges = _unicode_word_ranges()
    assert any(first <= ord("Ⓐ") <= last for first, last in ranges)
    assert not any(first <= ord("!") <= last for first, last in ranges)
