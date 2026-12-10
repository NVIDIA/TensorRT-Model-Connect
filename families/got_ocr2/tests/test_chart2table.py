# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

from families.got_ocr2 import checkpoint, model
from families.got_ocr2.config import IMAGE_TOKENS, VISION, model_config


def test_chart_metadata_has_one_owner_without_legacy_architecture():
    family, support = resolve_family(ModelMetadata(config={"model_type": "pp_chart2table"}, model_index={}))
    assert family == "got_ocr2"
    assert support.tasks == ("images_text_to_text",)


def test_chart_bundle_configuration(tmp_path, monkeypatch):
    documents = {
        "config": {
            "model_type": "pp_chart2table",
            "image_seq_length": 256,
            "tie_word_embeddings": True,
            "vision_config": {**VISION, "layer_norm_eps": 1e-5},
            "text_config": {
                "hidden_size": 1024, "intermediate_size": 2816, "num_attention_heads": 16,
                "num_key_value_heads": 16, "num_hidden_layers": 24, "vocab_size": 151860,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000},
            },
        },
        "preprocessor_config": {
            "image_mode": "RGB", "do_normalize": True, "do_rescale": True, "do_resize": True,
            "resample": 3, "size": {"height": 1024, "width": 1024},
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711], "rescale_factor": 1 / 255,
        },
        "generation_config": {"pad_token_id": 151643, "eos_token_id": 151645, "max_new_tokens": 2048},
        "tokenizer": {},
    }
    for name, document in documents.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document))

    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        assert text.endswith("</img>\n\nChart to table<|im_end|><|im_start|>assistant\n")
        assert text.count("<imgpad>") == IMAGE_TOKENS
        return SimpleNamespace(ids=[1] + [151859] * IMAGE_TOKENS + [2])

    tokenizer = SimpleNamespace(
        encode=encode,
        token_to_id={"<|endoftext|>": 151643, "<|im_end|>": 151645}.get,
        get_vocab_size=lambda: 151860,
    )
    monkeypatch.setattr(model, "tokenizer_config", lambda *_, **__: None)
    monkeypatch.setattr("tokenizers.Tokenizer.from_file", lambda _: tokenizer)
    runtime = model.runtime_config(tmp_path, 4096)
    assert runtime["eos_token_ids"] == [151645]
    assert runtime["max_new_tokens"] == 2048
    assert runtime["image_processor"]["image_mean"] == documents["preprocessor_config"]["image_mean"]


def test_chart_tensor_names_cover_tied_embedding_and_each_engine():
    layout = checkpoint.tensor_names("pp_chart2table")
    assert layout[checkpoint.EMBEDDING] == "lm_head.weight"
    assert layout[checkpoint.LANGUAGE + "norm.weight"] == "model.language_model.norm.weight"
    assert layout[checkpoint.VISION_TOWER + "pos_embed"] == "model.vision_tower.pos_embed"
    assert layout[checkpoint.PROJECTOR + "conv_upsampler1.weight"] == (
        "model.multi_modal_projector.conv_upsampler1.weight"
    )
    assert len(set(layout.values())) == len(layout)


def test_chart_tokenizer_accepts_ordinary_added_tokens():
    from families.got_ocr2.config import tokenizer_config

    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 1, "content": "<|extra_0|>", "special": False},
            {"id": 2, "content": "Ã©", "special": False},
            {"id": 3, "content": "漢", "special": False},
        ],
    }
    tokenizer_config(tokenizer, 4, chart=True)


@pytest.mark.parametrize("vision", [None, {}, {"layer_norm_eps": 1e-6}])
def test_chart_requires_explicit_compatible_vision_epsilon(vision):
    cfg = {"model_type": "pp_chart2table", "tie_word_embeddings": True}
    if vision is not None:
        cfg["vision_config"] = vision
    with pytest.raises(ValueError, match="layer_norm_eps"):
        model_config(cfg)


def test_chart_uses_configured_block_epsilon():
    cfg = {"model_type": "pp_chart2table", "tie_word_embeddings": True, "vision_config": {"layer_norm_eps": 1e-5}}
    assert model_config(cfg)["vision_epsilon"] == 1e-5



@pytest.mark.parametrize("options", [{}, {"tie_word_embeddings": False}])
def test_chart_requires_explicitly_tied_embeddings(options):
    cfg = {"model_type": "pp_chart2table", "vision_config": {"layer_norm_eps": 1e-5}, **options}
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        model_config(cfg)


def test_chart_requires_rgb_when_conversion_is_declared():
    from families.got_ocr2.config import processor_config

    config = {
        "image_mode": "RGB", "do_convert_rgb": False, "do_normalize": True, "do_rescale": True,
        "do_resize": True, "resample": 3, "size": {"height": 1024, "width": 1024},
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "rescale_factor": 1 / 255,
    }
    with pytest.raises(ValueError, match="do_convert_rgb"):
        processor_config(config, chart=True)


def test_chart_checkpoint_validates_storage_and_maps_the_tied_embedding(tmp_path, monkeypatch):
    import numpy as np
    from safetensors.numpy import save, save_file

    monkeypatch.setattr(checkpoint, "expected_shapes", lambda: {checkpoint.EMBEDDING: (1, 2)})
    target = tmp_path / "model.safetensors"
    weights = np.array([[1.25, -2]], dtype=np.float32)
    save_file({"lm_head.weight": weights}, target)
    checkpoint.validate_checkpoint(target, "pp_chart2table")
    tensors = checkpoint.load_weights(target, (checkpoint.LANGUAGE,), "pp_chart2table")
    assert set(tensors) == {checkpoint.EMBEDDING}
    np.testing.assert_array_equal(tensors[checkpoint.EMBEDDING], weights)
    for invalid in ({checkpoint.EMBEDDING: weights}, {"lm_head.weight": weights, "extra": weights}):
        save_file(invalid, target)
        with pytest.raises(ValueError, match="inventory"):
            checkpoint.validate_checkpoint(target, "pp_chart2table")
    # Safetensors' NumPy serializer cannot create BF16. Re-label a same-width
    # array's header while leaving the byte offsets intact.
    bf16 = save({"lm_head.weight": np.zeros((1, 2), dtype=np.float16)}).replace(b'"F16"', b'"BF16"', 1)
    header_size = int.from_bytes(bf16[:8], "little")
    target.write_bytes((header_size + 1).to_bytes(8, "little") + bf16[8:])
    with pytest.raises(ValueError, match="storage type"):
        checkpoint.validate_checkpoint(target, "pp_chart2table")


def test_chart_bytelevel_reference_decodes_ordinary_added_tokens():
    from tokenizers import AddedToken, Tokenizer, decoders, models

    tokenizer = Tokenizer(models.BPE({"a": 0}, []))
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_tokens([AddedToken(token) for token in ("<|extra_0|>", "Ã©", "漢")])
    assert tokenizer.decode([0, 1, 2, 3], skip_special_tokens=True) == "a<|extra_0|>é漢"



@pytest.mark.parametrize("chart,special", [(False, False), (True, 1), (True, None), (True, "true")])
def test_chart_tokenizer_rejects_flags_outside_the_variant_contract(chart, special):
    from families.got_ocr2.config import tokenizer_config

    document = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 1, "content": "<|extra_0|>", "special": special}],
    }
    with pytest.raises(ValueError, match="added token"):
        tokenizer_config(document, 2, chart=chart)
