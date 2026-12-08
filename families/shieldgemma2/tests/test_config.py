# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from families.shieldgemma2 import model as model_module
from families.shieldgemma2.checkpoint import (
    CheckpointWeights,
    expected_weight_shapes,
    extract_binary_head_f32,
    extract_policy_embeddings_f32,
)
from families.shieldgemma2.config import load_config
from families.shieldgemma2.prompt import encode_policies
from tensorrt_model_connect import BuildRequest


def _tiny_files():
    config = {
        "model_type": "shieldgemma2",
        "architectures": ["ShieldGemma2ForImageClassification"],
        "boi_token_index": 5,
        "eoi_token_index": 6,
        "image_token_index": 7,
        "mm_tokens_per_image": 4,
        "yes_token_index": 8,
        "no_token_index": 9,
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 16,
            "patch_size": 4,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "vision_use_head": False,
        },
        "text_config": {
            "model_type": "gemma3_text",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "hidden_activation": "gelu_pytorch_tanh",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "query_pre_attn_scalar": 8,
            "sliding_window": 16,
            "sliding_window_pattern": 2,
            "rope_theta": 1000000,
            "rope_local_base_freq": 10000,
            "rope_scaling": {"rope_type": "linear", "factor": 8.0},
            "attention_bias": False,
            "attn_logit_softcapping": None,
            "final_logit_softcapping": None,
        },
    }
    processor = {
        "image_seq_length": 4,
        "policy_definitions": {
            "dangerous": "no danger",
            "violence": "no harm",
        },
    }
    preprocessor = {
        "image_processor_type": "Gemma3ImageProcessor",
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_pan_and_scan": None,
        "resample": 2,
        "rescale_factor": 1 / 255,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "size": {"height": 16, "width": 16},
    }
    special = {
        "bos_token": {"content": "<bos>"},
        "boi_token": "<start_of_image>",
        "eoi_token": "<end_of_image>",
        "image_token": "<image_soft_token>",
    }
    chat = {
        "chat_template": (
            "{{ bos_token }} "
            "{%- for message in messages -%}"
            "{%- for item in message['content'] -%}"
            "{%- if item['type'] == 'image' -%}<start_of_image> "
            "{%- elif item['type'] == 'text' -%}{{ item['text'] }}{%- endif -%}"
            "{%- endfor -%}"
            "{%- endfor -%}"
        )
    }
    return config, processor, preprocessor, special, chat


def _write_tiny_checkpoint(root: Path, *, with_weights: bool = False):
    config, processor, preprocessor, special, chat = _tiny_files()
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    (root / "preprocessor_config.json").write_text(json.dumps(preprocessor), encoding="utf-8")
    (root / "special_tokens_map.json").write_text(json.dumps(special), encoding="utf-8")
    (root / "chat_template.json").write_text(json.dumps(chat), encoding="utf-8")

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "policy": 4,
        "<start_of_image>": 5,
        "<end_of_image>": 6,
        "<image_soft_token>": 7,
        "Yes": 8,
        "No": 9,
        "no": 10,
        "danger": 11,
        "harm": 12,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(["<bos>", "<start_of_image>", "<end_of_image>", "<image_soft_token>"])
    tok.post_processor = TemplateProcessing(
        single="<bos> $A",
        special_tokens=[("<bos>", 2)],
    )
    tok.save(str(root / "tokenizer.json"))

    if with_weights:
        cfg = load_config(root)
        rng = np.random.default_rng(0)
        tensors = {
            name: rng.normal(0.0, 0.05, size=shape).astype(np.float32)
            for name, shape in expected_weight_shapes(cfg).items()
        }
        save_file(tensors, str(root / "model.safetensors"))
    return config, processor, preprocessor, special, chat


def test_tiny_config_prompt_and_checkpoint_roundtrip(tmp_path):
    _write_tiny_checkpoint(tmp_path, with_weights=True)
    cfg = load_config(tmp_path)
    assert cfg.text.layer_types == ("sliding_attention", "full_attention")
    assert cfg.projector_tokens_per_side == 2
    assert cfg.projector_kernel_size == 2

    policies = encode_policies(tmp_path, cfg)
    assert [p.name for p in policies] == ["dangerous", "violence"]
    for p in policies:
        assert p.image_count == 4
        assert p.input_ids[p.image_start : p.image_start + 4] == (7, 7, 7, 7)

    weights = CheckpointWeights(tmp_path, cfg)
    embs, descs = extract_policy_embeddings_f32(weights, cfg, policies, "fp32")
    assert embs.shape == (sum(len(p.text_token_ids) for p in policies), 16)
    assert len(descs) == 2
    head = extract_binary_head_f32(weights, cfg)
    assert head.shape == (2, 16)


def test_chat_template_trim_blocks_and_bf16_f32_embed_rounding(tmp_path):
    from families.shieldgemma2.checkpoint import bf16_u16_to_f32, f32_to_bf16_u16
    from families.shieldgemma2.prompt import render_policy_prompt

    _write_tiny_checkpoint(tmp_path, with_weights=True)
    # Non-dash block tags with loopcontrols (% break %) must trim block newlines like Transformers.
    tpl = (
        "{{ bos_token }}\n"
        "{% for message in messages %}\n"
        "{% for item in message['content'] %}\n"
        "{% if item['type'] == 'image' %}\n"
        "<start_of_image>\n"
        "{% elif item['type'] == 'text' %}\n"
        "{{ item['text'] }}\n"
        "{% break %}\n"
        "{% endif %}\n"
        "{% endfor %}\n"
        "{% endfor %}\n"
    )
    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": tpl}), encoding="utf-8")
    cfg = load_config(tmp_path)
    rendered = render_policy_prompt(cfg, "no danger")
    assert rendered == (
        "<bos>\n\n\n<start_of_image>"
        + "<image_soft_token>" * 4
        + "<end_of_image>\n\n\nno danger\n"
    )

    # F32 checkpoint with non-BF16-exact embedding values must round weights to BF16 before scaling.
    # Use hidden_size=9 (exact BF16 scale 3.0) with 1.00390625:
    # pre-rounded BF16(1.00390625) * 3.0 == 1.0 * 3.0 == 3.0, whereas late-only rounding gives
    # BF16(1.00390625 * 3.0) == BF16(3.01171875) == 3.015625 != 3.0.
    raw_cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    raw_cfg["text_config"]["hidden_size"] = 9
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    cfg_scale3 = load_config(tmp_path)
    shapes = expected_weight_shapes(cfg_scale3)
    tensors = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    tensors["model.language_model.model.embed_tokens.weight"][:] = np.float32(1.00390625)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weights = CheckpointWeights(tmp_path, cfg_scale3)
    policies = encode_policies(tmp_path, cfg_scale3)
    embs, _ = extract_policy_embeddings_f32(weights, cfg_scale3, policies, "bf16")
    expected_val = float(
        bf16_u16_to_f32(f32_to_bf16_u16(np.asarray([1.00390625], dtype=np.float32)))[0] * np.float32(3.0)
    )
    assert float(embs[0, 0]) == expected_val == 3.0

    # Embedding values that overflow after embed_scale multiplication must fail with policy name.
    tensors["model.language_model.model.embed_tokens.weight"][:] = np.float32(2e38)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    weights_ovf = CheckpointWeights(tmp_path, cfg_scale3)
    with pytest.raises(ValueError, match="dangerous.*nonfinite"):
        extract_policy_embeddings_f32(weights_ovf, cfg_scale3, policies, "bf16")


@pytest.mark.parametrize(
    ("filename", "mutate"),
    [
        ("config.json", lambda d: d.__setitem__("mm_tokens_per_image", 3)),
        ("config.json", lambda d: d.__setitem__("mm_tokens_per_image", True)),
        ("config.json", lambda d: d.__setitem__("yes_token_index", 9)),
        ("config.json", lambda d: d.__setitem__("yes_token_index", 32)),
        ("config.json", lambda d: d["text_config"].__setitem__("head_dim", 7)),
        ("config.json", lambda d: d["text_config"].__setitem__("sliding_window", 1 << 31)),
        ("config.json", lambda d: d["text_config"].__setitem__("hidden_size", 1 << 31)),
        ("config.json", lambda d: d["text_config"].__setitem__("rms_norm_eps", 1e-50)),
        ("config.json", lambda d: d["text_config"].__setitem__("rms_norm_eps", 1e39)),
        ("config.json", lambda d: d["text_config"].__setitem__("query_pre_attn_scalar", 1e-50)),
        ("config.json", lambda d: d["text_config"].__setitem__("attn_logit_softcapping", 1e-50)),
        ("config.json", lambda d: d["text_config"].__setitem__("final_logit_softcapping", 1e39)),
        ("config.json", lambda d: d["text_config"].__setitem__("rope_theta", 10**400)),
        ("config.json", lambda d: d["text_config"].__setitem__("rope_scaling", {"rope_type": "yarn", "factor": 2.0})),
        (
            "config.json",
            lambda d: d["text_config"].__setitem__(
                "rope_parameters", {"sliding_attention": {"rope_type": "linear", "factor": 2.0}}
            ),
        ),
        (
            "config.json",
            lambda d: d["text_config"].__setitem__(
                "rope_parameters", {"unknown_layer": {"rope_type": "default", "rope_theta": 100.0}}
            ),
        ),
        ("config.json", lambda d: d["vision_config"].__setitem__("vision_use_head", True)),
        ("config.json", lambda d: d["vision_config"].__setitem__("layer_norm_eps", 1e-50)),
        ("config.json", lambda d: d["vision_config"].__setitem__("image_size", 65536)),
        ("preprocessor_config.json", lambda d: d.__setitem__("resample", 3)),
        ("preprocessor_config.json", lambda d: d.__setitem__("do_pan_and_scan", True)),
        ("preprocessor_config.json", lambda d: d.__setitem__("do_pan_and_scan", 0)),
        ("preprocessor_config.json", lambda d: d.__setitem__("do_pan_and_scan", 0.0)),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_std", [0.0, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_std", [1e-40, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_std", [1e-50, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_std", [1e39, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_mean", [1e39, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_mean", [10**400, 0.5, 0.5])),
        ("preprocessor_config.json", lambda d: d.__setitem__("rescale_factor", 1e-50)),
        ("preprocessor_config.json", lambda d: d.__setitem__("rescale_factor", 1e38)),
        ("preprocessor_config.json", lambda d: d.__setitem__("rescale_factor", 1e39)),
        ("preprocessor_config.json", lambda d: d.__setitem__("rescale_factor", 10**400)),
        ("preprocessor_config.json", lambda d: d.__setitem__("image_mean", [float("nan"), 0.5, 0.5])),
        ("processor_config.json", lambda d: d.__setitem__("policy_definitions", {})),
    ],
)
def test_invalid_configs_are_rejected(tmp_path, filename, mutate):
    _write_tiny_checkpoint(tmp_path, with_weights=False)
    target = tmp_path / filename
    obj = json.loads(target.read_text(encoding="utf-8"))
    mutate(obj)
    target.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_duplicate_json_key_is_rejected(tmp_path):
    _write_tiny_checkpoint(tmp_path, with_weights=False)
    (tmp_path / "processor_config.json").write_text(
        '{"image_seq_length": 4, "image_seq_length": 4, "policy_definitions": {"a": "b"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(tmp_path)


def test_corrupted_safetensors_shape_or_nan_rejected(tmp_path):
    _write_tiny_checkpoint(tmp_path, with_weights=True)
    cfg = load_config(tmp_path)
    shapes = expected_weight_shapes(cfg)

    # Wrong shape rejected at header check.
    bad = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    bad["model.language_model.model.norm.weight"] = np.zeros((8,), dtype=np.float32)
    save_file(bad, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="shape"):
        CheckpointWeights(tmp_path, cfg)

    # NaN weight rejected at read.
    bad2 = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    bad2["model.language_model.model.norm.weight"][0] = np.nan
    save_file(bad2, str(tmp_path / "model.safetensors"))
    w = CheckpointWeights(tmp_path, cfg)
    with pytest.raises(ValueError, match="nonfinite"):
        w.get_f32("model.language_model.model.norm.weight")

    # Finite F32 weight near FLT_MAX that rounds to BF16 inf must be rejected by get_bf16_u16.
    bad_bf16 = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    bad_bf16["model.language_model.model.norm.weight"][0] = np.float32(3.4028235e38)
    save_file(bad_bf16, str(tmp_path / "model.safetensors"))
    w_bf16 = CheckpointWeights(tmp_path, cfg)
    with pytest.raises(ValueError, match="overflows BF16"):
        w_bf16.get_bf16_u16("model.language_model.model.norm.weight")

    # Huge declared safetensors header length rejected before allocating.
    (tmp_path / "model.safetensors").write_bytes((1 << 62).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError, match="header length"):
        CheckpointWeights(tmp_path, cfg)

    # Non-integer (float) shape dimension in safetensors header rejected.
    bad_hdr = json.dumps(
        {
            "model.language_model.model.norm.weight": {
                "dtype": "F32",
                "shape": [16.9],
                "data_offsets": [0, 64],
            }
        }
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        len(bad_hdr).to_bytes(8, "little") + bad_hdr + bytes(64)
    )
    with pytest.raises(ValueError, match="shape dimensions"):
        CheckpointWeights(tmp_path, cfg)

    # Duplicate tensor name inside one safetensors header is rejected.
    dup_hdr = (
        b'{"model.language_model.model.norm.weight":{"dtype":"F32","shape":[16],"data_offsets":[0,64]},'
        b'"model.language_model.model.norm.weight":{"dtype":"F32","shape":[16],"data_offsets":[0,64]}}'
    )
    (tmp_path / "model.safetensors").write_bytes(
        len(dup_hdr).to_bytes(8, "little") + dup_hdr + bytes(64)
    )
    with pytest.raises(ValueError, match="Duplicate"):
        CheckpointWeights(tmp_path, cfg)

    # Overlapping safetensors data ranges, gaps, and trailing payload bytes must be rejected.
    overlap_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        }
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        len(overlap_hdr).to_bytes(8, "little") + overlap_hdr + bytes(16)
    )
    with pytest.raises(ValueError, match="Overlapping"):
        CheckpointWeights(tmp_path, cfg)

    leading_gap_hdr = json.dumps(
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [4, 20]}}
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        len(leading_gap_hdr).to_bytes(8, "little") + leading_gap_hdr + bytes(20)
    )
    with pytest.raises(ValueError, match="Gap"):
        CheckpointWeights(tmp_path, cfg)

    trailing_hdr = json.dumps(
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        len(trailing_hdr).to_bytes(8, "little") + trailing_hdr + bytes(24)
    )
    with pytest.raises(ValueError, match="payload boundary"):
        CheckpointWeights(tmp_path, cfg)


def test_rope_parameters_precedence_and_defaults(tmp_path):
    _write_tiny_checkpoint(tmp_path, with_weights=False)
    cfg_path = tmp_path / "config.json"

    # 1. With both rope_parameters and legacy rope_scaling, legacy rope_scaling updates
    #    full_attention last (matching Gemma3TextConfig.convert_rope_params_to_dict).
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["text_config"]["rope_parameters"] = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 100.0},
        "full_attention": {"rope_type": "linear", "rope_theta": 500000.0, "factor": 4.0},
    }
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    cfg = load_config(tmp_path)
    assert cfg.text.rope_local_base_freq == 100.0
    assert cfg.text.rope_theta == 500000.0
    assert cfg.text.rope_linear_factor == 8.0

    # 2. Without legacy rope_scaling, rope_parameters.full_attention controls factor.
    raw["text_config"].pop("rope_scaling")
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    cfg2 = load_config(tmp_path)
    assert cfg2.text.rope_linear_factor == 4.0

    # 3. Omitting rope_theta and rope_local_base_freq defaults to Gemma3's 1_000_000 / 10_000.
    raw["text_config"].pop("rope_parameters")
    raw["text_config"].pop("rope_theta")
    raw["text_config"].pop("rope_local_base_freq")
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    cfg3 = load_config(tmp_path)
    assert cfg3.text.rope_theta == 1_000_000.0
    assert cfg3.text.rope_local_base_freq == 10_000.0
    assert cfg3.text.rope_linear_factor == 1.0


def test_vision_pixel_budget_rejected_with_consistent_preprocessor(tmp_path):
    _write_tiny_checkpoint(tmp_path, with_weights=False)
    cfg_path = tmp_path / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["vision_config"]["image_size"] = 8192
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    prep_path = tmp_path / "preprocessor_config.json"
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    prep["size"] = {"height": 8192, "width": 8192}
    prep_path.write_text(json.dumps(prep), encoding="utf-8")
    with pytest.raises(ValueError, match="pixel budget"):
        load_config(tmp_path)


def test_sharded_hf_cache_symlink_and_path_traversal(tmp_path):
    snapshot = tmp_path / "snapshots" / "rev1"
    blobs = tmp_path / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir(parents=True)
    _write_tiny_checkpoint(snapshot, with_weights=True)
    blob = blobs / "shard_blob"
    (snapshot / "model.safetensors").rename(blob)
    (snapshot / "model-00001-of-00001.safetensors").symlink_to(blob)
    cfg = load_config(snapshot)
    weight_map = {name: "model-00001-of-00001.safetensors" for name in expected_weight_shapes(cfg)}
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    weights = CheckpointWeights(snapshot, cfg)
    assert weights.get_f32("model.language_model.model.norm.weight").shape == (16,)

    # Traversal path in weight_map must still be rejected.
    bad_map = {name: "../../blobs/shard_blob" for name in expected_weight_shapes(cfg)}
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": bad_map}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid shard path"):
        CheckpointWeights(snapshot, cfg)

    # Unhashable (list) or non-string shard value raises ValueError rather than TypeError.
    for bad_val in (["shard.safetensors"], 123):
        bad_type_map = {name: bad_val for name in expected_weight_shapes(cfg)}
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": bad_type_map}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Invalid shard path"):
            CheckpointWeights(snapshot, cfg)


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "match"),
    [
        ({"precision": "fp16"}, ValueError, "supports only precision"),
        ({"task": "text_generation"}, ValueError, "supports only task=image_to_class_scores"),
        ({"backend": "trt_rtx"}, ValueError, "Unsupported shieldgemma2 build option"),
        ({"tensor_parallel_size": 2}, ValueError, "Unsupported shieldgemma2 build option"),
        ({"context_parallel_size": 2}, ValueError, "Unsupported shieldgemma2 build option"),
        ({"quantization": "fp8"}, ValueError, "Unsupported shieldgemma2 build option"),
        ({"max_batch_size": 2}, ValueError, "Unsupported shieldgemma2 build option"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"image_height": 32}, ValueError, "requires image size 16x16"),
        ({"max_sequence_length": 2}, ValueError, "max_sequence_length must be >="),
    ],
)
def test_unsupported_build_requests_rejected(tmp_path, kwargs, exc_type, match):
    _write_tiny_checkpoint(tmp_path, with_weights=False)
    req_kwargs = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "out.bundle",
        "family": "shieldgemma2",
        "task": "image_to_class_scores",
        "precision": "bf16",
    }
    req_kwargs.update(kwargs)
    req = BuildRequest(**req_kwargs)
    with pytest.raises(exc_type, match=match):
        model_module.build(req, writer=None)
