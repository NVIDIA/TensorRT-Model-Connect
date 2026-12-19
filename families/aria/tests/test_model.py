# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Aria config, checkpoint, tokenizer contract, and graph precision."""

from __future__ import annotations

import json
import struct
import sys
import types
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.aria.checkpoint import Checkpoint
from families.aria.config import ModelConfig
from families.aria.decoder import build_decoder_network, load_decoder, rope_tables
from families.aria.tokenizer_contract import check_tokenizer_contract
from families.aria.vision import build_vision_network, load_vision

_EXPECTED_CHAT_TEMPLATE = (
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}"
    "{% elif message['content'] is iterable %}{% for item in message['content'] %}"
    "{% if item['type'] == 'text' %}{{ item['text'] }}"
    "{% elif item['type'] == 'image' %}<fim_prefix><|img|><fim_suffix>"
    "{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        if arr.dtype == ml_dtypes.bfloat16:
            dt = "BF16"
        elif arr.dtype == np.float16:
            dt = "F16"
        elif arr.dtype == np.float32:
            dt = "F32"
        else:
            raise AssertionError(arr.dtype)
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)


def _minimal_tokenizer_dict(vocab_size: int = 300) -> dict:
    vocab: dict[str, int] = {}
    tokens = ["<unk>", "<|startoftext|>", "<|endoftext|>", "<|img|>", "<fim_prefix>", "<fim_suffix>", "\u2581", "t0t1"]
    tokens.extend(f"<0x{b:02X}>" for b in range(256))
    for i in range(vocab_size - len(tokens)):
        tokens.append(f"t{i}")
    for idx, tok in enumerate(tokens):
        vocab[tok] = idx

    def _added(tid: int, content: str, special: bool) -> dict:
        return {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": special,
        }

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            _added(0, "<unk>", True),
            _added(1, "<|startoftext|>", True),
            _added(2, "<|endoftext|>", True),
            _added(3, "<|img|>", True),
            _added(4, "<fim_prefix>", False),
            _added(5, "<fim_suffix>", False),
            _added(vocab_size, "<pad>", True),
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "\u2581"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            ],
        },
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [],
            "special_tokens": {},
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def _make_tiny_checkpoint_dir(tmp_path: Path, *, with_weights: bool = True) -> Path:
    cfg = {
        "model_type": "aria",
        "architectures": ["AriaForConditionalGeneration"],
        "image_token_index": 3,
        "vision_feature_layer": -1,
        "projector_patch_to_query_dict": {"25": 4},
        "vision_config": {
            "model_type": "idefics3_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 490,
            "patch_size": 98,
            "layer_norm_eps": 1e-6,
        },
        "text_config": {
            "model_type": "aria_text",
            "vocab_size": 300,
            "hidden_size": 32,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "moe_num_experts": 4,
            "moe_topk": 2,
            "num_experts_per_tok": 2,
            "moe_num_shared_experts": 2,
        },
    }
    pre = {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "max_image_size": 490,
        "min_image_size": 245,
        "resample": 3,
        "split_image": False,
    }
    proc = {"processor_class": "AriaProcessor", "size_conversion": {"490": 4}}
    gen = {"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pre), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(json.dumps(gen), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(_minimal_tokenizer_dict(300)), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "LlamaTokenizerFast",
                "add_bos_token": False,
                "add_eos_token": False,
                "add_prefix_space": True,
                "legacy": True,
                "clean_up_tokenization_spaces": False,
                "unk_token": "<unk>",
                "pad_token": "<pad>",
                "eos_token": "<|endoftext|>",
                "bos_token": "<|startoftext|>",
                "image_token": "<|img|>",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "special_tokens_map.json").write_text(
        json.dumps({"image_token": "<|img|>", "unk_token": "<unk>", "pad_token": "<pad>"}),
        encoding="utf-8",
    )
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": _EXPECTED_CHAT_TEMPLATE}), encoding="utf-8"
    )
    if with_weights:
        rng = np.random.default_rng(0)

        def w(shape, dt=ml_dtypes.bfloat16):
            return (rng.standard_normal(shape).astype(np.float32) * 0.02).astype(dt)

        tensors = {
            "vision_tower.embeddings.patch_embedding.weight": w((16, 3, 98, 98)),
            "vision_tower.embeddings.patch_embedding.bias": w((16,)),
            "vision_tower.embeddings.position_embedding.weight": w((25, 16)),
            "vision_tower.post_layernorm.weight": w((16,), np.float16),
            "vision_tower.post_layernorm.bias": w((16,), np.float16),
            "multi_modal_projector.query": w((4, 16)),
            "multi_modal_projector.layer_norm.weight": w((16,)),
            "multi_modal_projector.layer_norm.bias": w((16,)),
            "multi_modal_projector.cross_attn.layer_norm.weight": w((16,)),
            "multi_modal_projector.cross_attn.layer_norm.bias": w((16,)),
            "multi_modal_projector.cross_attn.layer_norm_kv.weight": w((16,)),
            "multi_modal_projector.cross_attn.layer_norm_kv.bias": w((16,)),
            "multi_modal_projector.cross_attn.q_proj.weight": w((16, 16)),
            "multi_modal_projector.cross_attn.k_proj.weight": w((16, 16)),
            "multi_modal_projector.cross_attn.v_proj.weight": w((16, 16)),
            "multi_modal_projector.cross_attn.multihead_attn.in_proj_weight": w((48, 16)),
            "multi_modal_projector.cross_attn.multihead_attn.in_proj_bias": w((48,)),
            "multi_modal_projector.cross_attn.multihead_attn.out_proj.weight": w((16, 16)),
            "multi_modal_projector.cross_attn.multihead_attn.out_proj.bias": w((16,)),
            "multi_modal_projector.cross_attn.linear.weight": w((16, 16)),
            "multi_modal_projector.cross_attn.linear.bias": w((16,)),
            "multi_modal_projector.feed_forward.linear_in.weight": w((32, 16)),
            "multi_modal_projector.feed_forward.linear_out.weight": w((32, 32)),
            "language_model.model.embed_tokens.weight": w((300, 32)),
            "language_model.model.norm.weight": w((32,)),
            "language_model.lm_head.weight": w((300, 32)),
        }
        for i in range(2):
            vp = f"vision_tower.encoder.layers.{i}"
            for nm in ("layer_norm1", "layer_norm2"):
                tensors[f"{vp}.{nm}.weight"] = w((16,))
                tensors[f"{vp}.{nm}.bias"] = w((16,))
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                tensors[f"{vp}.self_attn.{proj}.weight"] = w((16, 16))
                tensors[f"{vp}.self_attn.{proj}.bias"] = w((16,))
            tensors[f"{vp}.mlp.fc1.weight"] = w((32, 16))
            tensors[f"{vp}.mlp.fc1.bias"] = w((32,))
            tensors[f"{vp}.mlp.fc2.weight"] = w((16, 32))
            tensors[f"{vp}.mlp.fc2.bias"] = w((16,))

            tp = f"language_model.model.layers.{i}"
            tensors[f"{tp}.input_layernorm.weight"] = w((32,))
            tensors[f"{tp}.post_attention_layernorm.weight"] = w((32,))
            tensors[f"{tp}.self_attn.q_proj.weight"] = w((32, 32))
            tensors[f"{tp}.self_attn.k_proj.weight"] = w((16, 32))
            tensors[f"{tp}.self_attn.v_proj.weight"] = w((16, 32))
            tensors[f"{tp}.self_attn.o_proj.weight"] = w((32, 32))
            tensors[f"{tp}.mlp.router.weight"] = w((4, 32))
            tensors[f"{tp}.mlp.experts.fc1.weight"] = w((4, 32, 32))
            tensors[f"{tp}.mlp.experts.fc2.weight"] = w((4, 16, 32))
            tensors[f"{tp}.mlp.shared_experts.gate_proj.weight"] = w((32, 32))
            tensors[f"{tp}.mlp.shared_experts.up_proj.weight"] = w((32, 32))
            tensors[f"{tp}.mlp.shared_experts.down_proj.weight"] = w((32, 32))
        _write_safetensors(tmp_path / "model.safetensors", tensors)
    return tmp_path


def test_config_and_checkpoint_happy_path(tmp_path: Path):
    model_dir = _make_tiny_checkpoint_dir(tmp_path)
    cfg = ModelConfig.from_dir(model_dir)
    assert cfg.vision.num_positions == 25
    assert cfg.vision.num_attention_heads == 4
    assert cfg.processor.tokens_per_image == 4
    assert cfg.text.kv_width == 16
    assert cfg.eos_token_ids == (2,)
    assert cfg.active_vision_layers == 2

    tids = check_tokenizer_contract(model_dir, cfg.text.vocab_size, cfg.image_token_index, cfg.eos_token_ids)
    assert tids == {"image_token_id": 3, "fim_prefix_id": 4, "fim_suffix_id": 5}

    ckpt = Checkpoint(model_dir)
    try:
        load_vision(ckpt, cfg)
        load_decoder(ckpt, cfg.text)
        assert ckpt.unused() == []
    finally:
        ckpt.close()


def test_config_rejects_malformed_json_and_unsupported_options(tmp_path: Path):
    model_dir = _make_tiny_checkpoint_dir(tmp_path, with_weights=False)

    # Reject missing generation_config.json (never silently treated as empty).
    (model_dir / "generation_config.json").unlink()
    with pytest.raises(FileNotFoundError):
        ModelConfig.from_dir(model_dir)

    # Reject explicit null eos_token_id.
    (model_dir / "generation_config.json").write_text('{"eos_token_id": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="eos_token_id"):
        ModelConfig.from_dir(model_dir)
    (model_dir / "generation_config.json").write_text('{"eos_token_id": 2}', encoding="utf-8")

    # Reject non-canonical integer map keys ("016").
    cfg_path = model_dir / "config.json"
    base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(base_cfg))
    bad["projector_patch_to_query_dict"] = {"016": 4}
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical decimal"):
        ModelConfig.from_dir(model_dir)

    # Reject bool where int is required and float where int is required.
    bad = json.loads(json.dumps(base_cfg))
    bad["text_config"]["moe_topk"] = True
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        ModelConfig.from_dir(model_dir)

    bad = json.loads(json.dumps(base_cfg))
    bad["text_config"]["num_hidden_layers"] = 2.0
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        ModelConfig.from_dir(model_dir)

    # Reject split_image=True and zero image_std.
    cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
    pre_path = model_dir / "preprocessor_config.json"
    base_pre = json.loads(pre_path.read_text(encoding="utf-8"))
    pre_path.write_text(json.dumps({**base_pre, "split_image": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="split_image"):
        ModelConfig.from_dir(model_dir)

    pre_path.write_text(json.dumps({**base_pre, "image_std": [0.5, 0.0, 0.5]}), encoding="utf-8")
    with pytest.raises(ValueError, match="positive"):
        ModelConfig.from_dir(model_dir)

    # Reject float32-underflowing image_std (1e-40 becomes 0.0 in float32).
    pre_path.write_text(json.dumps({**base_pre, "image_std": [0.5, 1e-40, 0.5]}), encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        ModelConfig.from_dir(model_dir)

    # Reject finite mean/std whose normalized endpoints overflow float32 or bfloat16 (3.4e38 -> bf16 inf).
    for bad_pre in (
        {"image_mean": [-3e38, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]},
        {"image_mean": [3.4e38, 3.4e38, 3.4e38], "image_std": [1.0, 1.0, 1.0]},
    ):
        pre_path.write_text(json.dumps({**base_pre, **bad_pre}), encoding="utf-8")
        with pytest.raises(ValueError, match="overflows"):
            ModelConfig.from_dir(model_dir)
    pre_path.write_text(json.dumps(base_pre), encoding="utf-8")

    # Reject rms_norm_eps that underflows to 0.0 in float32.
    bad = json.loads(json.dumps(base_cfg))
    bad["text_config"]["rms_norm_eps"] = 1e-50
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="float32"):
        ModelConfig.from_dir(model_dir)

    # Reject dimensions exceeding runtime loader limits.
    bad = json.loads(json.dumps(base_cfg))
    bad["text_config"]["vocab_size"] = 600000
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="512000"):
        ModelConfig.from_dir(model_dir)

    # Reject missing processor_config.json when projector_patch_to_query_dict disagrees with default {490: 128, 980: 256}.
    cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
    proc_path = model_dir / "processor_config.json"
    saved_proc = proc_path.read_text(encoding="utf-8")
    proc_path.unlink()
    with pytest.raises(ValueError, match="size_conversion"):
        ModelConfig.from_dir(model_dir)
    proc_path.write_text(saved_proc, encoding="utf-8")

    # Accept num_key_value_heads=None (defaults to num_attention_heads) and image_token_id alias.
    ok_alias = json.loads(json.dumps(base_cfg))
    ok_alias["text_config"]["num_key_value_heads"] = None
    del ok_alias["image_token_index"]
    ok_alias["image_token_id"] = 3
    cfg_path.write_text(json.dumps(ok_alias), encoding="utf-8")
    alias_cfg = ModelConfig.from_dir(model_dir)
    assert alias_cfg.text.num_key_value_heads == alias_cfg.text.num_attention_heads
    assert alias_cfg.image_token_index == 3

    # Reject moe_topk exceeding TensorRT add_topk limit (3840).
    bad = json.loads(json.dumps(base_cfg))
    bad["text_config"]["moe_num_experts"] = 4096
    bad["text_config"]["moe_topk"] = 3841
    bad["text_config"]["num_experts_per_tok"] = 3841
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="3840"):
        ModelConfig.from_dir(model_dir)

    # Reject conflicting legacy attention_heads when num_attention_heads is omitted (default 16).
    bad = json.loads(json.dumps(base_cfg))
    del bad["vision_config"]["num_attention_heads"]
    bad["vision_config"]["attention_heads"] = 4
    cfg_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="attention_heads"):
        ModelConfig.from_dir(model_dir)

    # Reject duplicate JSON keys.
    cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
    pre_path.write_text('{"split_image": false, "split_image": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        ModelConfig.from_dir(model_dir)


def test_tokenizer_contract_rejects_bad_schemas(tmp_path: Path):
    model_dir = _make_tiny_checkpoint_dir(tmp_path, with_weights=False)
    tok_path = model_dir / "tokenizer.json"
    base = json.loads(tok_path.read_text(encoding="utf-8"))

    bad = json.loads(json.dumps(base))
    bad["version"] = "2.0"
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        check_tokenizer_contract(model_dir, 300, 3)

    bad = json.loads(json.dumps(base))
    bad["added_tokens"][0]["lstrip"] = True
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="lstrip"):
        check_tokenizer_contract(model_dir, 300, 3)

    bad = json.loads(json.dumps(base))
    bad["model"]["merges"] = [["t0", "t1"], "t0 t1"]
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="mixes"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Reject duplicate merge pairs in tokenizer.json.
    bad = json.loads(json.dumps(base))
    bad["model"]["merges"] = [["t0", "t1"], ["t0", "t1"]]
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate merge"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Replace <0x00> with a filler token at the same ID so the byte-fallback check (not contiguous ID) triggers.
    bad = json.loads(json.dumps(base))
    byte0_id = bad["model"]["vocab"].pop("<0x00>")
    bad["model"]["vocab"]["<not_byte_0>"] = byte0_id
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="missing non-special byte token <0x00>"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Missing pre_tokenizer key must be rejected (C++ runtime requires the key explicitly).
    bad = json.loads(json.dumps(base))
    del bad["pre_tokenizer"]
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="pre_tokenizer"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Reject float/bool in exact-integer decoder/post_processor fields (C++ compares exact JSON).
    bad = json.loads(json.dumps(base))
    bad["post_processor"]["single"][0]["Sequence"]["type_id"] = 0.0
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="post_processor"):
        check_tokenizer_contract(model_dir, 300, 3)

    bad = json.loads(json.dumps(base))
    bad["decoder"]["decoders"][3]["start"] = True
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="decoder"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Reject added token ID >= runtime limit 512000.
    bad = json.loads(json.dumps(base))
    bad["added_tokens"].append(
        {"id": 512000, "content": "<overflow>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    )
    tok_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid id"):
        check_tokenizer_contract(model_dir, 300, 3)

    # Reject EOS token ID beyond the tokenizer's decodable vocabulary even if inside embedding rows.
    tok_path.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="decodable vocabulary"):
        check_tokenizer_contract(model_dir, 400, 3, (350,))

    # Reject tokenizer_config.json wrapper overrides and conflicting fallback chat_template.
    tok_cfg_path = model_dir / "tokenizer_config.json"
    saved_tok_cfg = tok_cfg_path.read_text(encoding="utf-8")
    for bad_flag in ("add_bos_token", "clean_up_tokenization_spaces", "split_special_tokens"):
        tok_cfg_path.write_text(
            json.dumps({**json.loads(saved_tok_cfg), bad_flag: True}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match=bad_flag):
            check_tokenizer_contract(model_dir, 300, 3)
    for req_true in ("legacy", "add_prefix_space"):
        tok_cfg_path.write_text(
            json.dumps({**json.loads(saved_tok_cfg), req_true: False}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match=req_true):
            check_tokenizer_contract(model_dir, 300, 3)
    tok_cfg_path.write_text(
        json.dumps(
            {
                **json.loads(saved_tok_cfg),
                "added_tokens_decoder": {
                    "3": {
                        "content": "<|img|>",
                        "single_word": False,
                        "lstrip": True,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="added_tokens_decoder"):
        check_tokenizer_contract(model_dir, 300, 3)
    chat_path = model_dir / "chat_template.json"
    saved_chat = chat_path.read_text(encoding="utf-8")
    chat_path.unlink()
    tok_cfg_path.write_text(
        json.dumps({**json.loads(saved_tok_cfg), "chat_template": "custom {{ messages }}"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chat_template"):
        check_tokenizer_contract(model_dir, 300, 3)
    chat_path.write_text(saved_chat, encoding="utf-8")
    tok_cfg_path.write_text(saved_tok_cfg, encoding="utf-8")

    # Reject non-canonical key ("03") in added_tokens_decoder and non-special wrapper overrides (bos_token="t0").
    tok_cfg_path.write_text(
        json.dumps(
            {
                **json.loads(saved_tok_cfg),
                "added_tokens_decoder": {
                    "03": {
                        "content": "<|img|>",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="added_tokens_decoder"):
        check_tokenizer_contract(model_dir, 300, 3)
    tok_cfg_path.write_text(
        json.dumps({**json.loads(saved_tok_cfg), "bos_token": "t0"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bos_token"):
        check_tokenizer_contract(model_dir, 300, 3)
    tok_cfg_path.write_text(saved_tok_cfg, encoding="utf-8")

    # Reject conflicting image_token in tokenizer_config.json or special_tokens_map.json.
    tok_cfg_path.write_text(
        json.dumps({**json.loads(saved_tok_cfg), "image_token": "<other>"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="image_token"):
        check_tokenizer_contract(model_dir, 300, 3)
    tok_cfg_path.write_text(saved_tok_cfg, encoding="utf-8")

    sp_map_path = model_dir / "special_tokens_map.json"
    saved_sp = sp_map_path.read_text(encoding="utf-8")
    sp_map_path.write_text(json.dumps({**json.loads(saved_sp), "image_token": "<other>"}), encoding="utf-8")
    with pytest.raises(ValueError, match="image_token"):
        check_tokenizer_contract(model_dir, 300, 3)
    sp_map_path.write_text(saved_sp, encoding="utf-8")

    # Added-only FIM tokens (present in added_tokens above base vocab, not in model.vocab) succeed.
    added_only = json.loads(json.dumps(base))
    # Replace <fim_prefix>/<fim_suffix> in base vocab with filler tokens and move them to added_tokens.
    added_only["model"]["vocab"]["filler_pre"] = added_only["model"]["vocab"].pop("<fim_prefix>")
    added_only["model"]["vocab"]["filler_suf"] = added_only["model"]["vocab"].pop("<fim_suffix>")
    added_only["added_tokens"] = [
        e for e in added_only["added_tokens"] if e["content"] not in ("<fim_prefix>", "<fim_suffix>", "<pad>")
    ]
    added_only["added_tokens"].extend(
        [
            {"id": 300, "content": "<fim_prefix>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False},
            {"id": 301, "content": "<fim_suffix>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False},
            {"id": 302, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ]
    )
    tok_path.write_text(json.dumps(added_only), encoding="utf-8")
    tids = check_tokenizer_contract(model_dir, 305, 3)
    assert tids == {"image_token_id": 3, "fim_prefix_id": 300, "fim_suffix_id": 301}


def test_rope_tables_detects_non_finite_angles():
    class _Cfg:
        head_dim = 8
        rope_theta = 10000.0

    cos, sin = rope_tables(16, _Cfg())
    assert cos.shape == (16, 8) and sin.shape == (16, 8)
    assert np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))

    class _OverflowCfg:
        head_dim = 64
        rope_theta = 1e-38

    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="angles overflow float32"):
            rope_tables(64, _OverflowCfg())


class _FakeTensor:
    def __init__(self, shape, dtype, name=""):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.name = name


class _FakeLayer:
    def __init__(self, kind, outputs, inputs=()):
        self.kind = kind
        self.outputs = list(outputs)
        self.inputs = list(inputs)
        self.reshape_dims = None
        self.first_transpose = None
        self.second_transpose = None
        self.axis = 0
        self.axes = 0

    def get_output(self, idx):
        return self.outputs[idx]


class _FakeNetwork:
    def __init__(self):
        self.layers: list[_FakeLayer] = []
        self.inputs: dict[str, _FakeTensor] = {}
        self.outputs: dict[str, _FakeTensor] = {}

    def _rec(self, kind, outputs, inputs=()):
        layer = _FakeLayer(kind, outputs, inputs)
        self.layers.append(layer)
        return layer

    def add_input(self, name, dtype, shape):
        t = _FakeTensor(shape, dtype, name)
        self.inputs[name] = t
        return t

    def mark_output(self, tensor):
        self.outputs[tensor.name] = tensor

    def add_constant(self, shape, weights):
        return self._rec("const", [_FakeTensor(shape, weights.dtype)])

    def add_cast(self, tensor, dtype):
        return self._rec("cast", [_FakeTensor(tensor.shape, dtype)], [tensor])

    def add_elementwise(self, a, b, op):
        rank = max(len(a.shape), len(b.shape))
        sa = (1,) * (rank - len(a.shape)) + a.shape
        sb = (1,) * (rank - len(b.shape)) + b.shape
        out = tuple(max(x, y) for x, y in zip(sa, sb))
        return self._rec(f"elem:{op}", [_FakeTensor(out, a.dtype)], [a, b])

    def add_shuffle(self, tensor):
        layer = self._rec("shuffle", [_FakeTensor(tensor.shape, tensor.dtype)], [tensor])

        def _get_output(_idx):
            shape = layer.reshape_dims if layer.reshape_dims is not None else tensor.shape
            if layer.first_transpose is not None:
                shape = tuple(shape[i] for i in layer.first_transpose)
            if layer.second_transpose is not None:
                shape = tuple(shape[i] for i in layer.second_transpose)
            layer.outputs[0].shape = shape
            return layer.outputs[0]

        layer.get_output = _get_output
        return layer

    def add_slice(self, tensor, start, shape, stride):
        return self._rec("slice", [_FakeTensor(shape, tensor.dtype)], [tensor])

    def add_concatenation(self, tensors):
        layer = self._rec("concat", [_FakeTensor(tensors[0].shape, tensors[0].dtype)], tensors)

        def _get_output(_idx):
            axis = layer.axis
            dims = list(tensors[0].shape)
            dims[axis] = sum(t.shape[axis] for t in tensors)
            layer.outputs[0].shape = tuple(dims)
            return layer.outputs[0]

        layer.get_output = _get_output
        return layer

    def add_gather(self, data, indices, axis):
        shape = data.shape[:axis] + indices.shape + data.shape[axis + 1 :]
        return self._rec("gather", [_FakeTensor(shape, data.dtype)], [data, indices])

    def add_reduce(self, tensor, op, axes, keep):
        dims = []
        for idx, d in enumerate(tensor.shape):
            if axes & (1 << idx):
                if keep:
                    dims.append(1)
            else:
                dims.append(d)
        return self._rec(f"reduce:{op}", [_FakeTensor(tuple(dims), tensor.dtype)], [tensor])

    def add_unary(self, tensor, op):
        return self._rec(f"unary:{op}", [_FakeTensor(tensor.shape, tensor.dtype)], [tensor])

    def add_activation(self, tensor, kind):
        return self._rec(f"act:{kind}", [_FakeTensor(tensor.shape, tensor.dtype)], [tensor])

    def add_softmax(self, tensor):
        return self._rec("softmax", [_FakeTensor(tensor.shape, tensor.dtype)], [tensor])

    def add_topk(self, tensor, op, k, axes):
        dims = list(tensor.shape)
        for i in range(len(dims)):
            if axes & (1 << i):
                dims[i] = k
        return self._rec(
            "topk",
            [_FakeTensor(tuple(dims), tensor.dtype), _FakeTensor(tuple(dims), "int32")],
            [tensor],
        )

    def add_matrix_multiply(self, a, op_a, b, op_b):
        m = a.shape[-2]
        n = b.shape[-2] if op_b == "T" else b.shape[-1]
        lead_a, lead_b = a.shape[:-2], b.shape[:-2]
        rank = max(len(lead_a), len(lead_b))
        la = (1,) * (rank - len(lead_a)) + lead_a
        lb = (1,) * (rank - len(lead_b)) + lead_b
        lead = tuple(max(x, y) for x, y in zip(la, lb))
        return self._rec("matmul", [_FakeTensor(lead + (m, n), a.dtype)], [a, b])

    def add_select(self, cond, true_val, false_val):
        return self._rec("select", [_FakeTensor(true_val.shape, true_val.dtype)], [cond, true_val, false_val])


def _install_fake_trt(monkeypatch):
    fake = types.ModuleType("tensorrt")
    fake.bfloat16 = "bfloat16"
    fake.float32 = "float32"
    fake.int32 = "int32"
    fake.bool = "bool"
    fake.Permutation = lambda order: tuple(order)

    class _Weights:
        def __init__(self, arg0, *_rest):
            self.dtype = arg0 if isinstance(arg0, str) else ("int32" if arg0.dtype == np.int32 else "float32")

    fake.Weights = _Weights
    fake.ElementWiseOperation = types.SimpleNamespace(
        SUM="SUM", SUB="SUB", PROD="PROD", DIV="DIV", MAX="MAX", EQUAL="EQUAL"
    )
    fake.ReduceOperation = types.SimpleNamespace(AVG="AVG", SUM="SUM", MAX="MAX")
    fake.UnaryOperation = types.SimpleNamespace(SQRT="SQRT", RECIP="RECIP", NEG="NEG", ABS="ABS")
    fake.ActivationType = types.SimpleNamespace(SIGMOID="SIGMOID", TANH="TANH")
    fake.TopKOperation = types.SimpleNamespace(MAX="MAX", MIN="MIN")
    fake.MatrixOperation = types.SimpleNamespace(NONE="NONE", TRANSPOSE="T")
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    return fake


def test_vision_and_decoder_enforce_fp32_precision_boundaries(tmp_path: Path, monkeypatch):
    """All norms, activations, softmax, top-k routing, and expert sums stay FP32 in BF16 builds."""
    fake_trt = _install_fake_trt(monkeypatch)
    model_dir = _make_tiny_checkpoint_dir(tmp_path)
    cfg = ModelConfig.from_dir(model_dir)
    ckpt = Checkpoint(model_dir)
    try:
        vis_w = load_vision(ckpt, cfg)
        dec_w = load_decoder(ckpt, cfg.text)

        # Vision graph in BF16
        vnet = _FakeNetwork()
        build_vision_network(vnet, vis_w, cfg, fake_trt.bfloat16)
        assert set(vnet.inputs) == {"pixel_values", "position_ids", "patch_attention_mask"}
        assert vnet.outputs["image_features"].dtype == fake_trt.float32
        assert vnet.outputs["image_features"].shape == (4, 32)
        for layer in vnet.layers:
            if (
                layer.kind in ("softmax", "act:TANH", "unary:SQRT", "unary:RECIP")
                or layer.kind.startswith("reduce:")
            ):
                assert layer.outputs[0].dtype == fake_trt.float32, (
                    f"vision {layer.kind} must run in FP32"
                )

        # Decoder graph in BF16
        dnet = _FakeNetwork()
        build_decoder_network(dnet, dec_w, cfg.text, capacity=32, work=fake_trt.bfloat16)
        assert dnet.outputs["logits"].dtype == fake_trt.float32
        assert dnet.outputs["logits"].shape == (1, 300)
        # LM-head matmul itself must execute in FP32 (both operands FP32), not cast after BF16 GEMM.
        logits_layer = next(
            l for l in dnet.layers if l.kind == "matmul" and l.outputs[0] is dnet.outputs["logits"]
        )
        assert logits_layer.inputs[0].dtype == fake_trt.float32
        assert logits_layer.inputs[1].dtype == fake_trt.float32
        topk_indices = [i for i, l in enumerate(dnet.layers) if l.kind == "topk"]
        softmax_indices = [i for i, l in enumerate(dnet.layers) if l.kind == "softmax"]
        assert len(topk_indices) == 2
        # Each MoE layer runs topk before softmax over top-k logits, all in FP32.
        for tk_idx in topk_indices:
            assert dnet.layers[tk_idx].outputs[0].dtype == fake_trt.float32
            assert dnet.layers[tk_idx + 1].kind == "softmax"
            assert dnet.layers[tk_idx + 1].outputs[0].dtype == fake_trt.float32
        for layer in dnet.layers:
            if (
                layer.kind in ("softmax", "topk", "act:SIGMOID", "unary:SQRT", "unary:RECIP")
                or layer.kind.startswith("reduce:")
            ):
                assert layer.outputs[0].dtype == fake_trt.float32, (
                    f"decoder {layer.kind} must run in FP32"
                )
            # Every SiLU product (sigmoid output multiplied by gate) must execute in FP32.
            if layer.kind == "act:SIGMOID":
                assert layer.inputs[0].dtype == fake_trt.float32
        assert len(softmax_indices) == 4  # 2 attention softmaxes + 2 MoE top-k softmaxes
    finally:
        ckpt.close()


def test_build_rejects_unsupported_request_options(tmp_path: Path, monkeypatch):
    from families.aria.model import build as aria_build
    from tensorrt_model_connect import BuildRequest

    _install_fake_trt(monkeypatch)
    model_dir = _make_tiny_checkpoint_dir(tmp_path, with_weights=False)

    def _req(**overrides):
        kwargs = {
            "model_dir": model_dir,
            "output_path": tmp_path / "out.bundle",
            "family": "aria",
            "task": "images_text_to_text",
            "backend": "trt",
            "precision": "bf16",
        }
        kwargs.update(overrides)
        return BuildRequest(**kwargs)

    for bad_kwargs, exc_type, match in (
        ({"task": "text_continuation"}, ValueError, "images_text_to_text"),
        ({"backend": "trt_rtx"}, ValueError, "trt backend"),
        ({"precision": "fp16"}, ValueError, "precision"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"tensor_parallel_size": 2}, ValueError, "tensor_parallel_size"),
        ({"context_parallel_size": 2}, ValueError, "context_parallel_size"),
        ({"max_batch_size": 2}, ValueError, "max_batch_size"),
        ({"quantization": "fp8"}, ValueError, "quantization"),
        ({"fp32_layers": [0]}, ValueError, "fp32_layers"),
        ({"image_height": 224}, ValueError, "image_height"),
        ({"max_sequence_length": 4}, ValueError, "max_sequence_length"),
        ({"max_sequence_length": 1024}, ValueError, "max_sequence_length"),
    ):
        with pytest.raises(exc_type, match=match):
            aria_build(_req(**bad_kwargs), object())
