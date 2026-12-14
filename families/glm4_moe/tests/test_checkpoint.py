# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.glm4_moe.config import load_config
from families.glm4_moe.rope import rope_tables
from families.glm4_moe.weights import CheckpointWeights


def write_config(path, **overrides):
    config = {
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "vocab_size": 300,
        "hidden_size": 16,
        "intermediate_size": 24,
        "moe_intermediate_size": 12,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "partial_rotary_factor": 0.5,
        "hidden_act": "silu",
        "attention_bias": True,
        "use_qk_norm": False,
        "tie_word_embeddings": False,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "num_nextn_predict_layers": 1,
        "eos_token_id": [1, 2, 3],
    }
    config.update(overrides)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "glm4"},
        {"architectures": ["Glm4MoeModel"]},
        {"hidden_act": "gelu"},
        {"num_attention_heads": 3},
        {"num_key_value_heads": 0},
        {"head_dim": None},
        {"partial_rotary_factor": 0.375},
        {"rope_scaling": {"rope_type": "linear", "factor": 2}},
        {
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "rope_scaling": {"rope_type": "linear", "factor": 2.0},
        },
        {
            "partial_rotary_factor": 0.5,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 1.0},
        },
        {
            "rope_theta": 1000000.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        {"n_routed_experts": 4000, "num_experts_per_tok": 3841},
        {"n_routed_experts": 8000, "n_group": 4000, "topk_group": 3841, "num_experts_per_tok": 2},
        {"eos_token_id": [300]},
        {"eos_token_id": [True]},
        {"eos_token_id": [1, 1]},
        {"attention_bias": "true"},
        {"use_qk_norm": 1},
        {"first_k_dense_replace": 3},
        {"num_experts_per_tok": 5},
        {"n_group": 3, "topk_group": 1},
        {"n_group": 4, "topk_group": 1},
        {"n_group": 2, "topk_group": 3},
        {"rms_norm_eps": float("nan")},
        {"rms_norm_eps": 1e-50},
        {"rope_theta": 1e-50},
        {"quantization_config": {"quant_method": "fp8"}},
    ],
)
def test_rejects_unsupported_or_invalid_configs(tmp_path, overrides):
    write_config(tmp_path, **overrides)
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_reads_partial_rotary_and_non_square_attention_geometry(tmp_path):
    write_config(tmp_path)
    config = load_config(tmp_path)
    assert config.attention_size == 32
    assert config.hidden_size == 16
    assert config.rotary_dim == 4
    assert config.eos_token_ids == (1, 2, 3)
    cos, sin = rope_tables(config, 32)
    assert cos.dtype == sin.dtype == np.float32
    assert cos.shape == (32, 2)


def tiny_tensors(*, packed_experts: bool = False, include_mtp: bool = True):
    tensors = {
        "model.embed_tokens.weight": np.ones((300, 16), dtype=np.float32),
        "model.norm.weight": np.ones(16, dtype=np.float32),
        "lm_head.weight": np.full((300, 16), 2.0, dtype=np.float32),
    }
    for layer in range(2):
        p = f"model.layers.{layer}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones(16, dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones(16, dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = np.ones((32, 16), dtype=np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = np.ones((16, 16), dtype=np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = np.ones((16, 16), dtype=np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = np.ones((16, 32), dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = np.zeros(32, dtype=np.float32)
        tensors[f"{p}.self_attn.k_proj.bias"] = np.zeros(16, dtype=np.float32)
        tensors[f"{p}.self_attn.v_proj.bias"] = np.zeros(16, dtype=np.float32)
    tensors["model.layers.0.mlp.gate_proj.weight"] = np.ones((24, 16), dtype=np.float32)
    tensors["model.layers.0.mlp.up_proj.weight"] = np.ones((24, 16), dtype=np.float32)
    tensors["model.layers.0.mlp.down_proj.weight"] = np.ones((16, 24), dtype=np.float32)
    tensors["model.layers.1.mlp.gate.weight"] = np.ones((4, 16), dtype=np.float32)
    tensors["model.layers.1.mlp.gate.e_score_correction_bias"] = np.array(
        [0.1, -0.2, 0.3, -0.4], dtype=np.float32
    )
    tensors["model.layers.1.mlp.shared_experts.gate_proj.weight"] = np.ones(
        (12, 16), dtype=np.float32
    )
    tensors["model.layers.1.mlp.shared_experts.up_proj.weight"] = np.ones(
        (12, 16), dtype=np.float32
    )
    tensors["model.layers.1.mlp.shared_experts.down_proj.weight"] = np.ones(
        (16, 12), dtype=np.float32
    )
    if packed_experts:
        tensors["model.layers.1.mlp.experts.gate_up_proj"] = np.ones((4, 24, 16), dtype=np.float32)
        tensors["model.layers.1.mlp.experts.down_proj"] = np.ones((4, 16, 12), dtype=np.float32)
    else:
        for e in range(4):
            ep = f"model.layers.1.mlp.experts.{e}"
            tensors[f"{ep}.gate_proj.weight"] = np.full((12, 16), e + 1, dtype=np.float32)
            tensors[f"{ep}.up_proj.weight"] = np.full((12, 16), e + 10, dtype=np.float32)
            tensors[f"{ep}.down_proj.weight"] = np.full((16, 12), e + 20, dtype=np.float32)
    if include_mtp:
        tensors["model.layers.2.eh_proj.weight"] = np.zeros((16, 32), dtype=np.float32)
        tensors["model.layers.2.embed_tokens.weight"] = np.zeros((300, 16), dtype=np.float32)
    return tensors


@pytest.mark.parametrize("packed_experts", [False, True])
def test_lazy_weights_loads_dense_moe_and_ignores_mtp(tmp_path, packed_experts):
    write_config(tmp_path)
    save_file(tiny_tensors(packed_experts=packed_experts), tmp_path / "model.safetensors")
    cfg = load_config(tmp_path)
    with CheckpointWeights(tmp_path, cfg) as weights:
        emb = weights.load_embedding()
        assert emb.dtype == ml_dtypes.bfloat16 and emb.shape == (300, 16)
        layer0 = weights.load_layer(0)
        assert layer0.dense_mlp is not None and layer0.moe is None
        layer1 = weights.load_layer(1)
        assert layer1.dense_mlp is None and layer1.moe is not None
        assert layer1.moe.e_score_correction_bias.dtype == np.float32
        assert layer1.moe.experts_gate_up.shape == (4, 24, 16)
        assert layer1.moe.experts_down.shape == (4, 16, 12)
        if not packed_experts:
            assert np.all(layer1.moe.experts_gate_up[2, :12] == 3)
            assert np.all(layer1.moe.experts_gate_up[2, 12:] == 12)
            assert np.all(layer1.moe.experts_down[2] == 22)
        norm, head = weights.load_head()
        assert norm.shape == (16,) and head.shape == (300, 16)


def test_rejects_mtp_tensors_outside_declared_count(tmp_path):
    write_config(tmp_path, num_nextn_predict_layers=0)
    save_file(tiny_tensors(include_mtp=True), tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unused="):
        CheckpointWeights(tmp_path, load_config(tmp_path))


def test_rejects_checkpoint_index_that_escapes_model_directory(tmp_path):
    write_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "../external.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shard"):
        CheckpointWeights(tmp_path, load_config(tmp_path))


@pytest.mark.parametrize(
    ("name", "weight"),
    [
        ("model.layers.0.input_layernorm.weight", np.ones(17, dtype=np.float32)),
        ("model.layers.0.input_layernorm.weight", np.ones(16, dtype=np.int32)),
        ("lm_head.weight", np.zeros((299, 16), dtype=np.float32)),
        ("unused.weight", np.zeros(1, dtype=np.float32)),
    ],
)
def test_invalid_tensor_header_is_rejected_before_payload_read(tmp_path, monkeypatch, name, weight):
    from families.glm4_moe import weights

    write_config(tmp_path)
    tensors = tiny_tensors()
    tensors[name] = weight
    save_file(tensors, tmp_path / "model.safetensors")
    opened = weights.safe_open

    class HeaderOnlyReader:
        def __init__(self, path, framework):
            self.reader = opened(path, framework=framework)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def keys(self):
            return self.reader.keys()

        def get_slice(self, key):
            return self.reader.get_slice(key)

        def get_tensor(self, key):
            raise AssertionError(f"attempted to read invalid tensor payload: {key}")

    monkeypatch.setattr(weights, "safe_open", HeaderOnlyReader)
    with pytest.raises(ValueError, match=name):
        CheckpointWeights(tmp_path, load_config(tmp_path))


def test_config_rejects_duplicate_json_fields(tmp_path):
    write_config(tmp_path)
    path = tmp_path / "config.json"
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw[:-1] + ', "head_dim": 8}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'head_dim'"):
        load_config(tmp_path)


def test_config_rejects_mismatched_generation_config_eos(tmp_path):
    write_config(tmp_path, eos_token_id=[1, 2])
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, 3]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="generation_config.json disagrees"):
        load_config(tmp_path)


def test_config_handles_missing_omitted_and_null_generation_eos_separately(tmp_path):
    write_config(tmp_path, eos_token_id=[1, 2])
    assert load_config(tmp_path).eos_token_ids == (1, 2)

    (tmp_path / "generation_config.json").write_text(json.dumps({}), encoding="utf-8")
    assert load_config(tmp_path).eos_token_ids == (1, 2)

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": None}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="generation_config.json eos_token_id must not be null"):
        load_config(tmp_path)


def test_rejects_extreme_layer_or_expert_counts_before_expanding_names(tmp_path):
    write_config(tmp_path, num_hidden_layers=1_000_000)
    save_file(
        {"model.embed_tokens.weight": np.ones((300, 16), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )
    with pytest.raises(ValueError, match="fewer than the minimum"):
        CheckpointWeights(tmp_path, load_config(tmp_path))

    write_config(tmp_path, num_hidden_layers=2, n_routed_experts=1_000_000)
    save_file(tiny_tensors(packed_experts=False), tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unpacked routed experts"):
        CheckpointWeights(tmp_path, load_config(tmp_path))


def test_rejects_packed_expert_width_overflow(tmp_path):
    write_config(tmp_path, moe_intermediate_size=2**30)
    with pytest.raises(ValueError, match="packed expert intermediate width"):
        load_config(tmp_path)


def test_omitted_defaults_match_transformers_glm4_moe_config(tmp_path):
    transformers = pytest.importorskip("transformers")
    cfg_dict = {
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "head_dim": 128,
        "eos_token_id": [151329],
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    ref = transformers.Glm4MoeConfig.from_dict(cfg_dict)
    loaded = load_config(tmp_path)
    assert loaded.vocab_size == ref.vocab_size
    assert loaded.hidden_size == ref.hidden_size
    assert loaded.intermediate_size == ref.intermediate_size
    assert loaded.moe_intermediate_size == ref.moe_intermediate_size
    assert loaded.num_hidden_layers == ref.num_hidden_layers
    assert loaded.num_attention_heads == ref.num_attention_heads
    assert loaded.num_key_value_heads == ref.num_key_value_heads
    assert loaded.first_k_dense_replace == ref.first_k_dense_replace
    assert loaded.n_routed_experts == ref.n_routed_experts
    assert loaded.n_shared_experts == ref.n_shared_experts
    assert loaded.num_experts_per_tok == ref.num_experts_per_tok
    assert loaded.n_group == ref.n_group
    assert loaded.topk_group == ref.topk_group
    assert loaded.norm_topk_prob == ref.norm_topk_prob
    assert loaded.routed_scaling_factor == ref.routed_scaling_factor
    assert loaded.attention_bias == ref.attention_bias
    assert loaded.use_qk_norm == ref.use_qk_norm
    assert loaded.rms_norm_eps == ref.rms_norm_eps
    assert loaded.rotary_dim == int(128 * ref.rope_parameters["partial_rotary_factor"])
    assert loaded.rope_theta == ref.rope_parameters["rope_theta"]


def test_omitted_head_dim_matches_transformers_floor_division(tmp_path):
    write_config(tmp_path, hidden_size=34, num_attention_heads=4, num_key_value_heads=2)
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["head_dim"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_config(tmp_path)
    assert loaded.head_dim == 8
    assert loaded.rotary_dim == 4

    raw["hidden_size"] = 30
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="rotary dimension"):
        load_config(tmp_path)


def test_rope_rejects_fp32_angles_outside_range(tmp_path):
    write_config(
        tmp_path, hidden_size=1024, head_dim=512, rope_theta=2e-38, max_position_embeddings=4096
    )
    with pytest.raises(ValueError, match="RoPE angles"):
        rope_tables(load_config(tmp_path), 4096)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), 3.4e38])
def test_weights_reject_non_finite_and_bf16_overflow_values(tmp_path, bad_value):
    write_config(tmp_path)
    tensors = tiny_tensors()
    tensors["model.norm.weight"] = np.full(16, bad_value, dtype=np.float32)
    save_file(tensors, tmp_path / "model.safetensors")
    with CheckpointWeights(tmp_path, load_config(tmp_path)) as weights:
        with pytest.raises(ValueError, match="non-finite BF16"):
            weights.load_head()


def test_build_preflights_rope_size_and_headers_before_allocating_rope(tmp_path, monkeypatch):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    from families.glm4_moe import model as glm4_moe_model
    from families.glm4_moe.tokenizer import GLM4_MOE_SPLIT_REGEX, _byte_symbols
    from tensorrt_model_connect.build import BuildRequest

    write_config(tmp_path, head_dim=512, max_position_embeddings=1_000_000)
    tokens = sorted(_byte_symbols())
    tok = Tokenizer(models.BPE(dict(zip(tokens, range(len(tokens)), strict=True)), []))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(GLM4_MOE_SPLIT_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    (tmp_path / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError(
            "rope_tables should not be allocated before preflight and header checks"
        )

    monkeypatch.setattr(glm4_moe_model, "rope_tables", fail_if_called)
    req = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="glm4_moe",
        task="text_continuation",
        precision="bf16",
        max_sequence_length=1_000_000,
    )
    with pytest.raises(ValueError, match="RoPE table exceeds"):
        glm4_moe_model.build(req, None)


def test_tied_embeddings_rejects_conflicting_lm_head(tmp_path):
    write_config(tmp_path, tie_word_embeddings=True)
    save_file(tiny_tensors(), tmp_path / "model.safetensors")
    with CheckpointWeights(tmp_path, load_config(tmp_path)) as weights:
        with pytest.raises(ValueError, match="tie_word_embeddings=true conflicts"):
            weights.load_head()


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_checkpoint_json_rejects_nonstandard_and_overflowing_constants(tmp_path, literal):
    write_config(tmp_path)
    path = tmp_path / "config.json"
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw[:-1] + f', "ignored_extra": {literal}}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(tmp_path)


def test_num_local_experts_alias_matches_or_rejects_conflict(tmp_path):
    write_config(tmp_path)
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["n_routed_experts"]
    raw["num_local_experts"] = 8
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_config(tmp_path).n_routed_experts == 8

    raw["n_routed_experts"] = 4
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="num_local_experts must not conflict"):
        load_config(tmp_path)
