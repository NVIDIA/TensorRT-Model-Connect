# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest

from families.d1 import contract
from families.d1.cli import BuildRequest, normalize_build_request
from families.d1.support import RELEASE_FILES, describe
from tensorrt_model_connect.build import BuildRequest as SharedBuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family

CONFIG = {"model_type": "lfm2_vl", "architectures": ["Lfm2VlForConditionalGeneration"],
          "auto_map": {"AutoModel": "modeling_d1.D1Model"}}
FILES = tuple(sorted(RELEASE_FILES | {"config.json", "model.safetensors", "tokenizer.json"}))


def test_d1_checkpoint_has_one_owner():
    family, support = resolve_family(ModelMetadata(CONFIG, {}, FILES))
    assert family == "d1"
    assert support.tasks == ("structured_decision",)
    assert support.default_task == "structured_decision"
    assert support.default_precision == "bf16"


@pytest.mark.parametrize(
    "config",
    [
        {key: value for key, value in CONFIG.items() if key != "auto_map"},
        {**CONFIG, "auto_map": {"AutoModel": "modeling_other.OtherModel"}},
        {**CONFIG, "auto_map": "modeling_d1.D1Model"},
        {**CONFIG, "model_type": "lfm2"},
    ],
)
def test_lfm2_vl_without_the_d1_code_is_not_claimed(config):
    assert describe(ModelMetadata(config, {}, FILES)) is None


@pytest.mark.parametrize("missing", sorted(RELEASE_FILES))
def test_incomplete_release_code_is_not_claimed(missing):
    assert describe(ModelMetadata(CONFIG, {}, tuple(name for name in FILES if name != missing))) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"precision": "fp16"},
        {"precision": "fp32"},
        {"task": "images_text_to_text"},
        {"backend": "trt_rtx"},
        {"max_sequence_length": 255},
        {"max_sequence_length": 32769},
        {"max_sequence_length": 4096.0},
        {"max_sequence_length": True},
        {"verbose": 1},
    ],
)
def test_invalid_build_policy_fails_closed(tmp_path, kwargs):
    with pytest.raises(ValueError):
        BuildRequest(tmp_path, **kwargs)


def test_default_build_policy(tmp_path):
    request = BuildRequest(tmp_path)
    assert (request.task, request.precision, request.backend, request.max_sequence_length) == (
        "structured_decision", "bf16", "trt", 8192)


def test_shared_build_request_is_accepted_and_normalized(tmp_path):
    shared = SharedBuildRequest(
        model_dir=tmp_path, output_path=tmp_path / "d1.bundle", family="d1",
        task="structured_decision", precision="bf16",
    )
    normalized = normalize_build_request(shared)
    assert normalized == BuildRequest(tmp_path, max_sequence_length=8192, verbose=False)

    explicit = SharedBuildRequest(
        model_dir=tmp_path, output_path=tmp_path / "d1.bundle", family="d1",
        task="structured_decision", precision="bf16", max_sequence_length=1024, verbose=True,
    )
    assert normalize_build_request(explicit) == BuildRequest(tmp_path, max_sequence_length=1024, verbose=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"family": "other"},
        {"precision": "fp16"},
        {"task": "text_generation"},
        {"backend": "trt_rtx"},
        {"max_sequence_length": 255},
        {"max_sequence_length": 32769},
        {"image_height": 224},
        {"image_width": 224},
        {"video_num_frames": 4},
        {"max_batch_size": 2},
        {"tensor_parallel_size": 2},
        {"context_parallel_size": 2},
        {"quantization": "nvfp4"},
        {"fp32_layers": (0,)},
        {"dynamic_kv_cache": True},
        {"mtp_seq_len": 2},
    ],
)
def test_shared_build_request_rejects_unsupported_options(tmp_path, overrides):
    kwargs = dict(
        model_dir=tmp_path, output_path=tmp_path / "d1.bundle", family="d1",
        task="structured_decision", precision="bf16",
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        normalize_build_request(SharedBuildRequest(**kwargs))


def test_normalize_build_request_rejects_unknown_type():
    with pytest.raises(TypeError):
        normalize_build_request(object())


def test_build_bundle_honors_shared_graph_transform_and_rejects_duplicates(tmp_path, monkeypatch):
    import sys
    import types
    from contextlib import contextmanager

    from families.d1 import cli as d1_cli
    from tensorrt_model_connect import graph_transform as gt

    seen = []

    @contextmanager
    def record_transform(transform):
        seen.append(transform)
        yield

    def fake_transform(network, engine_index):
        return None

    def fake_build(request, writer):
        writer.set_header(family="d1", task="structured_decision", backend="trt")
        writer.add_bytes("stub.bin", b"ok")

    monkeypatch.setattr(gt, "graph_transform", record_transform)
    monkeypatch.setitem(sys.modules, "families.d1.model", types.SimpleNamespace(build=fake_build))
    shared = SharedBuildRequest(
        model_dir=tmp_path, output_path=tmp_path / "out.bundle", family="d1",
        task="structured_decision", precision="bf16", graph_transform=fake_transform,
    )
    d1_cli.build_bundle(shared, tmp_path / "out.bundle")
    assert seen == [fake_transform]

    with pytest.raises(ValueError, match="not both"):
        d1_cli.build_bundle(shared, tmp_path / "dup.bundle", transform=fake_transform)


# ---- checkpoint contract (standard library only) ------------------------------------------------


def _tokenizer():
    alphabet = contract._byte_alphabet()
    vocab = {symbol: index for index, symbol in enumerate(alphabet)}
    vocab["ab"] = len(vocab)
    return {
        "truncation": None,
        "padding": {
            "strategy": "BatchLongest",
            "direction": "Left",
            "pad_to_multiple_of": None,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "<|pad|>",
        },
        "added_tokens": [{"id": len(vocab), "content": "<|im_start|>", "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": contract.SPLIT_REGEX}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": [["a", "b"]]},
    }


def test_tokenizer_contract_accepts_the_release_layout():
    tokenizer = _tokenizer()
    assert contract.check_tokenizer(tokenizer, 1000) == {"<|im_start|>": 257}


def _set(path, value):
    def change(tokenizer):
        target = tokenizer
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return change


@pytest.mark.parametrize("change", [
    _set(("normalizer",), {"type": "NFC"}),
    _set(("truncation",), {"max_length": 8}),
    _set(("padding",), {"strategy": {"Fixed": 8}, "pad_to_multiple_of": None}),
    _set(("padding",), {"strategy": "BatchLongest", "pad_to_multiple_of": 8}),
    _set(("post_processor",), {"type": "TemplateProcessing"}),
    _set(("pre_tokenizer", "pretokenizers", 0, "pattern"), {"Regex": r"\s+"}),
    _set(("pre_tokenizer", "pretokenizers", 1, "add_prefix_space"), True),
    _set(("model", "ignore_merges"), False),
    _set(("model", "byte_fallback"), True),
    _set(("model", "dropout"), 0.1),
    _set(("model", "merges"), [["a", "b"], ["a", "b"]]),
    _set(("model", "merges"), [["a", "x"]]),
    _set(("model", "merges"), ["a b c"]),
    _set(("added_tokens", 0, "content"), ""),
    _set(("added_tokens", 0, "id"), 3),
    _set(("added_tokens", 0, "id"), True),
    _set(("added_tokens", 0, "lstrip"), True),
    _set(("added_tokens", 0, "id"), 5000),
    _set(("added_tokens", 0, "id"), 300),
])
def test_tokenizer_contract_refuses_what_the_runtime_does_not_implement(change):
    tokenizer = copy.deepcopy(_tokenizer())
    change(tokenizer)
    with pytest.raises(ValueError):
        contract.check_tokenizer(tokenizer, 1000)


def test_tokenizer_contract_needs_every_byte_symbol():
    tokenizer = _tokenizer()
    del tokenizer["model"]["vocab"][contract._byte_alphabet()[0]]
    tokenizer["model"]["vocab"] = {k: i for i, k in enumerate(tokenizer["model"]["vocab"])}
    with pytest.raises(ValueError):
        contract.check_tokenizer(tokenizer, 1000)


def test_tokenizer_contract_rejects_incomplete_padding():
    tokenizer = _tokenizer()
    del tokenizer["padding"]["direction"]
    with pytest.raises(ValueError, match="padding"):
        contract.check_tokenizer(tokenizer, 1000)


@pytest.mark.parametrize("merges", [["a b", ["b", "c"]], [["a", "b"], "b c"]])
def test_tokenizer_contract_rejects_mixed_merge_representations(merges):
    from tokenizers import Tokenizer as ReferenceTokenizer

    tokenizer = _tokenizer()
    tokenizer["model"]["vocab"]["bc"] = len(tokenizer["model"]["vocab"])
    tokenizer["added_tokens"][0]["id"] = len(tokenizer["model"]["vocab"])
    for homogeneous in (["a b", "b c"], [["a", "b"], ["b", "c"]]):
        tokenizer["model"]["merges"] = homogeneous
        ReferenceTokenizer.from_str(json.dumps(tokenizer))
        contract.check_tokenizer(tokenizer, 1000)
    tokenizer["model"]["merges"] = merges
    with pytest.raises(Exception):
        ReferenceTokenizer.from_str(json.dumps(tokenizer))
    with pytest.raises(ValueError, match="mix string and array"):
        contract.check_tokenizer(tokenizer, 1000)


@pytest.mark.gpu
def test_vision_attention_scales_scores_in_fp32():
    import tensorrt as trt
    import torch

    from families.d1.graph import Graph

    # Vision head_dim = 72 has scale = 72**-0.5 (not a power of two). Construct q, k, v so that
    # pre-rounding q * scale to BF16 shifts softmax scores compared to FP32 score scaling.
    head_dim = 72
    scale = head_dim**-0.5
    q = torch.full((1, 1, 2, head_dim), 1.0, dtype=torch.bfloat16)
    k = torch.zeros((1, 1, 2, head_dim), dtype=torch.bfloat16)
    k[0, 0, 0, :] = 1.0
    k[0, 0, 1, :] = 1.03125
    v = torch.zeros((1, 1, 2, head_dim), dtype=torch.bfloat16)
    v[0, 0, 0, 0] = -10.0
    v[0, 0, 1, 0] = 10.0
    scores_f32 = (q.float() @ k.float().transpose(-2, -1)) * scale
    probs_f32 = torch.softmax(scores_f32, dim=-1)
    expected = (probs_f32 @ v.float()).to(torch.bfloat16)
    probs_bf16 = (probs_f32.to(torch.bfloat16).float() @ v.float()).to(torch.bfloat16)
    q_prerounded = (q.float() * scale).to(torch.bfloat16)
    prerounded = (torch.softmax(q_prerounded.float() @ k.float().transpose(-2, -1), dim=-1) @ v.float()).to(
        torch.bfloat16
    )
    assert not torch.equal(expected, prerounded), "input must distinguish FP32 score scaling from pre-rounded q"
    assert not torch.equal(expected, probs_bf16), "input must distinguish FP32 probs@V from BF16 probs"

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, {})
    qi = network.add_input("q", trt.bfloat16, tuple(q.shape))
    ki = network.add_input("k", trt.bfloat16, tuple(k.shape))
    vi = network.add_input("v", trt.bfloat16, tuple(v.shape))
    out = g.attention(qi, ki, vi, scale, causal=False)
    out.name = "y"
    network.mark_output(out)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    qg, kg, vg = q.cuda().contiguous(), k.cuda().contiguous(), v.cuda().contiguous()
    yg = torch.empty_like(qg)
    for name, tensor in (("q", qg), ("k", kg), ("v", vg), ("y", yg)):
        context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.equal(yg.cpu(), expected), (float(yg.cpu()[0, 0, 0, 0]), float(expected[0, 0, 0, 0]))


@pytest.mark.gpu
def test_biased_linear_rounds_once_after_bias():
    import tensorrt as trt
    import torch

    from families.d1.graph import Graph

    # In BF16: 1.0 + 2^-9 rounds to 1.0, and 1.0 + 3*2^-10 also rounds to 1.0 if rounded
    # before adding the bias; kept in FP32 until after the bias, 1.0 + 5*2^-10 rounds to 1.0078125.
    x = torch.tensor([[1.0, 2.0**-9]], dtype=torch.bfloat16)
    weight = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
    bias = torch.tensor([3.0 * 2.0**-10], dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x.cuda(), weight.cuda(), bias.cuda()).cpu()
    double_rounded = ((x @ weight.T) + bias)
    assert float(expected) != float(double_rounded), "input must distinguish the two rounding orders"

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, {"proj.weight": weight, "proj.bias": bias})
    inp = network.add_input("x", trt.bfloat16, (1, 2))
    out = g.linear(inp, "proj", bias=True)
    out.name = "y"
    network.mark_output(out)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x_gpu = x.cuda().contiguous()
    y_gpu = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
    context.set_tensor_address("x", x_gpu.data_ptr())
    context.set_tensor_address("y", y_gpu.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.equal(y_gpu.cpu(), expected), (float(y_gpu.cpu()), float(expected), float(double_rounded))


@pytest.mark.parametrize("theta", [1e-100, 0.5, 1.0, 1e13, float("inf")])
def test_rope_theta_outside_the_float32_safe_range_is_refused(theta):
    with pytest.raises(ValueError, match="rope_theta"):
        contract.check_rope_theta(theta)


@pytest.mark.parametrize("length", [256, 511, 512, 8192, 32768])
def test_profiles_keep_the_optimum_inside_the_range(length):
    for low, optimum, high in contract.backbone_profile(length, 2048, 64).values():
        assert low[0] <= optimum[0] <= high[0]
    assert contract.backbone_profile(length, 2048, 64)["hidden_states"][2][0] == length


TEXT = {"model_type": "lfm2", "architectures": ["Lfm2ForCausalLM"], "hidden_size": 2048, "block_dim": 2048,
        "conv_dim": 2048, "num_hidden_layers": 4, "layer_types": ["conv", "full_attention", "conv", "conv"],
        "full_attn_idxs": None, "num_attention_heads": 32, "num_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 10752, "block_auto_adjust_ff_dim": False, "block_use_swiglu": True,
        "conv_bias": False, "use_pos_enc": True, "tie_word_embeddings": True, "output_softcap": 0.0,
        "conv_L_cache": 3, "norm_eps": 1e-05, "block_norm_eps": 1e-05,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}, "vocab_size": 128000,
        "max_position_embeddings": 32768}


def test_text_settings_accept_the_release_values():
    assert contract.text_settings(dict(TEXT))["rope_theta"] == 1e6
    assert contract.text_settings({**TEXT, "head_dim": 64, "block_ff_dim": 10752, "tie_embedding": True})[
        "intermediate_size"
    ] == 10752


@pytest.mark.parametrize(("changes", "field"), [
    ({"hidden_size": 1 << 17, "block_dim": 1 << 17, "conv_dim": 1 << 17}, "hidden_size"),
    ({"num_attention_heads": 2048, "num_heads": 2048}, "num_attention_heads"),
    ({"head_dim": None}, "head_dim"),
    ({"head_dim": 64.0}, "head_dim"),
    ({"block_ff_dim": 8192}, "block_ff_dim"),
    ({"block_ff_dim": None}, "block_ff_dim"),
    ({"tie_embedding": False}, "tie_embedding"),
    ({"tie_embedding": None}, "tie_embedding"),
    ({"vocab_size": (1 << 24) + 1}, "vocab_size"),
    ({"rope_parameters": {"rope_type": "default", "rope_theta": 1e-100}}, "rope_theta"),
    ({"norm_eps": 1e300, "block_norm_eps": 1e300}, "norm_eps"),
    ({"norm_eps": 1e-100, "block_norm_eps": 1e-100}, "norm_eps"),
])
def test_text_sizes_beyond_the_runtime_bounds_are_refused(changes, field):
    with pytest.raises(ValueError, match=field):
        contract.text_settings({**TEXT, **changes})


VISION = {"attention_dropout": 0.0, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
          "intermediate_size": 4304, "layer_norm_eps": 1e-06, "model_type": "siglip2_vision_model",
          "num_attention_heads": 16, "num_channels": 3, "num_hidden_layers": 27, "num_patches": 256,
          "patch_size": 16, "vision_use_head": False}


def test_vision_settings_accept_the_release_values():
    assert contract.vision_settings(dict(VISION))["layer_norm_eps"] == 1e-06


def test_vision_layer_count_is_bounded_before_tensor_map():
    with pytest.raises(ValueError, match="vision num_hidden_layers"):
        contract.vision_settings({**VISION, "num_hidden_layers": 10**9})


@pytest.mark.parametrize("eps", [1e300, 1e-100, 1e-40])
def test_epsilons_outside_normal_float32_are_refused(eps):
    """The engines hold epsilons as float32: 1e300 would be infinite there, 1e-100 zero, 1e-40 subnormal."""
    with pytest.raises(ValueError, match="layer_norm_eps"):
        contract.vision_settings({**VISION, "layer_norm_eps": eps})


def _cases():
    from families.d1.tests.test_e2e import _CASES

    return set(_CASES)


@pytest.mark.parametrize(("models", "testcases", "collected", "expected"), [
    (set(), set(), set(), None),
    ({"d1"}, set(), set(), None),
    ({"d1-3b"}, {"d1-3b-tiles"}, set(), {"d1-3b-tiles"}),
    ({"d1-3b-shapes"}, set(), set(), {"d1-3b-shapes"}),
    ({"other"}, {"other-case"}, set(), set()),
    (set(), {"other-case"}, {"other-case"}, set()),
    (set(), {"d1-3b-tiles"}, {"d1-3b-tiles"}, {"d1-3b-tiles"}),
    (set(), {"d1-3b-tiles", "other-case"}, {"other-case"}, set()),
])
def test_an_e2e_selection_is_the_intersection_of_its_filters(models, testcases, collected, expected):
    from families.d1.tests.test_e2e import _selected_cases

    assert _selected_cases(models, testcases, collected) == (_cases() if expected is None else expected)


@pytest.mark.parametrize(("models", "testcases", "collected"), [
    ({"d1-3b-shapes"}, {"d1-3b-tiles"}, set()),
    ({"d1"}, {"d1-3b-typo"}, set()),
    (set(), {"d1-3b-typo"}, set()),
    (set(), {"d1-3b-tiles"}, {"other-case"}),
])
def test_an_e2e_selection_that_names_no_case_fails(models, testcases, collected):
    from families.d1.tests.test_e2e import _selected_cases

    with pytest.raises(pytest.fail.Exception):
        _selected_cases(models, testcases, collected)


def test_decoder_head_dim_without_power_of_two_scale_is_refused():
    with pytest.raises(ValueError, match="power-of-two attention scale"):
        contract.text_settings({
            **TEXT, "hidden_size": 2560, "block_dim": 2560, "conv_dim": 2560,
            "num_attention_heads": 32, "num_heads": 32, "head_dim": 80,
        })


def test_check_tensors_refuses_duplicate_keys_and_float_shapes(tmp_path):
    import struct

    def write_safetensors(path, header_bytes):
        path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)

    dup = tmp_path / "dup.safetensors"
    write_safetensors(dup, b'{"a": {"dtype": "BF16", "shape": [2]}, "a": {"dtype": "BF16", "shape": [2]}}')
    with pytest.raises(ValueError, match="repeats a key"):
        contract.check_tensors(dup, {"a": (2,)})

    flt = tmp_path / "flt.safetensors"
    write_safetensors(flt, b'{"a": {"dtype": "BF16", "shape": [2.0]}}')
    with pytest.raises(ValueError, match="must be BF16"):
        contract.check_tensors(flt, {"a": (2,)})


@pytest.mark.parametrize("mutate", [
    lambda tok: tok["padding"].update(pad_id=1 << 32),
    lambda tok: tok["padding"].update(pad_type_id=1 << 32),
    lambda tok: tok["pre_tokenizer"]["pretokenizers"][1].update(trim_offsets="yes"),
    lambda tok: tok["pre_tokenizer"]["pretokenizers"][1].update(extra=True),
    lambda tok: tok["post_processor"].update(trim_offsets="no"),
    lambda tok: tok["post_processor"].pop("use_regex"),
])
def test_check_tokenizer_refuses_out_of_range_padding_and_malformed_bytelevel(mutate):
    tok = _tokenizer()
    mutate(tok)
    with pytest.raises(ValueError):
        contract.check_tokenizer(tok, 512)


def test_check_release_rejects_external_auto_map_extra_files_and_missing_entrypoints(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "other/repo--modeling_d1.D1Model"}}))
    with pytest.raises(ValueError, match="auto_map"):
        contract.check_release(tmp_path)

    (tmp_path / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling_d1.D1Model"}}))
    for name in RELEASE_FILES:
        (tmp_path / name).write_text("# stub\n")
    with pytest.raises(ValueError, match="lacks expected entrypoint"):
        contract.check_release(tmp_path)

    (tmp_path / "extra.py").write_text("# unexpected\n")
    with pytest.raises(ValueError, match="Python files differ"):
        contract.check_release(tmp_path)
