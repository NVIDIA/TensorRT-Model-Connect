# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ERNIE configuration, tokenizer, and weight validation."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.ernie import model
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _base_config() -> dict[str, object]:
    return {
        "model_type": "ernie",
        "architectures": ["ErnieModel"],
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "type_vocab_size": 4,
        "use_task_id": True,
        "task_type_vocab_size": 3,
        "vocab_size": 32,
    }


def _base_tokenizer() -> dict[str, object]:
    return {
        "version": "1.0",
        "added_tokens": [
            {
                "id": 0,
                "content": "[PAD]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "[CLS]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "[SEP]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 10,
                "content": "[UNK]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]},
            },
        },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[PAD]": 0,
                "[CLS]": 1,
                "[SEP]": 2,
                "hello": 5,
                "[UNK]": 10,
            },
        },
    }


@pytest.mark.parametrize(
    ("options", "exc_type", "error"),
    [
        ({"task": "text_continuation"}, ValueError, "task"),
        ({"backend": "trt_rtx"}, ValueError, "trt backend"),
        ({"precision": "bf16"}, ValueError, "fp16 or fp32 precision"),
        ({"precision": "int8"}, ValueError, "fp16 or fp32 precision"),
        ({"quantization": "fp8"}, ValueError, "quantization"),
        ({"fp32_layers": (0,)}, ValueError, "per-layer"),
        ({"max_batch_size": 2}, ValueError, "parallel"),
        ({"tensor_parallel_size": 2}, ValueError, "parallel"),
        ({"context_parallel_size": 2}, ValueError, "parallel"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"image_height": 224}, ValueError, "media"),
        ({"mtp_seq_len": 2}, ValueError, "speculative"),
    ],
)
def test_rejects_unsupported_build_modes(tmp_path, options, exc_type, error):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "ernie", "text_to_embedding", "fp32"
    )
    with pytest.raises(exc_type, match=error):
        model.build(replace(request, **options), None)


def test_rejects_invalid_max_sequence_length(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "ernie", "text_to_embedding", "fp32"
    )
    for bad in (1, 65, True):
        with pytest.raises(ValueError, match="max_sequence_length"):
            model.build(replace(request, max_sequence_length=bad), None)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"model_type": "bert"}, "model_type"),
        ({"architectures": ["ErnieForMaskedLM"]}, "ErnieModel"),
        ({"hidden_act": "relu"}, "hidden_act"),
        ({"position_embedding_type": "relative_key"}, "absolute"),
        ({"is_decoder": True}, "is_decoder"),
        ({"add_cross_attention": True}, "cross-attention"),
        ({"hidden_size": 16.0}, "hidden_size"),
        ({"hidden_size": True}, "hidden_size"),
        ({"num_attention_heads": 3}, "divisible"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": 1e-45}, "underflows"),
        ({"pad_token_id": 32}, "pad_token_id"),
        ({"use_task_id": "yes"}, "use_task_id"),
        ({"use_task_id": True, "task_type_vocab_size": 0}, "task_type_vocab_size"),
    ],
)
def test_config_validation_rejects_invalid_fields(tmp_path, overrides, error):
    cfg = _base_config()
    cfg.update(overrides)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        model._read_config(tmp_path)


def test_config_rejects_duplicate_json_keys(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"ernie","model_type":"ernie"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate"):
        model._read_config(tmp_path)


def test_sentence_transformer_metadata_validation(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    (tmp_path / "modules.json").write_text(
        json.dumps(
            [
                {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            ]
        ),
        encoding="utf-8",
    )
    pooling = tmp_path / "1_Pooling"
    pooling.mkdir()
    (pooling / "config.json").write_text(
        json.dumps(
            {
                "word_embedding_dimension": 16,
                "pooling_mode_cls_token": False,
                "pooling_mode_mean_tokens": True,
                "pooling_mode_max_tokens": False,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": 48, "do_lower_case": False}), encoding="utf-8"
    )
    cfg = model._read_config(tmp_path)
    assert cfg.default_max_sequence_length == 48

    (tmp_path / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": 48, "do_lower_case": True}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="do_lower_case"):
        model._read_config(tmp_path)
    (tmp_path / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": 48, "do_lower_case": False}), encoding="utf-8"
    )

    (pooling / "config.json").write_text(
        json.dumps(
            {
                "word_embedding_dimension": 16,
                "pooling_mode_cls_token": True,
                "pooling_mode_mean_tokens": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pooling_mode_cls_token"):
        model._read_config(tmp_path)

    (tmp_path / "modules.json").write_text(
        json.dumps(
            [
                {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
                {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Transformer, Pooling"):
        model._read_config(tmp_path)


def test_tokenizer_validation_handles_sparse_ids_and_rejects_bad_contracts():
    tok = _base_tokenizer()
    assert model._validate_tokenizer_json(tok, vocab_size=32) == (1, 2)

    bert_pp = _base_tokenizer()
    bert_pp["post_processor"] = {"type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2]}
    assert model._validate_tokenizer_json(bert_pp, vocab_size=32) == (1, 2)

    dup = _base_tokenizer()
    dup["model"]["vocab"]["world"] = 5
    with pytest.raises(ValueError, match="duplicate token id"):
        model._validate_tokenizer_json(dup, vocab_size=32)

    oob = _base_tokenizer()
    oob["model"]["vocab"]["world"] = 32
    with pytest.raises(ValueError, match="vocab id"):
        model._validate_tokenizer_json(oob, vocab_size=32)

    bad_flag = _base_tokenizer()
    bad_flag["added_tokens"][0]["lstrip"] = True
    with pytest.raises(ValueError, match="unsupported matching flags"):
        model._validate_tokenizer_json(bad_flag, vocab_size=32)

    norm_added = _base_tokenizer()
    norm_added["added_tokens"][0]["normalized"] = True
    with pytest.raises(ValueError, match="unsupported matching flags"):
        model._validate_tokenizer_json(norm_added, vocab_size=32)

    huge_limit = _base_tokenizer()
    huge_limit["model"]["max_input_chars_per_word"] = 1025
    with pytest.raises(ValueError, match="max_input_chars_per_word"):
        model._validate_tokenizer_json(huge_limit, vocab_size=32)

    for bad_type_id in (False, 0.0):
        bad_pp = _base_tokenizer()
        bad_pp["post_processor"]["single"][1]["Sequence"]["type_id"] = bad_type_id
        with pytest.raises(ValueError, match="TemplateProcessing"):
            model._validate_tokenizer_json(bad_pp, vocab_size=32)

    multi_op_pp = _base_tokenizer()
    multi_op_pp["post_processor"]["single"][0]["Sequence"] = {"id": "A", "type_id": 0}
    with pytest.raises(ValueError, match="TemplateProcessing"):
        model._validate_tokenizer_json(multi_op_pp, vocab_size=32)

    empty_key_pp = _base_tokenizer()
    empty_key_pp["post_processor"]["single"][0]["SpecialToken"]["id"] = ""
    empty_key_pp["post_processor"]["special_tokens"][""] = {"id": "", "ids": [1], "tokens": [""]}
    with pytest.raises(ValueError, match="TemplateProcessing"):
        model._validate_tokenizer_json(empty_key_pp, vocab_size=32)

    added_only_unk = _base_tokenizer()
    del added_only_unk["model"]["vocab"]["[UNK]"]
    added_only_unk["added_tokens"][3]["id"] = len(added_only_unk["model"]["vocab"])
    with pytest.raises(ValueError, match="unk_token"):
        model._validate_tokenizer_json(added_only_unk, vocab_size=32)

    bad_added_seq = _base_tokenizer()
    bad_added_seq["added_tokens"].append(
        {
            "id": 20,
            "content": "extra",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        }
    )
    with pytest.raises(ValueError, match="sequential id"):
        model._validate_tokenizer_json(bad_added_seq, vocab_size=32)

    bad_ver = _base_tokenizer()
    bad_ver["version"] = "2.0"
    with pytest.raises(ValueError, match="version"):
        model._validate_tokenizer_json(bad_ver, vocab_size=32)


@pytest.mark.parametrize(
    ("tensor", "error"),
    [
        (np.zeros((4, 8), dtype=np.float16), "F32"),
        (np.zeros((8, 4), dtype=np.float32), "shape"),
        (np.full((4, 8), np.nan, dtype=np.float32), "non-finite"),
    ],
)
def test_weight_store_validates_dtype_shape_and_finiteness(tmp_path, tensor, error):
    save_file(
        {
            "embeddings.word_embeddings.weight": np.zeros((4, 8), dtype=np.float32),
            "pooler.dense.weight": tensor,
        },
        tmp_path / "model.safetensors",
    )
    with ExitStack() as stack:
        store = model._WeightStore.open(stack, tmp_path)
        with pytest.raises(ValueError, match=error):
            store.read_fp32("pooler.dense.weight", (4, 8))


def test_weight_store_supports_ernie_prefix_and_rejects_mixed(tmp_path):
    save_file(
        {"ernie.embeddings.word_embeddings.weight": np.ones((4, 8), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )
    with ExitStack() as stack:
        store = model._WeightStore.open(stack, tmp_path)
        arr = store.read_fp32("embeddings.word_embeddings.weight", (4, 8))
        assert arr.shape == (4, 8)

    save_file(
        {
            "embeddings.word_embeddings.weight": np.ones((4, 8), dtype=np.float32),
            "ernie.embeddings.word_embeddings.weight": np.ones((4, 8), dtype=np.float32),
        },
        tmp_path / "model.safetensors",
    )
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="mixes"):
            model._WeightStore.open(stack, tmp_path)


def test_weight_store_enforces_sharded_index_mapping(tmp_path):
    save_file({"other.weight": np.ones((4, 8), dtype=np.float32)}, tmp_path / "shard_a.safetensors")
    save_file(
        {"embeddings.word_embeddings.weight": np.ones((4, 8), dtype=np.float32)},
        tmp_path / "shard_b.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embeddings.word_embeddings.weight": "shard_b.safetensors",
                    "other.weight": "shard_a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with ExitStack() as stack:
        store = model._WeightStore.open(stack, tmp_path)
        assert store.read_fp32("embeddings.word_embeddings.weight", (4, 8)).shape == (4, 8)

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embeddings.word_embeddings.weight": "shard_a.safetensors",
                    "other.weight": "shard_b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with ExitStack() as stack:
        with pytest.raises(ValueError, match="does not contain it"):
            model._WeightStore.open(stack, tmp_path)


def test_build_packages_exact_validated_tokenizer_bytes(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_base_config()), encoding="utf-8")
    tok_path = tmp_path / "tokenizer.json"
    original_bytes = json.dumps(_base_tokenizer()).encode("utf-8")
    tok_path.write_bytes(original_bytes)
    save_file(
        {"embeddings.word_embeddings.weight": np.zeros((32, 16), dtype=np.float32)},
        tmp_path / "model.safetensors",
    )

    def _mutate_during_engine_build(cfg, weights, max_length, verbose, precision, fp8_scales):
        mutated = _base_tokenizer()
        mutated["post_processor"]["special_tokens"]["[CLS]"]["ids"] = [5]
        tok_path.write_bytes(json.dumps(mutated).encode("utf-8"))
        return b"fake-plan"

    monkeypatch.setattr(model, "_build_engine", _mutate_during_engine_build)

    class _Recorder:
        def __init__(self):
            self.sections: dict[str, object] = {}

        def set_header(self, **kwargs):
            pass

        def add_bytes(self, name, data):
            self.sections[name] = data

        def add_json(self, name, data):
            self.sections[name] = data

    writer = _Recorder()
    req = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "ernie", "text_to_embedding", "fp32", max_sequence_length=16
    )
    model.build(req, writer)
    assert writer.sections["tokenizer.json"] == original_bytes
    assert writer.sections["runtime.json"]["cls_token_id"] == 1


@pytest.mark.gpu
@covers_variant(precision="fp32")
@pytest.mark.parametrize("use_task_id", [True, False])
def test_tiny_ernie_trt_matches_pytorch_with_and_without_task_id(tmp_path, use_task_id):
    _check_tiny_engine(tmp_path, use_task_id, "fp32", tolerance=(1e-4, 1e-5))


@pytest.mark.gpu
@covers_variant(precision="fp16")
@pytest.mark.parametrize("use_task_id", [True, False])
def test_tiny_ernie_fp16_trt_matches_pytorch(tmp_path, use_task_id):
    _check_tiny_engine(tmp_path, use_task_id, "fp16", tolerance=(1e-2, 1e-2))


def _check_tiny_engine(tmp_path, use_task_id, precision, tolerance):
    import tensorrt as trt
    import torch
    from transformers import ErnieConfig as HfErnieConfig
    from transformers import ErnieModel

    assert torch.cuda.is_available(), "GPU test requires CUDA"
    torch.manual_seed(42)
    cfg = _base_config()
    cfg["use_task_id"] = use_task_id
    if not use_task_id:
        cfg.pop("task_type_vocab_size")
    ckpt_dir = tmp_path / f"ckpt_{use_task_id}"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(_base_tokenizer()), encoding="utf-8")

    hf_cfg = HfErnieConfig(**cfg)
    ref_model = ErnieModel(hf_cfg).eval()
    state = {k: v.detach().cpu().numpy() for k, v in ref_model.state_dict().items()}
    save_file(state, ckpt_dir / "model.safetensors")

    bundle_path = tmp_path / f"ernie_{use_task_id}.bundle"
    req = BuildRequest(
        model_dir=ckpt_dir,
        output_path=bundle_path,
        family="ernie",
        task="text_to_embedding",
        precision=precision,
        max_sequence_length=16,
    )

    class _MemoryWriter:
        def __init__(self):
            self.header = None
            self.sections: dict[str, object] = {}

        def set_header(self, *, family: str, task: str, backend: str) -> None:
            self.header = (family, task, backend)

        def add_bytes(self, name: str, data: bytes) -> None:
            self.sections[name] = data

        def add_json(self, name: str, data: dict) -> None:
            self.sections[name] = data

    writer = _MemoryWriter()
    model.build(req, writer)
    assert writer.header == ("ernie", "text_to_embedding", "trt")
    assert writer.sections["runtime.json"]["use_task_id"] is use_task_id
    assert writer.sections["runtime.json"]["precision"] == precision

    plan_bytes = writer.sections["engine.plan"]
    assert isinstance(plan_bytes, bytes)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan_bytes)
    assert engine is not None
    context = engine.create_execution_context()

    ids_np = np.array([1, 5, 10, 2], dtype=np.int32)
    ids_gpu = torch.tensor(ids_np, dtype=torch.int32, device="cuda")
    hidden_gpu = torch.empty((len(ids_np), cfg["hidden_size"]), dtype=torch.float32, device="cuda")
    pool_gpu = torch.empty((1, cfg["hidden_size"]), dtype=torch.float32, device="cuda")

    assert context.set_input_shape("input_ids", (len(ids_np),))
    context.set_tensor_address("input_ids", ids_gpu.data_ptr())
    context.set_tensor_address("last_hidden_state", hidden_gpu.data_ptr())
    context.set_tensor_address("pooler_output", pool_gpu.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode():
            out = ref_model(input_ids=torch.tensor([ids_np.tolist()], dtype=torch.long))
            ref_hidden = out.last_hidden_state[0].numpy()
            ref_pool = out.pooler_output[0].numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn

    rtol, atol = tolerance
    np.testing.assert_allclose(hidden_gpu.cpu().numpy(), ref_hidden, rtol=rtol, atol=atol)
    np.testing.assert_allclose(pool_gpu[0].cpu().numpy(), ref_pool, rtol=rtol, atol=atol)
