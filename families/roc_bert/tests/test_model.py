# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and TensorRT graph-parity tests for RoCBert configuration, weights, and numerics."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from families.roc_bert import checkpoint, config, graph, model
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant


def _tiny_config_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "model_type": "roc_bert",
        "architectures": ["RoCBertForPreTraining"],
        "vocab_size": 16,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "hidden_act": "gelu",
        "max_position_embeddings": 32,
        "type_vocab_size": 2,
        "pad_token_id": 0,
        "layer_norm_eps": 1e-12,
        "position_embedding_type": "absolute",
        "enable_pronunciation": True,
        "enable_shape": True,
        "pronunciation_embed_dim": 16,
        "pronunciation_vocab_size": 12,
        "shape_embed_dim": 8,
        "shape_vocab_size": 14,
        "concat_input": True,
        "tie_word_embeddings": True,
    }
    base.update(overrides)
    return base


def _write_tiny_tokenizer(root: Path, vocab_size: int = 16, *, crlf: bool = False) -> None:
    line_sep_char = chr(0x2028)
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "ba",
        "黎",
        "系",
        "法",
        "国",
        line_sep_char,
        f"##{line_sep_char}",
    ]
    while len(tokens) < vocab_size:
        tokens.append(f"tok_{len(tokens)}")
    ending = "\r\n" if crlf else "\n"
    (root / "vocab.txt").write_bytes((ending.join(tokens) + ending).encode("utf-8"))
    word_shape = {"": 0, "[PAD]": 0, "[UNK]": 2, "[MASK]": 1, "ba": 3, "黎": 4, "法": 5}
    word_pron = {"": 0, "[PAD]": 0, "[UNK]": 2, "[MASK]": 1, "ba": 6, "黎": 7, "法": 8}
    (root / "word_shape.json").write_text(
        json.dumps(word_shape, ensure_ascii=False), encoding="utf-8"
    )
    (root / "word_pronunciation.json").write_text(
        json.dumps(word_pron, ensure_ascii=False), encoding="utf-8"
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "RoCBertTokenizer",
                "do_basic_tokenize": True,
                "do_lower_case": True,
                "tokenize_chinese_chars": True,
                "strip_accents": None,
                "pad_token": "[PAD]",
                "unk_token": "[UNK]",
                "cls_token": "[CLS]",
                "sep_token": "[SEP]",
                "mask_token": "[MASK]",
            }
        ),
        encoding="utf-8",
    )


def _write_tiny_checkpoint(root: Path, **cfg_overrides: object):
    import torch
    from transformers import RoCBertConfig as HfRoCBertConfig, RoCBertForPreTraining

    cfg_dict = _tiny_config_dict(**cfg_overrides)
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    _write_tiny_tokenizer(root, vocab_size=int(cfg_dict["vocab_size"]), crlf=True)

    torch.manual_seed(20261208)
    hf_cfg = HfRoCBertConfig.from_dict(cfg_dict)
    hf_model = RoCBertForPreTraining(hf_cfg).eval()
    state = {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
    state["roc_bert.embeddings.position_ids"] = torch.arange(
        int(cfg_dict["max_position_embeddings"]), dtype=torch.int64
    ).unsqueeze(0)
    torch.save(state, root / "pytorch_model.bin")
    return hf_model


@contextmanager
def _disable_tf32():
    import torch

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@pytest.mark.parametrize(
    ("options", "exc_type", "pattern"),
    [
        ({"task": "text_continuation"}, ValueError, "supports only tasks"),
        ({"backend": "trt_rtx"}, ValueError, "trt backend"),
        ({"precision": "fp16"}, ValueError, "fp32"),
        ({"precision": "bf16"}, ValueError, "fp32"),
        ({"quantization": "fp8"}, ValueError, "quantization"),
        ({"fp32_layers": (0,)}, ValueError, "fp32_layers"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "dynamic_kv_cache"),
        ({"mtp_seq_len": 2}, ValueError, "MTP"),
        ({"max_batch_size": 2}, ValueError, "single-GPU"),
        ({"tensor_parallel_size": 2}, ValueError, "single-GPU"),
        ({"context_parallel_size": 2}, ValueError, "single-GPU"),
        ({"image_height": 224}, ValueError, "image or video"),
        ({"video_num_frames": 8}, ValueError, "image or video"),
    ],
)
def test_build_rejects_unsupported_request_options(tmp_path, options, exc_type, pattern):
    req = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "roc_bert",
        "masked_text_to_token_scores",
        "fp32",
    )
    with pytest.raises(exc_type, match=pattern):
        model.build(replace(req, **options), None)


def test_build_rejects_invalid_max_sequence_length(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_tiny_config_dict()), encoding="utf-8")
    req = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "roc_bert",
        "masked_text_to_token_scores",
        "fp32",
    )
    for bad in (0, 2, 33, True, 16.0):
        with pytest.raises(ValueError, match="max_sequence_length"):
            model.build(replace(req, max_sequence_length=bad), None)


def test_build_rejects_excessive_profile_tensor_volume_before_loading_weights(tmp_path):
    # 1. Dynamic attention score volume > INT32_MAX at max_sequence_length=8192.
    huge_cfg = _tiny_config_dict(
        hidden_size=64,
        num_attention_heads=64,
        max_position_embeddings=8192,
    )
    (tmp_path / "config.json").write_text(json.dumps(huge_cfg), encoding="utf-8")
    req = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "roc_bert",
        "masked_text_to_token_scores",
        "fp32",
    )
    with pytest.raises(ValueError, match="attention_scores volume"):
        model.build(req, None)

    # 2. Static constant table / projection volume > INT32_MAX even with a short max_sequence_length=4.
    huge_static = _tiny_config_dict(
        vocab_size=1 << 20,
        hidden_size=4096,
        num_attention_heads=16,
    )
    (tmp_path / "config.json").write_text(json.dumps(huge_static), encoding="utf-8")
    with pytest.raises(ValueError, match="word_embeddings_table volume"):
        config.load_config(tmp_path)

    huge_non_concat = _tiny_config_dict(
        vocab_size=16,
        hidden_size=46342,
        num_attention_heads=2,
        intermediate_size=16,
        concat_input=False,
        shape_embed_dim=46342,
        pronunciation_embed_dim=46342,
    )
    (tmp_path / "config.json").write_text(json.dumps(huge_non_concat), encoding="utf-8")
    with pytest.raises(ValueError, match="hidden_projection volume"):
        config.load_config(tmp_path)


def test_config_applies_roc_bert_defaults_when_omitted(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "roc_bert", "architectures": ["RoCBertForPreTraining"]}),
        encoding="utf-8",
    )
    parsed = config.load_config(tmp_path)
    assert parsed.vocab_size == 30522
    assert parsed.hidden_size == 768
    assert parsed.num_hidden_layers == 12
    assert parsed.pronunciation_vocab_size == 910
    assert parsed.shape_vocab_size == 24858
    assert parsed.concat_input is True
    assert parsed.tie_word_embeddings is True


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"model_type": "bert"}, "model_type"),
        ({"architectures": ["RoCBertModel"]}, "RoCBertForPreTraining"),
        ({"hidden_act": "relu"}, "hidden_act"),
        ({"position_embedding_type": "relative_key"}, "position_embedding_type"),
        ({"is_decoder": True}, "is_decoder"),
        ({"add_cross_attention": True}, "cross-attention"),
        ({"hidden_size": 16.0}, "hidden_size"),
        ({"hidden_size": True}, "hidden_size"),
        ({"num_attention_heads": 5}, "divisible"),
        ({"layer_norm_eps": 0.0}, "layer_norm_eps"),
        ({"layer_norm_eps": 10**400}, "layer_norm_eps"),
        ({"layer_norm_eps": 1e-45}, "underflows"),
        ({"layer_norm_eps": float("nan")}, "layer_norm_eps"),
        ({"pad_token_id": 16}, "pad_token_id"),
        ({"pad_token_id": 13, "pronunciation_vocab_size": 12}, "pronunciation_vocab_size"),
        ({"pad_token_id": 15, "shape_vocab_size": 14}, "shape_vocab_size"),
        ({"concat_input": "true"}, "concat_input"),
        ({"concat_input": False, "shape_embed_dim": 8}, "shape_embed_dim == hidden_size"),
        (
            {
                "concat_input": False,
                "shape_embed_dim": 16,
                "pronunciation_embed_dim": 8,
            },
            "pronunciation_embed_dim == hidden_size",
        ),
    ],
)
def test_config_rejects_invalid_values(tmp_path, overrides, pattern):
    payload = _tiny_config_dict(**overrides)
    (tmp_path / "config.json").write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        config.load_config(tmp_path)


def test_json_loader_rejects_duplicate_keys_and_raw_nuls(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        config.load_json_object(dup, "dup.json")

    nul = tmp_path / "nul.json"
    nul.write_bytes(b'{"a": 1}\x00')
    with pytest.raises(ValueError, match="NUL"):
        config.load_json_object(nul, "nul.json")


def test_tokenizer_preserves_crlf_and_unicode_line_separator_tokens(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_tiny_config_dict()), encoding="utf-8")
    _write_tiny_tokenizer(tmp_path, vocab_size=16, crlf=True)
    cfg = config.load_config(tmp_path)
    tok = config.load_tokenizer(tmp_path, cfg)
    assert len(tok.vocab) == 16
    assert chr(0x2028) in tok.vocab
    assert f"##{chr(0x2028)}" in tok.vocab
    assert all("\r" not in entry for entry in tok.vocab)


def test_tokenizer_rejects_unsupported_special_token_settings_and_bad_tables(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_tiny_config_dict()), encoding="utf-8")
    _write_tiny_tokenizer(tmp_path, vocab_size=16)
    cfg = config.load_config(tmp_path)

    # Non-canonical decimal key "00" in added_tokens_decoder is rejected.
    base_tok_cfg = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    for bad_patch, match in (
        ({"added_tokens_decoder": {"00": {"content": "[PAD]"}}}, "canonical decimal"),
        ({"added_tokens_decoder": None}, "mapping of AddedToken"),
        ({"added_tokens_decoder": {"0": "[PAD]"}}, "AddedToken object"),
        ({"added_tokens_decoder": {"0": {"content": "[PAD]", "lstrip": True}}}, "lstrip"),
        ({"additional_special_tokens": ["[EXTRA]"]}, "additional_special_tokens"),
        ({"extra_special_tokens": ["ba黎"]}, "extra_special_tokens"),
        ({"model_specific_tokens": ["ba黎"]}, "model_specific_tokens"),
        ({"model_specific_special_tokens": {"extra": "ba黎"}}, "model_specific_special_tokens"),
        ({"fast_tokenizer_files": ["tokenizer.v2.json"]}, "fast_tokenizer_files"),
        ({"bos_token": "[CLS]"}, "custom special token"),
        ({"split_special_tokens": True}, "split_special_tokens"),
        ({"do_split_on_punc": False}, "do_split_on_punc"),
        ({"mask_token": "[SEP]"}, "distinct"),
    ):
        patched = {**base_tok_cfg, **bad_patch}
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(patched), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            config.load_tokenizer(tmp_path, cfg)

    # Out-of-range shape ID is rejected.
    _write_tiny_tokenizer(tmp_path, vocab_size=16)
    (tmp_path / "word_shape.json").write_text(json.dumps({"[UNK]": 14}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        config.load_tokenizer(tmp_path, cfg)

    # Unsupported/malformed tokenizer.json or versioned fast tokenizer files are rejected.
    _write_tiny_tokenizer(tmp_path, vocab_size=16)
    for bad_fast, match in (
        ({"added_tokens": [{"id": 5, "content": "ba黎"}]}, "tokenizer.json added_tokens"),
        ({"added_tokens": None}, "requires an 'added_tokens' list"),
        (
            {
                "added_tokens": [
                    {"id": 0, "content": "[PAD]"},
                    {"id": 0, "content": "[PAD]"},
                ]
            },
            "repeats id 0",
        ),
    ):
        (tmp_path / "tokenizer.json").write_text(json.dumps(bad_fast), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            config.load_tokenizer(tmp_path, cfg)
    (tmp_path / "tokenizer.json").unlink()

    (tmp_path / "tokenizer.v2.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="versioned fast tokenizer file"):
        config.load_tokenizer(tmp_path, cfg)
    (tmp_path / "tokenizer.v2.json").unlink()

    # Overlong vocab.txt line (>4096 chars) and oversized vocab.txt abort immediately.
    _write_tiny_tokenizer(tmp_path, vocab_size=16)
    (tmp_path / "vocab.txt").write_text("x" * 5000 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds 4096 characters"):
        config.load_tokenizer(tmp_path, cfg)

    _write_tiny_tokenizer(tmp_path, vocab_size=20)
    with pytest.raises(ValueError, match="exceeds vocab_size=16"):
        config.load_tokenizer(tmp_path, cfg)


def test_checkpoint_validates_meta_without_reading_storage_payloads_and_rejects_corrupt_weights(
    tmp_path,
):
    import zipfile

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    _write_tiny_checkpoint(tmp_path)
    cfg = config.load_config(tmp_path)
    valid = checkpoint.load_weights(tmp_path, cfg)
    assert "cls.predictions.decoder.weight" in valid

    # Non-zip legacy .bin payload is rejected before reading archive contents.
    non_zip = tmp_path / "non_zip"
    non_zip.mkdir()
    (non_zip / "pytorch_model.bin").write_bytes(b"not-a-zip-archive")
    with pytest.raises(ValueError, match="zip serialization"):
        checkpoint.load_weights(non_zip, cfg)

    # Disallowed pickle opcode (EXT1), oversized LONG_BINPUT memo index, compressed ZIP member,
    # and disallowed pickle global inside data.pkl are all rejected upfront.
    ext_zip = tmp_path / "ext_zip"
    ext_zip.mkdir()
    with zipfile.ZipFile(
        ext_zip / "pytorch_model.bin", "w", compression=zipfile.ZIP_STORED
    ) as zout:
        zout.writestr("archive/data.pkl", b"\x80\x02\x82\x01.")
    with pytest.raises(ValueError, match="Disallowed pickle opcode"):
        checkpoint.load_weights(ext_zip, cfg)

    memo_zip = tmp_path / "memo_zip"
    memo_zip.mkdir()
    with zipfile.ZipFile(
        memo_zip / "pytorch_model.bin", "w", compression=zipfile.ZIP_STORED
    ) as zout:
        # PROTO 2, EMPTY_DICT, LONG_BINPUT 1_000_000_000, STOP
        zout.writestr("archive/data.pkl", b"\x80\x02}r\x00\xca\x9a;.")
    with pytest.raises(ValueError, match="memo index"):
        checkpoint.load_weights(memo_zip, cfg)

    deflated_zip = tmp_path / "deflated_zip"
    deflated_zip.mkdir()
    with zipfile.ZipFile(
        deflated_zip / "pytorch_model.bin", "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        zout.writestr("archive/data.pkl", b"\x80\x02}.")
    with pytest.raises(ValueError, match="ZIP_STORED"):
        checkpoint.load_weights(deflated_zip, cfg)

    evil_zip = tmp_path / "evil_zip"
    evil_zip.mkdir()
    with zipfile.ZipFile(
        evil_zip / "pytorch_model.bin", "w", compression=zipfile.ZIP_STORED
    ) as zout:
        zout.writestr("archive/data.pkl", b"cos\nsystem\n(S'echo hi'\ntR.")
    with pytest.raises(ValueError, match="Disallowed pickle|Malformed pickle"):
        checkpoint.load_weights(evil_zip, cfg)

    # Build a pytorch_model.bin whose pooler shape is wrong AND whose data/* payload blobs
    # are truncated to 0 bytes. Metadata validation rejects the wrong shape before reading blobs.
    raw = torch.load(tmp_path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    bad_shape = dict(raw)
    bad_shape["roc_bert.pooler.dense.weight"] = torch.ones(4, 4)
    full_bad = tmp_path / "full_bad.bin"
    torch.save(bad_shape, full_bad)
    with (
        zipfile.ZipFile(full_bad, "r") as zin,
        zipfile.ZipFile(
            tmp_path / "pytorch_model.bin", "w", compression=zipfile.ZIP_STORED
        ) as zout,
    ):
        for name in zin.namelist():
            zout.writestr(name, b"" if "/data/" in name else zin.read(name))

    with pytest.raises(ValueError, match="has shape"):
        checkpoint.load_weights(tmp_path, cfg)

    # Mismatched tied decoder.weight is rejected.
    bad = dict(raw)
    bad["cls.predictions.decoder.weight"] = bad["cls.predictions.decoder.weight"] + 1.0
    torch.save(bad, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="differs from tied"):
        checkpoint.load_weights(tmp_path, cfg)

    # Non-finite weight is rejected.
    bad2 = dict(raw)
    bad2["roc_bert.pooler.dense.bias"] = bad2["roc_bert.pooler.dense.bias"].clone()
    bad2["roc_bert.pooler.dense.bias"][0] = float("nan")
    torch.save(bad2, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="non-finite"):
        checkpoint.load_weights(tmp_path, cfg)

    # Extra encoder layer beyond config.num_hidden_layers is rejected.
    bad3 = dict(raw)
    bad3["roc_bert.encoder.layer.2.output.LayerNorm.weight"] = torch.ones(16)
    torch.save(bad3, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="encoder layers"):
        checkpoint.load_weights(tmp_path, cfg)

    # Malformed position_ids buffer shape is rejected during metadata validation.
    bad4 = dict(raw)
    bad4["roc_bert.embeddings.position_ids"] = torch.arange(5, dtype=torch.int64).unsqueeze(0)
    torch.save(bad4, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="position_ids"):
        checkpoint.load_weights(tmp_path, cfg)

    # Small tensor saved as a view of oversized backing storage is rejected before CPU load.
    oversized_view = dict(raw)
    huge_backing = torch.zeros(2048, 2048, dtype=torch.float32)
    oversized_view["roc_bert.pooler.dense.weight"] = huge_backing[:16, :16]
    torch.save(oversized_view, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="C-contiguous|backing storage"):
        checkpoint.load_weights(tmp_path, cfg)

    # Untied checkpoint (tie_word_embeddings=false) keeps distinct decoder.weight and decoder.bias.
    untied_dir = tmp_path / "untied"
    untied_dir.mkdir()
    _write_tiny_checkpoint(untied_dir, tie_word_embeddings=False)
    untied_raw = torch.load(untied_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    untied_raw["cls.predictions.bias"] = torch.zeros(16)
    untied_raw["cls.predictions.decoder.bias"] = torch.full((16,), 3.5)
    untied_raw["cls.predictions.decoder.weight"] = (
        untied_raw["roc_bert.embeddings.word_embeddings.weight"] + 0.25
    )
    torch.save(untied_raw, untied_dir / "pytorch_model.bin")
    untied_cfg = config.load_config(untied_dir)
    untied_weights = checkpoint.load_weights(untied_dir, untied_cfg)
    np.testing.assert_allclose(untied_weights["cls.predictions.decoder.bias"], 3.5)


def _run_trt_plan(
    plan: bytes,
    ids: list[int],
    shapes: list[int],
    prons: list[int],
    *,
    mask: list[int] | None = None,
    has_aux: int = 1,
):
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    n = len(ids)
    attn_mask = [1] * n if mask is None else mask
    t_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
    t_shapes = torch.tensor(shapes, dtype=torch.int32, device="cuda")
    t_prons = torch.tensor(prons, dtype=torch.int32, device="cuda")
    t_mask = torch.tensor(attn_mask, dtype=torch.int32, device="cuda")
    t_aux = torch.tensor([has_aux], dtype=torch.int32, device="cuda")

    for name in ("input_ids", "input_shape_ids", "input_pronunciation_ids", "attention_mask"):
        context.set_input_shape(name, (n,))

    out_logits = torch.empty(
        tuple(context.get_tensor_shape("prediction_logits")), dtype=torch.float32, device="cuda"
    )
    out_hidden = torch.empty(
        tuple(context.get_tensor_shape("last_hidden_state")), dtype=torch.float32, device="cuda"
    )
    out_pool = torch.empty(
        tuple(context.get_tensor_shape("pooler_output")), dtype=torch.float32, device="cuda"
    )

    context.set_tensor_address("input_ids", int(t_ids.data_ptr()))
    context.set_tensor_address("input_shape_ids", int(t_shapes.data_ptr()))
    context.set_tensor_address("input_pronunciation_ids", int(t_prons.data_ptr()))
    context.set_tensor_address("attention_mask", int(t_mask.data_ptr()))
    context.set_tensor_address("has_aux_ids", int(t_aux.data_ptr()))
    context.set_tensor_address("prediction_logits", int(out_logits.data_ptr()))
    context.set_tensor_address("last_hidden_state", int(out_hidden.data_ptr()))
    context.set_tensor_address("pooler_output", int(out_pool.data_ptr()))

    stream = torch.cuda.current_stream()
    ok = context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert ok
    return out_logits.cpu().numpy(), out_hidden.cpu().numpy(), out_pool.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
@pytest.mark.parametrize(
    "cfg_overrides",
    [
        {"concat_input": True, "enable_shape": True, "enable_pronunciation": True},
        {
            "concat_input": False,
            "shape_embed_dim": 16,
            "pronunciation_embed_dim": 16,
            "enable_shape": True,
            "enable_pronunciation": True,
        },
        {"concat_input": True, "tie_word_embeddings": False},
    ],
)
def test_trt_graph_matches_transformers_across_profile_lengths_and_raw_ids(tmp_path, cfg_overrides):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    from transformers import RoCBertForPreTraining

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT graph test")

    _write_tiny_checkpoint(tmp_path, **cfg_overrides)
    if not cfg_overrides.get("tie_word_embeddings", True):
        raw_sd = torch.load(tmp_path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        raw_sd["cls.predictions.bias"] = torch.zeros(16)
        raw_sd["cls.predictions.decoder.bias"] = torch.linspace(-2.0, 2.0, 16)
        raw_sd["cls.predictions.decoder.weight"] = (
            raw_sd["roc_bert.embeddings.word_embeddings.weight"] * 0.5 + 0.1
        )
        torch.save(raw_sd, tmp_path / "pytorch_model.bin")
    hf_model = RoCBertForPreTraining.from_pretrained(
        tmp_path,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    cfg = config.load_config(tmp_path)
    weights = checkpoint.load_weights(tmp_path, cfg)
    plan = graph.build_engine(cfg, weights, max_sequence_length=16)

    for length in (1, 7, 16):
        ids = [((i * 3 + 2) % (cfg.vocab_size - 1)) + 1 for i in range(length)]
        shapes = [(i * 5 + 1) % cfg.shape_vocab_size for i in range(length)]
        prons = [(i * 2 + 1) % cfg.pronunciation_vocab_size for i in range(length)]

        trt_logits, trt_hidden, trt_pool = _run_trt_plan(plan, ids, shapes, prons, has_aux=1)
        with _disable_tf32(), torch.no_grad():
            t_in = {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "input_shape_ids": torch.tensor([shapes], dtype=torch.long),
                "input_pronunciation_ids": torch.tensor([prons], dtype=torch.long),
            }
            base_out = hf_model.roc_bert(**t_in)
            mlm_out = hf_model(**t_in)

        np.testing.assert_allclose(trt_logits, mlm_out.logits[0].numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            trt_hidden, base_out.last_hidden_state[0].numpy(), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(trt_pool, base_out.pooler_output.numpy(), rtol=1e-5, atol=1e-5)

    # Verify raw-ID mode (has_aux=0, zeros for shape/pron) AND padded attention_mask parity
    # for both concat_input=True and concat_input=False!
    raw_ids = [2, 5, 4, 3, 0, 0]
    raw_mask = [1, 1, 1, 1, 0, 0]
    trt_raw_logits, trt_raw_hidden, trt_raw_pool = _run_trt_plan(
        plan, raw_ids, [0] * 6, [0] * 6, mask=raw_mask, has_aux=0
    )
    with _disable_tf32(), torch.no_grad():
        raw_in = {
            "input_ids": torch.tensor([raw_ids], dtype=torch.long),
            "attention_mask": torch.tensor([raw_mask], dtype=torch.long),
        }
        ref_raw_base = hf_model.roc_bert(**raw_in)
        ref_raw_mlm = hf_model(**raw_in)
    np.testing.assert_allclose(trt_raw_logits, ref_raw_mlm.logits[0].numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        trt_raw_hidden, ref_raw_base.last_hidden_state[0].numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        trt_raw_pool, ref_raw_base.pooler_output.numpy(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_centered_layernorm_and_tf32_off_prevent_cancellation(tmp_path):
    """Large constant mean shift (1e4) + tiny signal (1e-2) breaks naive E[x^2]-E[x]^2 LayerNorm and TF32."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT precision regression test")

    hf_model = _write_tiny_checkpoint(tmp_path, num_hidden_layers=1)
    with torch.no_grad():
        hf_model.roc_bert.embeddings.map_inputs_layer.bias.fill_(1.0e4)
        hf_model.roc_bert.embeddings.map_inputs_layer.bias[0] += 3.0e-2
        hf_model.roc_bert.embeddings.map_inputs_layer.bias[1] -= 3.0e-2
        state = {k: v.detach().clone() for k, v in hf_model.state_dict().items()}
        torch.save(state, tmp_path / "pytorch_model.bin")

    cfg = config.load_config(tmp_path)
    weights = checkpoint.load_weights(tmp_path, cfg)
    plan = graph.build_engine(cfg, weights, max_sequence_length=8)

    ids = [2, 5, 6, 4, 3]
    shapes = [2, 3, 4, 1, 2]
    prons = [2, 6, 7, 1, 2]
    trt_logits, trt_hidden, _ = _run_trt_plan(plan, ids, shapes, prons, has_aux=1)

    with _disable_tf32(), torch.no_grad():
        t_in = {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "input_shape_ids": torch.tensor([shapes], dtype=torch.long),
            "input_pronunciation_ids": torch.tensor([prons], dtype=torch.long),
        }
        ref_hidden = hf_model.roc_bert(**t_in).last_hidden_state[0].numpy()
        ref_logits = hf_model(**t_in).logits[0].numpy()

    assert np.isfinite(trt_hidden).all() and np.isfinite(trt_logits).all()
    np.testing.assert_allclose(trt_hidden, ref_hidden, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(trt_logits, ref_logits, rtol=1e-4, atol=1e-4)

    # Incompatible graph_transform renaming an output is caught before bundle publication.
    from tensorrt_model_connect.graph_transform import graph_transform

    def rename_output(network, _idx):
        network.get_output(0).name = "wrong_logits_name"

    with graph_transform(rename_output), pytest.raises(ValueError, match="invalid output"):
        graph.build_engine(cfg, weights, max_sequence_length=8)
