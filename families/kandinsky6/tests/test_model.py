# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Kandinsky 6 configuration, checkpoint headers, CLI, and builders."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from families.kandinsky6 import checkpoint, model, vae_builder

FAMILY_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> None:
    dtype_bytes = {"BF16": 2, "F32": 4}
    header: dict[str, dict] = {}
    offset = 0
    for name, (dt, shape) in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        span = numel * dtype_bytes[dt]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + span]}
        offset += span
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw_hdr)))
        handle.write(raw_hdr)
        handle.write(b"\x00" * offset)


def _byte_level_vocab() -> dict[str, int]:
    extra = 256
    syms: list[str] = []
    for b in range(256):
        vis = (33 <= b <= 126) or (161 <= b <= 172) or (b >= 174)
        cp = b if vis else extra
        if not vis:
            extra += 1
        syms.append(chr(cp))
    return {sym: idx for idx, sym in enumerate(sorted(syms))}


def test_strict_json_rejects_duplicates_nul_and_type_coercion(tmp_path: Path) -> None:
    dup = tmp_path / "dup.json"
    dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        checkpoint.read_strict_json(dup)

    huge_flt = tmp_path / "huge_float.json"
    huge_flt.write_text('{"x": 1e400}', encoding="utf-8")
    with pytest.raises(ValueError, match="Overflowing JSON float"):
        checkpoint.read_strict_json(huge_flt)

    nul = tmp_path / "nul.json"
    nul.write_bytes(b'{"a": 1}\x00')
    with pytest.raises(ValueError, match="NUL"):
        checkpoint.read_strict_json(nul)

    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        checkpoint.read_strict_json(nan_file)

    assert checkpoint.require_int({"k": 8}, "k", minimum=1, maximum=16) == 8
    assert checkpoint.require_int({}, "k", default=4) == 4
    for bad in ({"k": None}, {"k": True}, {"k": 8.0}, {"k": "8"}, {"k": 0}):
        with pytest.raises(ValueError):
            checkpoint.require_int(bad, "k", default=4, minimum=1, maximum=16)

    for bad_bool in ({"b": None}, {"b": 1}, {"b": "true"}):
        with pytest.raises(ValueError):
            checkpoint.require_bool(bad_bool, "b", default=False)

    # Float32 overflow is rejected before conversion even if float64 is finite.
    with pytest.raises(ValueError, match="float32"):
        checkpoint.require_float({"x": 1e300}, "x")


def test_vae_temporal_tile_planner() -> None:
    # <= 4 latent frames runs single direct decode
    assert vae_builder.required_decoder_tile_lengths(1) == [1]
    assert vae_builder.required_decoder_tile_lengths(3) == [3]
    assert vae_builder.required_decoder_tile_lengths(4) == [4]
    # 31 latent frames (121 video frames): tiles at 0..24 have length 5, tile at 27 has length 4,
    # and trailing 1-frame tile at 30 drops frame 0 so it needs no engine.
    assert vae_builder.required_decoder_tile_lengths(31) == [5, 4]
    # 7 latent frames (25 video frames): start=0 -> 5, start=3 -> 4, start=6 -> 1 (skipped).
    assert vae_builder.required_decoder_tile_lengths(7) == [5, 4]


def test_build_request_guardrails_reject_unsupported_options(tmp_path: Path) -> None:
    base = dict(
        model_dir=tmp_path,
        backend="trt",
        task="text_to_audio_video",
        precision="bf16",
        quantization=None,
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        dynamic_kv_cache=False,
        fp32_layers=(),
        mtp_seq_len=None,
    )
    bad_cases = [
        ({"backend": "rtx"}, ValueError),
        ({"task": "text_to_video"}, ValueError),
        ({"precision": "fp16"}, NotImplementedError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"mtp_seq_len": 2}, NotImplementedError),
        ({"graph_transform": lambda g: g}, NotImplementedError),
    ]
    for override, exc_type in bad_cases:
        req = SimpleNamespace(**{**base, **override})
        with pytest.raises(exc_type):
            model.build(req, SimpleNamespace())

    # 40 GiB cumulative section budget in `model.build` counts metadata + 4 MiB provenance before plans!
    from contextlib import nullcontext
    import sys

    dummy_ckpt = checkpoint.Kandinsky6Checkpoint(
        root=tmp_path,
        qwen=checkpoint.QwenTextConfig(
            152064, 3584, 18944, 4, 28, 4, 128, 1e-6, 1e6, (16, 24, 24), False, 151645, 151643
        ),
        clip=checkpoint.ClipTextConfig(49408, 768, 3072, 2, 12, 64, 77, 1e-5, 49406, 49407, 49407),
        transformer=checkpoint.TransformerConfig(
            16,
            160,
            3584,
            768,
            512,
            (1, 2, 2),
            2048,
            5120,
            2,
            4,
            (32, 48, 48),
            True,
            20,
            200,
            1536,
            512,
            4096,
            (64, 32, 32),
            1.0,
            (1.0, 2.0, 2.0),
            True,
            True,
            True,
            4,
        ),
        vae=checkpoint.VideoVaeConfig(3, 3, 16, (128, 256, 512, 512), 2, 32, 0.476986, 8, 4, True),
        audio_vae=checkpoint.AudioVaeConfig(20, 128, 128, (1, 2, 4), 2, 44100, 512, 0.417),
        vocoder=checkpoint.VocoderConfig(
            128, 1536, (8, 8, 2, 2, 2), (16, 16, 4, 4, 4), (3, 7, 11), ((1, 3, 5),) * 3
        ),
        scheduler=checkpoint.PiflowConfig(1000, 5.0, 10, 1e-6, 0.5, 128),
    )
    fake_stores = {
        k: SimpleNamespace(open_readers=lambda _s: None)
        for k in ("text_encoder", "text_encoder_2", "transformer", "vae", "audio_vae", "vocoder")
    }

    save_calls = 0
    plan_sz_ref = [8 * (1 << 30) - 256 * 1024]

    class _FakeGraph:
        def __init__(self, _store, _logger, *, opt_level: int = 2) -> None:
            self.opt_level = opt_level

        def save(self, _stream) -> int:
            nonlocal save_calls
            save_calls += 1
            return plan_sz_ref[0]

    class _FakeWriter:
        def set_header(self, **_kw) -> None:
            pass

        def record_build(self, _req) -> None:
            pass

        def open_section(self, _name: str):
            return nullcontext(SimpleNamespace())

        def add_bytes(self, _name: str, _data: bytes) -> None:
            pass

    class _FakeTrtLogger:
        VERBOSE = 1
        WARNING = 2

        def __init__(self, _lvl: int) -> None:
            pass

    fake_trt = SimpleNamespace(Logger=_FakeTrtLogger)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "tensorrt", fake_trt)
        mp.setattr(
            model,
            "load_and_validate_checkpoint",
            lambda _d: (dummy_ckpt, fake_stores, b"q" * (1 << 20), b"c" * (1 << 20)),
        )
        mp.setattr(model, "Graph", _FakeGraph)
        mp.setattr(model.text_builder, "populate_qwen_embed", lambda *_a, **_k: None)
        mp.setattr(model.text_builder, "populate_qwen_chunk", lambda *_a, **_k: None)
        mp.setattr(model.text_builder, "populate_clip_encoder", lambda *_a, **_k: None)
        mp.setattr(model.transformer_builder, "populate_dit_text", lambda *_a, **_k: None)
        mp.setattr(model.transformer_builder, "populate_dit_input", lambda *_a, **_k: None)
        mp.setattr(model.transformer_builder, "populate_dit_block_chunk", lambda *_a, **_k: None)
        mp.setattr(model.transformer_builder, "populate_dit_output", lambda *_a, **_k: None)
        mp.setattr(model.vae_builder, "populate_vae_image_encoder", lambda *_a, **_k: None)
        mp.setattr(model.vae_builder, "populate_vae_decoder_tile", lambda *_a, **_k: None)
        mp.setattr(model.audio_builder, "populate_audio_vae_decoder", lambda *_a, **_k: None)
        mp.setattr(model.audio_builder, "populate_vocoder_pre_and_stage", lambda *_a, **_k: None)
        valid_req = SimpleNamespace(
            **{
                **base,
                "verbose": False,
                "image_height": 288,
                "image_width": 512,
                "video_num_frames": 25,
                "max_sequence_length": 128,
            }
        )
        # 5 plans * (8 GiB - 512 KiB) < 40 GiB of plans alone, yet with 2 MiB tokenizers + 4 MiB
        # provenance reserve it exceeds 40 GiB on the 5th plan (whereas old code ran a 6th plan)!
        with pytest.raises(RuntimeError, match="Cumulative bundle section bytes"):
            model.build(valid_req, _FakeWriter())
        assert save_calls == 5

        # Budget-fitting plans complete all sections cleanly
        save_calls = 0
        plan_sz_ref[0] = 1024
        model.build(valid_req, _FakeWriter())
        assert save_calls > 5


def test_safetensors_store_detects_truncated_and_mismatched_shards(tmp_path: Path) -> None:
    comp = tmp_path / "comp"
    _write_minimal_safetensors(comp / "model.safetensors", {"w": ("BF16", (4, 8))})
    store = checkpoint.SafetensorsStore(comp)
    assert store.require("w", (4, 8)) == ("BF16", (4, 8))
    with pytest.raises(ValueError, match="shape mismatch"):
        store.require("w", (4, 4))
    with pytest.raises(ValueError, match="Missing checkpoint tensor"):
        store.require("missing", (4, 8))

    # Index mismatch must fail
    (comp / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "other.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="index mismatch"):
        checkpoint.SafetensorsStore(comp)

    # Trailing payload bytes in safetensors shard must fail
    trail = tmp_path / "trail"
    _write_minimal_safetensors(trail / "model.safetensors", {"w": ("BF16", (4, 8))})
    with (trail / "model.safetensors").open("ab") as fh:
        fh.write(b"\x00")
    with pytest.raises(ValueError, match="Non-contiguous or trailing"):
        checkpoint.SafetensorsStore(trail)

    # Huge dimension list must fail immediately via span-bounded product without slow bigint multiplication,
    # while a zero-volume tensor with matching `[0, 0]` offsets remains accepted alongside a valid tensor!
    huge_dir = tmp_path / "huge_dims"
    huge_dir.mkdir()
    huge_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [0, 10**18], "data_offsets": [0, 0]},
            "huge": {"dtype": "BF16", "shape": [10**18] * 64, "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    import struct

    (huge_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(huge_hdr)) + huge_hdr + b"\x00" * 8
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            checkpoint.math,
            "prod",
            lambda _it: (_ for _ in ()).throw(AssertionError("unbounded math.prod called")),
        )
        with pytest.raises(ValueError, match="Byte span mismatch"):
            checkpoint.SafetensorsStore(huge_dir)

    zero_ok = tmp_path / "zero_ok"
    zero_ok.mkdir()
    zero_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [0, 16], "data_offsets": [0, 0]},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    (zero_ok / "model.safetensors").write_bytes(
        struct.pack("<Q", len(zero_hdr)) + zero_hdr + b"\x00" * 8
    )
    z_store = checkpoint.SafetensorsStore(zero_ok)
    assert z_store.headers["empty"][2] == (0, 16)

    # Zero-volume tensor with an unrepresentable dimension >= 2**63 must fail header validation!
    bad_zero = tmp_path / "bad_zero"
    bad_zero.mkdir()
    bz_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [0, 1 << 64], "data_offsets": [0, 0]},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    (bad_zero / "model.safetensors").write_bytes(
        struct.pack("<Q", len(bz_hdr)) + bz_hdr + b"\x00" * 8
    )
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        checkpoint.SafetensorsStore(bad_zero)

    # Zero dimension AFTER an overflowing prefix `[2**32, 2**32, 0]` must fail left-to-right product!
    bad_prefix_zero = tmp_path / "bad_prefix_zero"
    bad_prefix_zero.mkdir()
    bpz_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [1 << 32, 1 << 32, 0], "data_offsets": [0, 0]},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    (bad_prefix_zero / "model.safetensors").write_bytes(
        struct.pack("<Q", len(bpz_hdr)) + bpz_hdr + b"\x00" * 8
    )
    with pytest.raises(ValueError, match="Invalid tensor shape"):
        checkpoint.SafetensorsStore(bad_prefix_zero)

    # `[2**32, 2**31, 0]` (`2**63 <= usize::MAX`) with `[0, 0]` offsets must be accepted!
    ok_u64_zero = tmp_path / "ok_u64_zero"
    ok_u64_zero.mkdir()
    ouz_hdr = json.dumps(
        {
            "empty": {"dtype": "F32", "shape": [1 << 32, 1 << 31, 0], "data_offsets": [0, 0]},
            "w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    (ok_u64_zero / "model.safetensors").write_bytes(
        struct.pack("<Q", len(ouz_hdr)) + ouz_hdr + b"\x00" * 8
    )
    ouz_store = checkpoint.SafetensorsStore(ok_u64_zero)
    assert ouz_store.headers["empty"][2] == (1 << 32, 1 << 31, 0)


def test_clip_tokenizer_validator_rejects_missing_byte_tokens_and_duplicate_merges(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tokenizers")
    vocab = _byte_level_vocab()
    for sym in list(vocab):
        vocab[sym + "</w>"] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    vocab_size = len(vocab)

    tok_dir = tmp_path / "tokenizer_2"
    tok_dir.mkdir(parents=True)
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {"tokenizer_class": "CLIPTokenizer", "do_lower_case": True, "model_max_length": 77}
        ),
        encoding="utf-8",
    )
    tok_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "NFC"},
                {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
                {"type": "Lowercase"},
            ],
        },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": checkpoint.CLIP_SPLIT_PATTERN},
                    "behavior": "Removed",
                    "invert": True,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": True,
                },
            ],
        },
        "post_processor": {
            "type": "RobertaProcessing",
            "cls": ["<|startoftext|>", vocab_size - 2],
            "sep": ["<|endoftext|>", vocab_size - 1],
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "end_of_word_suffix": "</w>",
            "unk_token": "<|endoftext|>",
            "byte_fallback": False,
            "ignore_merges": False,
            "dropout": None,
            "vocab": vocab,
            "merges": [],
        },
        "added_tokens": [
            {
                "id": vocab_size - 2,
                "content": "<|startoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": True,
            },
            {
                "id": vocab_size - 1,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")
    raw = checkpoint._validate_clip_tokenizer(tmp_path, vocab_size, 77)
    assert len(raw) > 0

    # ignore_merges=True must be rejected at build validation
    tok_doc["model"]["ignore_merges"] = True
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported CLIP BPE"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size, 77)
    tok_doc["model"]["ignore_merges"] = False

    # Missing byte symbol (replaced with an unrelated token at the same ID) must be rejected
    missing_sym = next(iter(_byte_level_vocab()))
    saved_id = vocab.pop(missing_sym)
    vocab["unrelated_placeholder_token"] = saved_id
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="missing byte symbol"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size, 77)
    vocab.pop("unrelated_placeholder_token")
    vocab[missing_sym] = saved_id

    # Duplicate merge rule must be rejected
    a_sym = next(iter(_byte_level_vocab()))
    vocab[a_sym + a_sym], vocab["<|startoftext|>"], vocab["<|endoftext|>"] = (
        vocab_size - 2,
        vocab_size - 1,
        vocab_size,
    )
    tok_doc["post_processor"]["cls"] = ["<|startoftext|>", vocab_size - 1]
    tok_doc["post_processor"]["sep"] = ["<|endoftext|>", vocab_size]
    tok_doc["added_tokens"][0]["id"] = vocab_size - 1
    tok_doc["added_tokens"][1]["id"] = vocab_size
    tok_doc["model"]["merges"] = [f"{a_sym} {a_sym}", f"{a_sym} {a_sym}"]
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate CLIP merge"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    # Extra CLIP special token in tokenizer_config.json must fail before building
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "additional_special_tokens": ["<|extra|>"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="additional_special_tokens"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    # Alternate fast_tokenizer_files in CLIP tokenizer_config.json must fail before building
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "fast_tokenizer_files": ["tokenizer.5.0.0.json"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fast_tokenizer_files"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    # Restore a valid non-duplicate merge list and verify the baseline passes first!
    tok_doc["model"]["merges"] = [f"{a_sym} {a_sym}"]
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
            }
        ),
        encoding="utf-8",
    )
    assert checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    # Valid serialized `AddedToken` entries in `added_tokens_decoder` (without `id`) must ALSO pass!
    bos_entry = {k: v for k, v in tok_doc["added_tokens"][0].items() if k != "id"}
    eos_entry = {k: v for k, v in tok_doc["added_tokens"][1].items() if k != "id"}
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "added_tokens_decoder": {
                    str(vocab_size - 1): bos_entry,
                    str(vocab_size): eos_entry,
                },
            }
        ),
        encoding="utf-8",
    )
    assert checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    # Explicit null `fast_tokenizer_files`, explicit `tokenizer_file`, `tokenizer_object`,
    # null/string `added_tokens_decoder`, and legacy `added_tokens.json` sidecar must each fail!
    for bad_cfg, expected_err in (
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "fast_tokenizer_files": None,
            },
            "fast_tokenizer_files",
        ),
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "tokenizer_file": "tokenizer.json",
            },
            "tokenizer_file",
        ),
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "tokenizer_object": {},
            },
            "tokenizer_object",
        ),
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "added_tokens_decoder": None,
            },
            "added_tokens_decoder",
        ),
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "added_tokens_decoder": {
                    str(vocab_size - 1): "<|startoftext|>",
                    str(vocab_size): "<|endoftext|>",
                },
            },
            "special token must equal",
        ),
        (
            {
                "tokenizer_class": "CLIPTokenizer",
                "do_lower_case": True,
                "model_max_length": 77,
                "custom_extra_token": "<|custom|>",
            },
            "custom_extra_token",
        ),
    ):
        (tok_dir / "tokenizer_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=expected_err):
            checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)

    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {"tokenizer_class": "CLIPTokenizer", "do_lower_case": True, "model_max_length": 77}
        ),
        encoding="utf-8",
    )
    (tok_dir / "added_tokens.json").write_text('{"extra": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="added_tokens.json"):
        checkpoint._validate_clip_tokenizer(tmp_path, vocab_size + 1, 77)
    (tok_dir / "added_tokens.json").unlink()


def test_qwen_reference_config_validation() -> None:
    pytest.importorskip("transformers")
    from families.kandinsky6.tests.reference import _build_validated_qwen_vl_config

    q_raw_test = {
        "vocab_size": 152064,
        "hidden_size": 4096,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24], "rope_theta": None},
        "tie_word_embeddings": False,
        "eos_token_id": 151645,
    }
    q_ckpt_default_kv = checkpoint.QwenTextConfig(
        152064, 4096, 18944, 28, 32, 8, 128, 1e-6, 1000000.0, (16, 24, 24), False, 151643, 151645
    )
    built_qcfg = _build_validated_qwen_vl_config(q_raw_test, q_ckpt_default_kv)
    assert built_qcfg.text_config.vocab_size == 152064
    assert built_qcfg.text_config.num_key_value_heads == 8
    with pytest.raises(ValueError, match="Production QwenTextConfig disagrees"):
        _build_validated_qwen_vl_config({**q_raw_test, "rms_norm_eps": 1e-5}, q_ckpt_default_kv)


def test_bounded_json_read_qwen_base_vocab_and_fix_modulation_shapes(tmp_path: Path) -> None:
    # 1. Oversized JSON must be rejected with bounded read
    big_json = tmp_path / "oversized.json"
    big_json.write_bytes(b'{"a":"' + b"x" * 2048 + b'"}')
    with pytest.raises(ValueError, match="exceeds 1024 bytes"):
        checkpoint.read_strict_json(big_json, max_bytes=1024)

    # 2. Positive float reciprocal overflow check
    with pytest.raises(ValueError, match="reciprocal"):
        checkpoint.require_float({"sf": 1e-40}, "sf", positive=True)

    pytest.importorskip("tokenizers")
    # 3. Qwen base vocab exceeding embedding vocab_size must be rejected even with empty added_tokens
    q_dir = tmp_path / "tokenizer"
    q_dir.mkdir()
    (q_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8"
    )
    q_vocab = _byte_level_vocab()
    q_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": checkpoint.QWEN_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": q_vocab,
            "merges": [],
        },
        "added_tokens": [],
    }
    (q_dir / "tokenizer.json").write_text(json.dumps(q_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds embedding vocab_size"):
        checkpoint._validate_qwen_tokenizer(tmp_path, 128)

    # 3. Positive float reciprocal overflow check
    with pytest.raises(ValueError, match="reciprocal"):
        checkpoint.require_float({"sf": 1e-40}, "sf", positive=True)

    # 4. Qwen added_token NFC collision rejection
    q_doc["added_tokens"] = [
        {
            "id": 256,
            "content": "cafe\u0301",
            "special": False,
            "normalized": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        },
        {
            "id": 257,
            "content": "caf\u00e9",
            "special": False,
            "normalized": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
        },
    ]
    (q_dir / "tokenizer.json").write_text(json.dumps(q_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="NFC-colliding"):
        checkpoint._validate_qwen_tokenizer(tmp_path, 512)


def test_qwen_rope_snakebeta_and_checkpoint_contract_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from families.kandinsky6 import text_builder

    # Tiny positive rope_theta=1e-38 passes reciprocal check (1/1e-38 = 1e38 < 3.4e38) yet overflows
    # float32 angle at seq_len=128 (`127 * (1e38)**(62/64) = 8.2e38 > 3.4e38`!)
    with pytest.raises(ValueError, match="overflow float32"):
        text_builder._qwen_1d_rope_tables(seq_len=128, head_dim=64, rope_theta=1.0e-38)

    # Per-axis latent bound in model.build: spatial_compression_ratio=2 with 16x1024 gives
    # latent_hw = 8 * 512 = 4096 <= 8192 (area fits), yet latent_width = 512 > 256!
    fake_ckpt = SimpleNamespace(
        vae=SimpleNamespace(spatial_compression_ratio=2, temporal_compression_ratio=4),
        transformer=SimpleNamespace(patch_size=(1, 2, 2)),
        audio_vae=SimpleNamespace(sample_rate=44100, latent_hop_length=1024),
    )
    monkeypatch.setattr(model, "load_and_validate_checkpoint", lambda _p: (fake_ckpt, {}, b"", b""))
    req_wide = SimpleNamespace(
        backend="trt",
        task="text_to_audio_video",
        precision="bf16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=None,
        dynamic_kv_cache=False,
        mtp_seq_len=None,
        graph_transform=None,
        model_dir=tmp_path,
        image_height=16,
        image_width=1024,
        video_num_frames=25,
        max_sequence_length=128,
        verbose=False,
    )
    with pytest.raises(ValueError, match=r"\[1, 256\]"):
        model.build(req_wide, object())

    # SnakeBeta parameter float32 overflow/underflow check in audio_builder
    from families.kandinsky6 import audio_builder

    class _DummyTensor:
        shape = (1, 4, 1, 64)

    class _DummyGraph:
        class trt:
            float32 = "f32"

        def __init__(self, alpha_val: float, beta_val: float) -> None:
            import numpy as np

            self.store = SimpleNamespace(
                read_f32=lambda k: np.full(
                    (4,),
                    alpha_val if k.endswith(".alpha") else beta_val,
                    dtype=np.float32,
                )
            )

        def mul(self, x, _s, **_kw):
            return x

        def slice_static(self, x, _st, _sz):
            return x

    monkeypatch.setattr(audio_builder, "_pad_replicate_1d", lambda _g, x, _l, _r: x)
    monkeypatch.setattr(audio_builder, "_depthwise_sinc_filter", lambda _g, x, *_a, **_k: x)
    with pytest.raises(ValueError, match="SnakeBeta"):
        audio_builder._vocoder_snake_activation(_DummyGraph(90.0, 0.0), _DummyTensor(), "blk")
    with pytest.raises(ValueError, match="SnakeBeta"):
        audio_builder._vocoder_snake_activation(_DummyGraph(0.0, -90.0), _DummyTensor(), "blk")

    # `_parse_transformer_config` rejects unequal visual/audio head widths (128 vs 112) when
    # `ca_rope=True`, while allowing the same widths when `ca_rope=False`!
    base_tr_raw = {
        "in_visual_dim": 16,
        "out_visual_dim": 160,
        "in_text_dim": 3584,
        "in_text_dim2": 768,
        "time_dim": 512,
        "patch_size": [1, 2, 2],
        "model_dim": 2048,
        "ff_dim": 5120,
        "num_text_blocks": 4,
        "num_visual_blocks": 60,
        "axes_dims": [32, 48, 48],  # head_dim = 128
        "visual_cond": True,
        "in_audio_dim": 20,
        "out_audio_dim": 200,
        "model_dim_a": 1568,  # 14 * 112
        "time_dim_a": 512,
        "ff_dim_a": 4096,
        "axes_dims_a": [48, 32, 32],  # head_dim_a = 112
        "audio_freqs_scaling": 1.0,
        "scale_factor": [1.0, 2.0, 2.0],
        "ca_rope": True,
        "cross_gates": True,
        "fix_modulation": True,
        "text_token_padding": True,
        "visual_token_type_num_embeddings": 4,
    }
    with pytest.raises(ValueError, match=r"ca_rope=true requires equal visual and audio head_dim"):
        checkpoint._parse_transformer_config(
            base_tr_raw, n_grid=10, qwen_hidden_size=3584, clip_hidden_size=768
        )
    tc_noca = checkpoint._parse_transformer_config(
        {**base_tr_raw, "ca_rope": False},
        n_grid=10,
        qwen_hidden_size=3584,
        clip_hidden_size=768,
    )
    assert tc_noca.head_dim == 128 and tc_noca.head_dim_a == 112

    # quantization_config in any component config must be rejected before Diffusers from_pretrained
    qcfg_dir = tmp_path / "qcfg_ckpt"
    qcfg_dir.mkdir()
    (qcfg_dir / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Kandinsky6TI2VAPipeline",
                "transformer": ["diffusers", "Kandinsky6Transformer3DModel"],
                "vae": ["diffusers", "AutoencoderKLHunyuanVideo"],
                "scheduler": ["diffusers", "PiflowScheduler"],
                "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
                "tokenizer": ["transformers", "Qwen2_5_VLProcessor"],
                "text_encoder_2": ["transformers", "CLIPTextModel"],
                "tokenizer_2": ["transformers", "CLIPTokenizer"],
                "audio_vae": ["diffusers", "MMAudioVAE"],
                "vocoder": ["diffusers", "MMAudioVocoder"],
            }
        ),
        encoding="utf-8",
    )
    (qcfg_dir / "text_encoder").mkdir()
    (qcfg_dir / "text_encoder/config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "quantization_config": {"quant_method": "nunchaku"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="quantization_config"):
        checkpoint.load_and_validate_checkpoint(qcfg_dir)

    # Graph.const must reject finite FP32 values above BF16 max (3.38953139e38) before rounding to inf
    from families.kandinsky6.graph import Graph
    import numpy as np

    dummy_g = Graph.__new__(Graph)
    dummy_g.trt = SimpleNamespace(int32="i32", float32="f32", bfloat16="bf16", float16="f16")
    with pytest.raises(ValueError, match="overflows bfloat16"):
        dummy_g.const(np.array([3.395e38], dtype=np.float32), "bf16")
    with pytest.raises(ValueError, match="overflows float16"):
        dummy_g.const(np.array([70000.0], dtype=np.float32), "f16")
