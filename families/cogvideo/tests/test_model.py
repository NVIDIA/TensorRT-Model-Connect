# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-light CPU unit tests for CogVideoX config, builder contracts and math helpers."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from families.cogvideo.checkpoint import (
    SafetensorsDirectory,
    TransformerConfig,
    VaeConfig,
    load_checkpoint,
)
from families.cogvideo.model import _valid_frame_count, build
from families.cogvideo.text_encoder_builder import relative_position_buckets
from families.cogvideo.tokenizer_asset import validate_tokenizer
from families.cogvideo.transformer_builder import sincos_3d_pos_embed
from families.cogvideo.vae_builder import (
    decoded_chunk_frames,
    expected_vae_cache_specs,
    vae_chunk_plan,
)
from tensorrt_model_connect import BuildRequest


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype_map = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        contiguous = np.ascontiguousarray(arr)
        raw = contiguous.tobytes()
        header[name] = {
            "dtype": dtype_map[contiguous.dtype],
            "shape": list(contiguous.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def _minimal_checkpoint(root: Path) -> Path:
    _write_json(
        root / "model_index.json",
        {
            "_class_name": "CogVideoXPipeline",
            "scheduler": ["diffusers", "CogVideoXDDIMScheduler"],
            "text_encoder": ["transformers", "T5EncoderModel"],
            "tokenizer": ["transformers", "T5Tokenizer"],
            "transformer": ["diffusers", "CogVideoXTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLCogVideoX"],
        },
    )
    _write_json(
        root / "transformer" / "config.json",
        {
            "_class_name": "CogVideoXTransformer3DModel",
            "activation_fn": "gelu-approximate",
            "attention_bias": True,
            "attention_head_dim": 64,
            "flip_sin_to_cos": True,
            "freq_shift": 0,
            "in_channels": 16,
            "max_text_seq_length": 226,
            "norm_elementwise_affine": True,
            "norm_eps": 1e-5,
            "num_attention_heads": 30,
            "num_layers": 30,
            "out_channels": 16,
            "patch_size": 2,
            "sample_frames": 49,
            "sample_height": 60,
            "sample_width": 90,
            "spatial_interpolation_scale": 1.875,
            "temporal_compression_ratio": 4,
            "temporal_interpolation_scale": 1.0,
            "text_embed_dim": 4096,
            "time_embed_dim": 512,
            "timestep_activation_fn": "silu",
            "use_rotary_positional_embeddings": False,
        },
    )
    _write_json(
        root / "text_encoder" / "config.json",
        {
            "model_type": "t5",
            "d_model": 4096,
            "d_kv": 64,
            "d_ff": 10240,
            "num_heads": 64,
            "num_layers": 24,
            "vocab_size": 32128,
            "relative_attention_num_buckets": 32,
            "relative_attention_max_distance": 128,
            "layer_norm_epsilon": 1e-6,
            "feed_forward_proj": "gated-gelu",
            "dense_act_fn": "gelu_new",
            "is_gated_act": True,
        },
    )
    _write_json(
        root / "vae" / "config.json",
        {
            "_class_name": "AutoencoderKLCogVideoX",
            "act_fn": "silu",
            "block_out_channels": [128, 256, 256, 512],
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "layers_per_block": 3,
            "norm_eps": 1e-6,
            "norm_num_groups": 32,
            "scaling_factor": 1.15258426,
            "shift_factor": None,
            "latents_mean": None,
            "latents_std": None,
            "temporal_compression_ratio": 4,
            "up_block_types": ["CogVideoXUpBlock3D"] * 4,
            "use_post_quant_conv": False,
            "invert_scale_latents": False,
        },
    )
    _write_json(
        root / "scheduler" / "scheduler_config.json",
        {
            "_class_name": "CogVideoXDDIMScheduler",
            "beta_start": 0.00085,
            "beta_end": 0.012,
            "beta_schedule": "scaled_linear",
            "clip_sample": False,
            "num_train_timesteps": 1000,
            "prediction_type": "v_prediction",
            "rescale_betas_zero_snr": True,
            "set_alpha_to_one": True,
            "snr_shift_scale": 3.0,
            "steps_offset": 0,
            "timestep_spacing": "trailing",
            "trained_betas": None,
        },
    )
    return root


def test_load_checkpoint_valid(tmp_path: Path) -> None:
    ckpt = load_checkpoint(_minimal_checkpoint(tmp_path))
    assert ckpt.transformer.inner_dim == 1920
    assert ckpt.vae.spatial_scale_factor == 8
    assert ckpt.scheduler.num_train_timesteps == 1000


@pytest.mark.parametrize(
    ("rel_path", "key", "bad_value"),
    [
        ("model_index.json", "_class_name", "CogVideoXImageToVideoPipeline"),
        ("model_index.json", "scheduler", ["diffusers", "CogVideoXDPMScheduler"]),
        ("transformer/config.json", "use_rotary_positional_embeddings", True),
        ("transformer/config.json", "patch_size_t", 2),
        ("transformer/config.json", "ofs_embed_dim", 512),
        ("transformer/config.json", "num_layers", True),
        ("transformer/config.json", "num_layers", 1.5),
        ("transformer/config.json", "norm_eps", 0.0),
        ("transformer/config.json", "norm_eps", 1e-50),
        ("text_encoder/config.json", "d_model", 2048),
        ("text_encoder/config.json", "layer_norm_epsilon", 1e-50),
        ("vae/config.json", "use_post_quant_conv", True),
        ("vae/config.json", "norm_eps", 1e-50),
        ("vae/config.json", "shift_factor", 0.1),
        ("vae/config.json", "temporal_compression_ratio", 3),
        ("scheduler/scheduler_config.json", "prediction_type", "epsilon"),
        ("scheduler/scheduler_config.json", "timestep_spacing", "leading"),
        ("scheduler/scheduler_config.json", "rescale_betas_zero_snr", False),
        ("scheduler/scheduler_config.json", "beta_start", 0.02),
        ("scheduler/scheduler_config.json", "num_train_timesteps", 10),
        ("scheduler/scheduler_config.json", "num_train_timesteps", 20000),
        ("transformer/config.json", "max_text_seq_length", 5000),
        ("transformer/config.json", "out_channels", None),
        ("text_encoder/config.json", "vocab_size", 2000000),
        ("vae/config.json", "scaling_factor", 2e6),
        ("vae/config.json", "scaling_factor", 1e-39),
    ],
)
def test_load_checkpoint_rejects_unsupported_config(
    tmp_path: Path, rel_path: str, key: str, bad_value
) -> None:
    root = _minimal_checkpoint(tmp_path)
    cfg_path = root / rel_path
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    data[key] = bad_value
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_checkpoint(root)


def test_load_checkpoint_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root = _minimal_checkpoint(tmp_path)
    sched = root / "scheduler" / "scheduler_config.json"
    raw = sched.read_text(encoding="utf-8")
    dup = raw.replace(
        '"prediction_type": "v_prediction"',
        '"prediction_type": "epsilon", "prediction_type": "v_prediction"',
    )
    sched.write_text(dup, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_checkpoint(root)


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"task": "initial_image_text_to_video"}, ValueError),
        ({"backend": "trt_rtx"}, ValueError),
        ({"precision": "fp8"}, ValueError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"quantization": "nvfp4"}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"mtp_seq_len": 4}, NotImplementedError),
        ({"image_height": 481}, ValueError),
        ({"image_width": 8}, ValueError),
        ({"video_num_frames": 5}, ValueError),
        ({"video_num_frames": 13}, ValueError),
        ({"max_sequence_length": 225}, ValueError),
        ({"max_sequence_length": 227}, ValueError),
    ],
)
def test_build_rejects_unsupported_request_options(
    tmp_path: Path, overrides: dict, exc_type: type[Exception]
) -> None:
    root = _minimal_checkpoint(tmp_path / "ckpt")
    kwargs = {
        "model_dir": root,
        "output_path": tmp_path / "out.bundle",
        "family": "cogvideo",
        "task": "text_to_video",
        "backend": "trt",
        "precision": "fp16",
    }
    kwargs.update(overrides)
    with pytest.raises(exc_type):
        build(BuildRequest(**kwargs), writer=None)


def test_frame_count_and_vae_chunk_plan() -> None:
    for nf in (1, 8, 9, 16, 17, 24, 25, 48, 49):
        assert _valid_frame_count(nf, 4)
        t_lat = (nf - 1) // 4 + 1
        init_lat, steps = vae_chunk_plan(t_lat)
        assert init_lat + 2 * steps == t_lat
        total_out = decoded_chunk_frames(init_lat, 4) + steps * decoded_chunk_frames(2, 4)
        assert total_out == nf
    for bad in (0, 2, 5, 13, 21, 130):
        assert not _valid_frame_count(bad, 4)


def test_vae_cache_specs_count_and_shapes() -> None:
    vae = VaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=16,
        block_out_channels=(128, 256, 256, 512),
        layers_per_block=3,
        groups=32,
        eps=1e-6,
        temporal_compression_ratio=4,
        scaling_factor=1.15258426,
    )
    specs = expected_vae_cache_specs(vae, 60, 90)
    # 1 conv_in + 4 mid + 4*8 up_blocks + 1 conv_out = 38 causal 3x3x3 convolutions
    assert len(specs) == 38
    assert specs[0] == ("cache_00", (1, 16, 2, 60, 90))
    assert specs[-1] == ("cache_37", (1, 128, 2, 480, 720))


def test_safetensors_header_validation(tmp_path: Path) -> None:
    _write_safetensors(
        tmp_path / "model.safetensors",
        {"a": np.zeros((2, 3), dtype=np.float16), "b": np.ones((4,), dtype=np.float32)},
    )
    st = SafetensorsDirectory(tmp_path)
    st.require_tensors({"a": (2, 3), "b": (4,)})
    with pytest.raises(ValueError, match="expected"):
        st.require_tensors({"a": (2, 4)})
    with pytest.raises(KeyError, match="missing"):
        st.require_tensors({"missing": (1,)})

    # Reject safetensors header whose byte span disagrees with shape * itemsize
    bad_span_dir = tmp_path / "bad_span"
    bad_span_dir.mkdir()
    bad_header = json.dumps({"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 8]}}).encode()
    with (bad_span_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(bad_header)))
        handle.write(bad_header)
        handle.write(b"\x00" * 24)
    with pytest.raises(ValueError, match="byte span"):
        SafetensorsDirectory(bad_span_dir)

    # Reject duplicate keys inside a safetensors header
    dup_dir = tmp_path / "dup_key"
    dup_dir.mkdir()
    dup_header = (
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    with (dup_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(dup_header)))
        handle.write(dup_header)
        handle.write(b"\x00" * 4)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        SafetensorsDirectory(dup_dir)

    # Reject safetensors header declaring length > 100 MiB before reading
    huge_hdr_dir = tmp_path / "huge_hdr"
    huge_hdr_dir.mkdir()
    with (huge_hdr_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", 101 * 1024 * 1024))
    with pytest.raises(ValueError, match="100 MiB"):
        SafetensorsDirectory(huge_hdr_dir)

    # Reject overlapping tensor spans in a shard
    overlap_dir = tmp_path / "overlap"
    overlap_dir.mkdir()
    ov_header = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        }
    ).encode()
    with (overlap_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(ov_header)))
        handle.write(ov_header)
        handle.write(b"\x00" * 8)
    with pytest.raises(ValueError, match="overlapping"):
        SafetensorsDirectory(overlap_dir)


def test_build_enforces_runtime_min_dimensions_for_small_patch_size(tmp_path: Path) -> None:
    root = _minimal_checkpoint(tmp_path / "small_patch")
    t_path = root / "transformer" / "config.json"
    t_cfg = json.loads(t_path.read_text(encoding="utf-8"))
    t_cfg["patch_size"] = 1
    t_path.write_text(json.dumps(t_cfg), encoding="utf-8")
    v_path = root / "vae" / "config.json"
    v_cfg = json.loads(v_path.read_text(encoding="utf-8"))
    v_cfg["block_out_channels"] = [32, 32]
    v_cfg["up_block_types"] = ["CogVideoXUpBlock3D", "CogVideoXUpBlock3D"]
    v_cfg["temporal_compression_ratio"] = 1
    t_cfg["temporal_compression_ratio"] = 1
    t_path.write_text(json.dumps(t_cfg), encoding="utf-8")
    v_path.write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="height and width"):
        build(
            BuildRequest(
                model_dir=root,
                output_path=tmp_path / "out.bundle",
                family="cogvideo",
                task="text_to_video",
                backend="trt",
                precision="fp16",
                image_height=8,
                image_width=8,
                video_num_frames=1,
            ),
            writer=None,
        )


def test_relative_position_buckets_properties() -> None:
    buckets = relative_position_buckets(16, 32, 128)
    assert buckets.shape == (16, 16)
    assert buckets.min() >= 0 and buckets.max() < 32
    # Diagonal (relative == 0) maps to bucket 0
    assert np.all(np.diag(buckets) == 0)
    # Positive relative positions map to upper half [16, 32)
    assert np.all(buckets[0, 1:] >= 16)
    assert np.all(buckets[1:, 0] < 16)


def test_sincos_3d_pos_embed_shape_and_text_zeros() -> None:
    cfg = TransformerConfig(
        num_layers=2,
        num_heads=4,
        head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=64,
        max_text_seq_length=12,
        patch_size=2,
        sample_height=8,
        sample_width=12,
        sample_frames=9,
        temporal_compression_ratio=4,
        spatial_interpolation_scale=1.875,
        temporal_interpolation_scale=1.0,
        norm_eps=1e-5,
        attention_bias=True,
        patch_bias=True,
    )
    pos = sincos_3d_pos_embed(cfg, latent_frames=3, latent_height=8, latent_width=12, text_length=12)
    assert pos.shape == (1, 12 + 3 * 4 * 6, 64)
    assert pos.dtype == np.float32
    assert np.all(pos[0, :12] == 0.0)
    assert np.isfinite(pos).all()
    assert float(np.max(np.abs(pos[0, 12:]))) <= 1.0 + 1e-6


def test_tokenizer_asset_validation() -> None:
    valid = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {
                    "type": "Metaspace",
                    "replacement": "\u2581",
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
            "byte_fallback": False,
            "unk_id": 2,
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["<extra_id_0>", 0.0]],
        },
        "added_tokens": [
            {
                "id": 3,
                "content": "<extra_id_0>",
                "lstrip": True,
                "rstrip": True,
                "normalized": False,
                "single_word": False,
            }
        ],
    }
    validate_tokenizer(valid, vocab_limit=8)

    # Reject vocab exceeding embedding rows
    with pytest.raises(ValueError, match="exceeds"):
        validate_tokenizer(valid, vocab_limit=3)

    # Reject unsupported added token option
    bad = json.loads(json.dumps(valid))
    bad["added_tokens"][0]["normalized"] = True
    with pytest.raises(ValueError, match="normalized"):
        validate_tokenizer(bad, vocab_limit=8)

    # Reject duplicate added token IDs
    dup_id = json.loads(json.dumps(valid))
    dup_id["added_tokens"].append(
        {
            "id": 3,
            "content": "<extra_id_1>",
            "lstrip": True,
            "rstrip": True,
            "normalized": False,
            "single_word": False,
        }
    )
    with pytest.raises(ValueError, match="duplicate added token id"):
        validate_tokenizer(dup_id, vocab_limit=8)

    # Reject missing normalizer key and non-boolean byte_fallback (mirrors C++ runtime)
    missing_norm = json.loads(json.dumps(valid))
    del missing_norm["normalizer"]
    with pytest.raises(ValueError, match="normalizer"):
        validate_tokenizer(missing_norm, vocab_limit=8)

    for bad_bf in (None, 0):
        bad_bf_tok = json.loads(json.dumps(valid))
        bad_bf_tok["model"]["byte_fallback"] = bad_bf
        with pytest.raises(ValueError, match="byte_fallback"):
            validate_tokenizer(bad_bf_tok, vocab_limit=8)

    # Reject non-contiguous added token ID above vocabulary size
    gap_tok = json.loads(json.dumps(valid))
    gap_tok["added_tokens"].append(
        {
            "id": 6,
            "content": "<extra_id_1>",
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "single_word": False,
        }
    )
    with pytest.raises(ValueError, match="non-contiguous"):
        validate_tokenizer(gap_tok, vocab_limit=8)

    # Reject explicit null version (matches tokenizers Tokenizer.from_str)
    null_ver = json.loads(json.dumps(valid))
    null_ver["version"] = None
    with pytest.raises(ValueError, match="version"):
        validate_tokenizer(null_ver, vocab_limit=8)

    # Reject post_processor special_tokens mapping </s> to an id other than 1
    bad_post = json.loads(json.dumps(valid))
    bad_post["post_processor"]["special_tokens"]["</s>"]["ids"] = [2]
    with pytest.raises(ValueError, match="post-processor"):
        validate_tokenizer(bad_post, vocab_limit=8)


def test_build_rejects_latent_numel_below_rng_block(tmp_path: Path) -> None:
    root = _minimal_checkpoint(tmp_path / "tiny_latent")
    t_path = root / "transformer" / "config.json"
    t_cfg = json.loads(t_path.read_text(encoding="utf-8"))
    t_cfg["in_channels"] = 1
    t_cfg["out_channels"] = 1
    t_cfg["patch_size"] = 1
    t_path.write_text(json.dumps(t_cfg), encoding="utf-8")
    v_path = root / "vae" / "config.json"
    v_cfg = json.loads(v_path.read_text(encoding="utf-8"))
    v_cfg["latent_channels"] = 1
    v_path.write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="at least 16 elements"):
        build(
            BuildRequest(
                model_dir=root,
                output_path=tmp_path / "out.bundle",
                family="cogvideo",
                task="text_to_video",
                backend="trt",
                precision="fp16",
                image_height=16,
                image_width=16,
                video_num_frames=1,
            ),
            writer=None,
        )


def test_load_checkpoint_rejects_degenerate_ddim_schedule(tmp_path: Path) -> None:
    root = _minimal_checkpoint(tmp_path / "bad_betas")
    sched_path = root / "scheduler" / "scheduler_config.json"
    data = json.loads(sched_path.read_text(encoding="utf-8"))
    data["beta_start"] = 1e-20
    data["beta_end"] = 1e-19
    data["snr_shift_scale"] = 1.0
    sched_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="degenerate"):
        load_checkpoint(root)

    root2 = _minimal_checkpoint(tmp_path / "bad_shift")
    sched_path2 = root2 / "scheduler" / "scheduler_config.json"
    data2 = json.loads(sched_path2.read_text(encoding="utf-8"))
    data2["snr_shift_scale"] = 1e-20
    sched_path2.write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(ValueError, match="degenerate"):
        load_checkpoint(root2)


def test_tokenizer_json_rejects_left_padding_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    import transformers
    from families.cogvideo.tokenizer_asset import tokenizer_json

    for field in ("padding_side", "truncation_side"):
        fake = SimpleNamespace(padding_side="right", truncation_side="right", backend_tokenizer=None)
        setattr(fake, field, "left")
        monkeypatch.setattr(
            transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: fake)
        )
        with pytest.raises(ValueError, match=field):
            tokenizer_json(tmp_path, vocab_limit=32)


@pytest.mark.parametrize("failing_component", ["text_encoder", "transformer", "vae"])
def test_build_validates_all_component_headers_before_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_component: str
) -> None:
    """build() validates text_encoder, transformer, and vae headers before compiling any engine."""
    from families.cogvideo import model as cogvideo_model

    root = _minimal_checkpoint(tmp_path / f"header_preflight_{failing_component}")
    monkeypatch.setattr("families.cogvideo.tokenizer_asset.tokenizer_json", lambda _r, _v: b"{}")
    compiled = []
    monkeypatch.setattr(cogvideo_model, "_write_components", lambda *a, **kw: compiled.append(1))
    # Stub expected tensors to tiny synthetic names so each component can pass/fail independently.
    monkeypatch.setattr(
        "families.cogvideo.text_encoder_builder.expected_text_encoder_tensors",
        lambda _cfg: {"te_w": (1,)},
    )
    monkeypatch.setattr(
        "families.cogvideo.transformer_builder.expected_transformer_tensors",
        lambda _cfg: {"dit_w": (1,)},
    )
    monkeypatch.setattr(
        "families.cogvideo.vae_builder.expected_vae_decoder_tensors",
        lambda _cfg: {"vae_w": (1,)},
    )
    expected_map = {"text_encoder": "te_w", "transformer": "dit_w", "vae": "vae_w"}
    for sub, key in expected_map.items():
        (root / sub).mkdir(exist_ok=True)
        tensors = {"wrong": np.zeros((1,), np.float32)} if sub == failing_component else {key: np.zeros((1,), np.float32)}
        _write_safetensors(root / sub / "model.safetensors", tensors)
    with pytest.raises(KeyError, match=failing_component):
        build(
            BuildRequest(
                model_dir=root,
                output_path=tmp_path / "out.bundle",
                family="cogvideo",
                task="text_to_video",
                backend="trt",
                precision="fp16",
                image_height=480,
                image_width=720,
                video_num_frames=49,
            ),
            writer=None,
        )
    assert compiled == []
