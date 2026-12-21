# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for LW-DETR checkpoint config parsing and build option validation."""

import json
from types import SimpleNamespace

import pytest

from families.lw_detr import model
from families.lw_detr.checkpoint import read_config


def _base_config():
    return {
        "model_type": "lw_detr",
        "architectures": ["LwDetrForObjectDetection"],
        "use_timm_backbone": False,
        "use_pretrained_backbone": False,
        "backbone": None,
        "backbone_kwargs": None,
        "projector_scale_factors": [1.0],
        "projector_in_channels": [256],
        "projector_out_channels": 256,
        "num_feature_levels": 1,
        "hidden_expansion": 0.5,
        "c2f_num_blocks": 3,
        "activation_function": "silu",
        "batch_norm_eps": 1e-5,
        "d_model": 256,
        "decoder_layers": 3,
        "decoder_ffn_dim": 2048,
        "decoder_self_attention_heads": 8,
        "decoder_cross_attention_heads": 16,
        "decoder_n_points": 2,
        "decoder_activation_function": "relu",
        "attention_bias": True,
        "num_queries": 300,
        "group_detr": 13,
        "id2label": {"0": "N/A", "1": "person", "2": "car"},
        "backbone_config": {
            "model_type": "lw_detr_vit",
            "hidden_size": 192,
            "num_hidden_layers": 10,
            "num_attention_heads": 12,
            "mlp_ratio": 4,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            "pretrain_image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "qkv_bias": True,
            "use_absolute_position_embeddings": True,
            "num_windows": 16,
            "num_windows_side": 4,
            "window_block_indices": [0, 1, 3, 6, 7, 9],
            "stage_names": ["stem"] + [f"stage{i}" for i in range(1, 11)],
            "out_features": ["stage3", "stage5", "stage6", "stage10"],
            "out_indices": [3, 5, 6, 10],
        },
    }


def _base_processor():
    return {
        "image_processor_type": "DeformableDetrImageProcessor",
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_pad": True,
        "pad_size": None,
        "resample": 2,
        "rescale_factor": 1 / 255,
        "size": {"height": 640, "width": 640},
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }


def _write_dir(tmp_path, cfg=None, proc=None):
    (tmp_path / "config.json").write_text(json.dumps(cfg or _base_config()), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(proc or _base_processor()), encoding="utf-8"
    )
    return tmp_path


def test_read_config_valid_checkpoint(tmp_path):
    cfg = read_config(_write_dir(tmp_path))
    assert cfg.num_classes == 3
    assert cfg.num_queries == 300
    assert cfg.patch_grid == (40, 40)
    assert cfg.spatial_shapes == ((40, 40),)
    assert cfg.backbone.out_indices == (3, 5, 6, 10)


def test_read_config_multiscale_spatial_shapes(tmp_path):
    raw = _base_config()
    raw["projector_scale_factors"] = [0.5, 1.0, 2.0]
    raw["projector_in_channels"] = [256, 256, 256]
    raw["num_feature_levels"] = 3
    proc = _base_processor()
    proc["size"] = {"height": 384, "width": 384}
    cfg = read_config(_write_dir(tmp_path, cfg=raw, proc=proc))
    assert cfg.spatial_shapes == ((12, 12), (24, 24), (48, 48))


def test_read_config_rejects_duplicate_keys_and_nul(tmp_path):
    _write_dir(tmp_path)
    (tmp_path / "config.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        read_config(tmp_path)

    (tmp_path / "config.json").write_bytes(b'{"a": 1}\x00')
    with pytest.raises(ValueError, match="NUL"):
        read_config(tmp_path)


def test_read_config_rejects_bad_dimensions_and_normalization(tmp_path):
    # Non-divisible input size (600 not divisible by 16 * 4 = 64)
    proc = _base_processor()
    proc["size"] = {"height": 600, "width": 640}
    with pytest.raises(ValueError, match="divisible"):
        read_config(_write_dir(tmp_path, proc=proc))

    # Overflowing float32 normalization
    proc = _base_processor()
    proc["image_std"] = [1e-40, 0.224, 0.225]
    with pytest.raises(ValueError, match="float32"):
        read_config(_write_dir(tmp_path, proc=proc))

    # Non-contiguous id2label
    raw = _base_config()
    raw["id2label"] = {"0": "N/A", "2": "car"}
    with pytest.raises(ValueError, match="contiguous"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # out_indices / out_features disagreement
    raw = _base_config()
    raw["backbone_config"]["out_indices"] = [3, 5, 6, 9]
    with pytest.raises(ValueError, match="disagree"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # num_queries exceeding encoder anchor count on all-valid 40x40 grid (1600 anchors)
    raw = _base_config()
    raw["num_queries"] = 1601
    with pytest.raises(ValueError, match="exceeds encoder anchor count"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # Grids with invalid border anchors (e.g. 832x832 -> 52x52 where 0.5/52 < 0.01) are rejected
    # to maintain exact reference equivalence with Transformers 5.2.0
    raw = _base_config()
    raw["num_queries"] = 1
    proc = _base_processor()
    proc["size"] = {"height": 832, "width": 832}
    with pytest.raises(ValueError, match="invalid border anchors"):
        read_config(_write_dir(tmp_path, cfg=raw, proc=proc))

    # num_queries exceeding TensorRT TopK K limit (3840)
    raw = _base_config()
    raw["num_queries"] = 3841
    with pytest.raises(ValueError, match="positive integer num_queries"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # Oversized numeric metadata rejected via ValueError instead of OverflowError
    for mutator in (
        lambda cfg, proc: cfg.__setitem__("hidden_expansion", 1e308),
        lambda cfg, proc: cfg["backbone_config"].__setitem__("mlp_ratio", 1e308),
        lambda cfg, proc: cfg.__setitem__("batch_norm_eps", 10**400),
        lambda cfg, proc: cfg.__setitem__("projector_scale_factors", [10**400]),
        lambda cfg, proc: proc.__setitem__("image_mean", [10**400, 0.456, 0.406]),
        lambda cfg, proc: proc.__setitem__("rescale_factor", 10**400),
    ):
        raw = _base_config()
        proc = _base_processor()
        mutator(raw, proc)
        with pytest.raises(ValueError):
            read_config(_write_dir(tmp_path, cfg=raw, proc=proc))

    # Oversized topology counts rejected before stage_names or weight table allocation
    raw = _base_config()
    raw["backbone_config"]["num_hidden_layers"] = 2147483647
    with pytest.raises(ValueError, match="num_hidden_layers"):
        read_config(_write_dir(tmp_path, cfg=raw))

    raw = _base_config()
    raw["group_detr"] = 500
    with pytest.raises(ValueError, match="group_detr"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # Oversized derived encoder token count (4096x4096 with patch_size=1, scale=2.0) rejected
    raw = _base_config()
    raw["backbone_config"]["patch_size"] = 1
    raw["backbone_config"]["pretrain_image_size"] = 16
    raw["projector_scale_factors"] = [2.0]
    raw["projector_in_channels"] = [256]
    proc = _base_processor()
    proc["size"] = {"height": 4096, "width": 4096}
    with pytest.raises(ValueError, match="encoder token count"):
        read_config(_write_dir(tmp_path, cfg=raw, proc=proc))

    # Float projector_in_channels and unsupported head_dim override must be rejected
    raw = _base_config()
    raw["projector_in_channels"] = [256.0]
    with pytest.raises(ValueError, match="projector_in_channels"):
        read_config(_write_dir(tmp_path, cfg=raw))

    raw = _base_config()
    raw["head_dim"] = 64
    with pytest.raises(ValueError, match="head_dim"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # Aggregate C2F bottleneck parameter budget rejected even when individual fields fit caps
    raw = _base_config()
    raw["d_model"] = 2048
    raw["projector_in_channels"] = [2048]
    raw["projector_out_channels"] = 2048
    raw["hidden_expansion"] = 1.0
    raw["c2f_num_blocks"] = 16
    with pytest.raises(ValueError, match="projector bottleneck parameter count"):
        read_config(_write_dir(tmp_path, cfg=raw))

    # Original JSON float64 hidden_expansion derives exact c2f_hidden_channels (20 * 0.35 == 7)
    raw = _base_config()
    raw["d_model"] = 20
    raw["decoder_self_attention_heads"] = 4
    raw["decoder_cross_attention_heads"] = 4
    raw["projector_in_channels"] = [20]
    raw["projector_out_channels"] = 20
    raw["hidden_expansion"] = 0.35
    parsed = read_config(_write_dir(tmp_path, cfg=raw))
    assert parsed.c2f_hidden_channels == 7


def test_build_rejects_unsupported_request_options(tmp_path):
    _write_dir(tmp_path)

    def _req(**overrides):
        base = {
            "model_dir": tmp_path,
            "task": "image_to_boxes",
            "backend": "trt",
            "precision": "fp32",
            "dynamic_kv_cache": False,
            "max_sequence_length": 1,
            "max_batch_size": 1,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "video_num_frames": None,
            "quantization": None,
            "fp32_layers": (),
            "mtp_seq_len": None,
            "image_height": None,
            "image_width": None,
            "verbose": False,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    with pytest.raises(ValueError, match="image_to_boxes"):
        model.build(_req(task="object_detection"), None)
    with pytest.raises(ValueError, match="fp16 or fp32"):
        model.build(_req(precision="bf16"), None)
    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        model.build(_req(dynamic_kv_cache=True), None)
    with pytest.raises(ValueError, match="Unsupported LW-DETR build options"):
        model.build(_req(max_batch_size=2), None)
    with pytest.raises(ValueError, match="fixed input dimensions"):
        model.build(_req(image_height=320), None)
