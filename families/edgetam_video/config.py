# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and processor validation for EdgeTAM video checkpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PIL_BILINEAR = 2
MAX_POINTS_PER_PROMPT = 64
MAX_SPATIAL_MEMORY_FRAMES = 32
MAX_OBJECT_POINTER_TOKENS = 256
MAX_CONFIG_JSON_BYTES = 1 << 20
DEFAULT_SESSION_BUDGET_BYTES = 512 * (1 << 20)
MAX_ATTENTION_SCORE_BYTES = 1024 * (1 << 20)
INT32_MAX = (1 << 31) - 1
FLOAT32_MAX = float(np.finfo(np.float32).max)

REPVIT_VARIANTS: dict[str, tuple[tuple[int, ...], tuple[int, ...], bool]] = {
    "repvit_m1": ((48, 96, 192, 384), (2, 2, 14, 2), True),
    "repvit_m2": ((64, 128, 256, 512), (2, 2, 12, 2), True),
    "repvit_m3": ((64, 128, 256, 512), (4, 4, 18, 2), True),
    "repvit_m0_9": ((48, 96, 192, 384), (2, 2, 14, 2), False),
    "repvit_m1_0": ((56, 112, 224, 448), (2, 2, 14, 2), False),
    "repvit_m1_1": ((64, 128, 256, 512), (2, 2, 12, 2), False),
    "repvit_m1_5": ((64, 128, 256, 512), (4, 4, 24, 4), False),
    "repvit_m2_3": ((80, 160, 320, 640), (6, 6, 34, 2), False),
}


@dataclass(frozen=True)
class EdgeTamVideoFamilyConfig:
    image_size: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    rescale_factor: float
    point_pad_value: int

    backbone_architecture: str
    backbone_embed_dims: tuple[int, int, int, int]
    backbone_depths: tuple[int, int, int, int]
    backbone_legacy: bool
    backbone_channel_list: tuple[int, int, int, int]
    backbone_feature_sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    fpn_hidden_size: int
    fpn_kernel_size: int
    fpn_stride: int
    fpn_padding: int
    fpn_top_down_levels: tuple[int, ...]
    num_feature_levels: int

    prompt_hidden_size: int
    prompt_image_size: int
    prompt_patch_size: int
    prompt_mask_input_channels: int
    prompt_num_point_embeddings: int
    prompt_hidden_act: str
    prompt_layer_norm_eps: float

    decoder_hidden_size: int
    decoder_hidden_act: str
    decoder_mlp_dim: int
    decoder_num_hidden_layers: int
    decoder_num_attention_heads: int
    decoder_attention_downsample_rate: int
    decoder_num_multimask_outputs: int
    decoder_iou_head_depth: int
    decoder_iou_head_hidden_dim: int
    decoder_dynamic_multimask_via_stability: bool
    decoder_dynamic_multimask_stability_delta: float
    decoder_dynamic_multimask_stability_thresh: float

    num_maskmem: int
    sigmoid_scale_for_mem_enc: float
    sigmoid_bias_for_mem_enc: float
    enable_occlusion_spatial_embedding: bool
    multimask_output_in_sam: bool
    multimask_min_pt_num: int
    multimask_max_pt_num: int
    multimask_output_for_tracking: bool
    max_object_pointers_in_encoder: int
    max_cond_frame_num: int
    enable_temporal_pos_encoding_for_object_pointers: bool

    memory_attention_hidden_size: int
    memory_attention_num_layers: int
    memory_attention_num_attention_heads: int
    memory_attention_downsample_rate: int
    memory_attention_mlp_hidden_size: int
    memory_attention_mlp_hidden_act: str
    memory_attention_rope_theta: float
    memory_attention_rope_feat_sizes: tuple[int, int]
    memory_attention_rope_k_sizes: tuple[int, int]

    perceiver_num_latents: int
    perceiver_num_latents_2d: int
    perceiver_hidden_size: int
    perceiver_mlp_intermediate_size: int
    perceiver_num_attention_heads: int
    perceiver_attention_head_dim: int
    perceiver_num_layers: int

    memory_encoder_hidden_size: int
    memory_encoder_output_channels: int
    mask_downsampler_embed_dim: int
    mask_downsampler_kernel_size: int
    mask_downsampler_stride: int
    mask_downsampler_padding: int
    mask_downsampler_total_stride: int
    mask_downsampler_hidden_act: str
    memory_fuser_num_layers: int
    memory_fuser_embed_dim: int
    memory_fuser_intermediate_dim: int
    memory_fuser_kernel_size: int
    memory_fuser_padding: int
    memory_fuser_hidden_act: str

    @property
    def low_res_mask_size(self) -> int:
        return 4 * self.prompt_image_size // self.prompt_patch_size

    @property
    def image_embedding_size(self) -> int:
        return self.prompt_image_size // self.prompt_patch_size

    @property
    def num_mask_tokens(self) -> int:
        return self.decoder_num_multimask_outputs + 1

    @property
    def spatial_memory_tokens_per_frame(self) -> int:
        return self.perceiver_num_latents + self.perceiver_num_latents_2d

    @property
    def pointer_splits(self) -> int:
        return self.fpn_hidden_size // self.memory_encoder_output_channels


def make_divisible(value: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * value:
        new_v += divisor
    return new_v


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"edgetam_video JSON repeats key {key!r}")
        result[key] = value
    return result


def read_json_object(path: Path, *, required: bool = True) -> dict[str, object] | None:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"edgetam_video checkpoint is missing {path.name}: {path}")
        return None
    if not path.is_file():
        raise ValueError(f"edgetam_video {path.name} must be a regular file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(MAX_CONFIG_JSON_BYTES + 1)
    if len(raw) > MAX_CONFIG_JSON_BYTES:
        raise ValueError(f"edgetam_video {path.name} exceeds 1 MiB JSON size limit")
    if b"\x00" in raw:
        raise ValueError(f"edgetam_video {path.name} contains raw NUL bytes")
    try:
        text = raw.decode("utf-8")
        parsed = json.loads(text, object_pairs_hook=_unique_keys)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"edgetam_video {path.name} is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"edgetam_video {path.name} must be a JSON object")
    return parsed


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _get(mapping: dict[str, object], key: str, default: object) -> object:
    if key not in mapping:
        return default
    value = mapping[key]
    if value is None:
        raise ValueError(f"edgetam_video {key} must not be null")
    return value


def _bool_field(mapping: dict[str, object], key: str, default: bool) -> bool:
    value = _get(mapping, key, default)
    if not isinstance(value, bool):
        raise ValueError(f"edgetam_video {key} must be a boolean, got {value!r}")
    return value


def _int_field(
    mapping: dict[str, object],
    key: str,
    default: int,
    *,
    minimum: int | None = 1,
    maximum: int = INT32_MAX,
) -> int:
    value = _get(mapping, key, default)
    if not _is_int(value):
        raise ValueError(f"edgetam_video {key} must be an integer, got {value!r}")
    assert isinstance(value, int)
    if minimum is not None and value < minimum:
        raise ValueError(f"edgetam_video {key} must be >= {minimum}, got {value}")
    if value > maximum:
        raise ValueError(f"edgetam_video {key} must be <= {maximum}, got {value}")
    return value


def _float32_field(
    mapping: dict[str, object],
    key: str,
    default: float,
    *,
    positive: bool = False,
) -> float:
    value = _get(mapping, key, default)
    if not _is_finite_number(value):
        raise ValueError(f"edgetam_video {key} must be a finite number, got {value!r}")
    assert isinstance(value, (int, float))
    number = float(value)
    if abs(number) > FLOAT32_MAX:
        raise ValueError(f"edgetam_video {key}={value!r} exceeds float32 max")
    if positive and number <= 0.0:
        raise ValueError(f"edgetam_video {key} must be positive, got {value!r}")
    with np.errstate(over="ignore", under="ignore"):
        stored = np.float32(number)
    if not np.isfinite(stored) or (positive and not (stored > 0)):
        raise ValueError(f"edgetam_video {key}={value!r} does not fit finite float32")
    return number


def _str_field(mapping: dict[str, object], key: str, default: str, *, allowed: set[str]) -> str:
    value = _get(mapping, key, default)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"edgetam_video {key} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _sub_dict(mapping: dict[str, object], key: str) -> dict[str, object]:
    if key not in mapping:
        return {}
    value = mapping[key]
    if not isinstance(value, dict):
        raise ValueError(f"edgetam_video {key} must be a JSON object, got {value!r}")
    return value


def _int_pair(value: object, name: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"edgetam_video {name} must be a 2-element integer list")
    first, second = value
    if not (_is_int(first) and _is_int(second)) or first <= 0 or second <= 0:
        raise ValueError(f"edgetam_video {name} must hold two positive integers, got {value!r}")
    if first > INT32_MAX or second > INT32_MAX:
        raise ValueError(f"edgetam_video {name} exceeds int32")
    return int(first), int(second)


def _channel_triplet(value: object, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"edgetam_video {name} must be a 3-element number list")
    out: list[float] = []
    for item in value:
        if not _is_finite_number(item):
            raise ValueError(f"edgetam_video {name} must contain finite numbers, got {value!r}")
        assert isinstance(item, (int, float))
        number = float(item)
        if abs(number) > FLOAT32_MAX:
            raise ValueError(f"edgetam_video {name} value {item!r} exceeds float32 max")
        with np.errstate(over="ignore", under="ignore"):
            stored = np.float32(number)
        if not np.isfinite(stored):
            raise ValueError(f"edgetam_video {name} value {item!r} overflows float32")
        out.append(number)
    return out[0], out[1], out[2]


def normalization_is_finite(
    rescale_factor: float,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
) -> bool:
    if not math.isfinite(rescale_factor) or rescale_factor <= 0.0:
        return False
    inv_scale = 1.0 / rescale_factor
    if not math.isfinite(inv_scale) or 255.0 * rescale_factor > FLOAT32_MAX:
        return False
    with np.errstate(all="ignore"):
        for c in range(3):
            if abs(image_mean[c]) > FLOAT32_MAX or abs(image_std[c]) > FLOAT32_MAX:
                return False
            mean_f = np.float32(image_mean[c])
            std_f = np.float32(image_std[c])
            if not (np.isfinite(mean_f) and np.isfinite(std_f) and std_f > 0):
                return False
            inv_std_d = 1.0 / float(std_f)
            bias_d = -float(mean_f) * inv_std_d
            if (
                not math.isfinite(inv_std_d)
                or not math.isfinite(bias_d)
                or abs(inv_std_d) > FLOAT32_MAX
                or abs(bias_d) > FLOAT32_MAX
            ):
                return False
            if not np.isfinite(np.float32(1.0) / std_f):
                return False
            fused_mean_d = float(mean_f) * inv_scale
            fused_std_d = float(std_f) * inv_scale
            if (
                not math.isfinite(fused_mean_d)
                or not math.isfinite(fused_std_d)
                or fused_std_d <= 0.0
                or abs(fused_mean_d) > FLOAT32_MAX
                or abs(fused_std_d) > FLOAT32_MAX
            ):
                return False
            fused_inv_std_d = 1.0 / fused_std_d
            fused_bias_d = -fused_mean_d * fused_inv_std_d
            if (
                not math.isfinite(fused_inv_std_d)
                or not math.isfinite(fused_bias_d)
                or abs(fused_inv_std_d) > FLOAT32_MAX
                or abs(fused_bias_d) > FLOAT32_MAX
            ):
                return False
            fused_mean = np.float32(fused_mean_d)
            fused_std = np.float32(fused_std_d)
            if not (np.isfinite(fused_mean) and np.isfinite(fused_std) and fused_std > 0):
                return False
            if not np.isfinite(np.float32(1.0) / fused_std):
                return False
            u8_vals = np.arange(256, dtype=np.float32)
            norm_u8 = (u8_vals - fused_mean) / fused_std
            if not np.all(np.isfinite(norm_u8)):
                return False
            for unit_d in (-0.25, 0.0, 1.0, 1.25):
                norm_d = (unit_d - float(mean_f)) / float(std_f)
                if not math.isfinite(norm_d) or abs(norm_d) > FLOAT32_MAX:
                    return False
                if not np.isfinite(np.float32(norm_d)):
                    return False
    return True


def _validate_size_dict(size_obj: object, expected_size: int, source: str) -> None:
    if not isinstance(size_obj, dict) or set(size_obj.keys()) != {"height", "width"}:
        raise ValueError(
            f"edgetam_video {source} size must be {{'height': int, 'width': int}}, got {size_obj!r}"
        )
    h = size_obj["height"]
    w = size_obj["width"]
    if not (_is_int(h) and _is_int(w)) or h != expected_size or w != expected_size:
        raise ValueError(
            f"edgetam_video {source} size must match image_size={expected_size}, got {size_obj!r}"
        )


def _load_processor_settings(
    model_dir: Path, image_size: int, low_res_size: int
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, int]:
    vid_proc = read_json_object(model_dir / "video_preprocessor_config.json", required=False)
    img_proc = read_json_object(model_dir / "preprocessor_config.json", required=False)
    proc_cfg = read_json_object(model_dir / "processor_config.json", required=False)

    if vid_proc is None and img_proc is None:
        raise FileNotFoundError(
            f"edgetam_video checkpoint requires video_preprocessor_config.json or preprocessor_config.json in {model_dir}"
        )

    def check_proc(
        proc: dict[str, object], label: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
        for flag in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb"):
            if flag in proc:
                if not isinstance(proc[flag], bool):
                    raise ValueError(
                        f"edgetam_video {label}.{flag} must be a boolean, got {proc[flag]!r}"
                    )
                if proc[flag] is not True:
                    raise NotImplementedError(f"edgetam_video {label} requires {flag}=True")
        for off_flag in ("do_center_crop", "do_pad", "do_sample_frames"):
            if off_flag in proc and proc[off_flag] is not None:
                if not isinstance(proc[off_flag], bool):
                    raise ValueError(
                        f"edgetam_video {label}.{off_flag} must be a boolean, got {proc[off_flag]!r}"
                    )
                if proc[off_flag] is not False:
                    raise NotImplementedError(
                        f"edgetam_video {label} does not support {off_flag}={proc[off_flag]!r}"
                    )
        for none_field in ("crop_size", "pad_size", "fps", "num_frames"):
            if none_field in proc and proc[none_field] is not None:
                raise NotImplementedError(
                    f"edgetam_video {label} does not support {none_field}={proc[none_field]!r}"
                )
        resample = _int_field(proc, "resample", PIL_BILINEAR, minimum=0)
        if resample != PIL_BILINEAR:
            raise NotImplementedError(
                f"edgetam_video {label} supports only bilinear resample={PIL_BILINEAR}, got {resample}"
            )
        _validate_size_dict(_get(proc, "size", {"height": 1024, "width": 1024}), image_size, label)
        if "mask_size" in proc and proc["mask_size"] is not None:
            _validate_size_dict(proc["mask_size"], low_res_size, f"{label}.mask_size")
        mean = _channel_triplet(
            _get(proc, "image_mean", [0.485, 0.456, 0.406]), f"{label}.image_mean"
        )
        std = _channel_triplet(_get(proc, "image_std", [0.229, 0.224, 0.225]), f"{label}.image_std")
        rescale = _float32_field(proc, "rescale_factor", 1.0 / 255.0, positive=True)
        return mean, std, rescale

    primary = vid_proc if vid_proc is not None else img_proc
    assert primary is not None
    primary_name = (
        "video_preprocessor_config.json" if vid_proc is not None else "preprocessor_config.json"
    )
    mean, std, rescale = check_proc(primary, primary_name)
    if vid_proc is not None and img_proc is not None:
        img_mean, img_std, img_rescale = check_proc(img_proc, "preprocessor_config.json")
        if (
            img_mean != mean
            or img_std != std
            or not math.isclose(img_rescale, rescale, rel_tol=1e-7)
        ):
            raise ValueError(
                "edgetam_video video_preprocessor_config.json and preprocessor_config.json disagree on normalization"
            )

    if not normalization_is_finite(rescale, mean, std):
        raise ValueError(
            "edgetam_video rescale_factor, image_mean, and image_std do not produce finite float32 pixels"
        )

    point_pad_value = -10
    if proc_cfg is not None:
        target_size = _int_field(proc_cfg, "target_size", image_size, minimum=1)
        if target_size != image_size:
            raise ValueError(
                f"edgetam_video processor_config.json target_size={target_size} must equal image_size={image_size}"
            )
        point_pad_value = _int_field(
            proc_cfg, "point_pad_value", -10, minimum=-INT32_MAX, maximum=INT32_MAX
        )
        if point_pad_value != -10:
            raise NotImplementedError(
                f"edgetam_video supports only point_pad_value=-10, got {point_pad_value}"
            )

    return mean, std, rescale, point_pad_value


def load(model_dir: Path) -> EdgeTamVideoFamilyConfig:
    root = read_json_object(Path(model_dir) / "config.json", required=True)
    assert root is not None

    has_mt_key = "model_type" in root
    has_arch_key = "architectures" in root
    if not has_mt_key and not has_arch_key:
        raise ValueError(
            "edgetam_video requires model_type='edgetam_video' or architectures=['EdgeTamVideoModel']"
        )
    if has_mt_key:
        model_type = root["model_type"]
        if model_type != "edgetam_video":
            raise ValueError(
                f"edgetam_video requires model_type='edgetam_video', got {model_type!r}"
            )
    if has_arch_key:
        archs = root["architectures"]
        if not (isinstance(archs, list) and archs == ["EdgeTamVideoModel"]):
            raise ValueError(
                f"edgetam_video requires architectures=['EdgeTamVideoModel'], got {archs!r}"
            )

    image_size = _int_field(root, "image_size", 1024, minimum=64, maximum=4096)
    if image_size % 64 != 0:
        raise ValueError(f"edgetam_video image_size={image_size} must be divisible by 64")

    vision = _sub_dict(root, "vision_config")
    # EdgeTamVideoConfig defaults an omitted vision_config.model_type to "sam2_vision_model" (Hiera).
    vision_type = _get(vision, "model_type", "sam2_vision_model")
    if vision_type != "edgetam_vision_model":
        raise NotImplementedError(
            f"edgetam_video supports only vision_config.model_type='edgetam_vision_model', got {vision_type!r}"
        )

    has_explicit_backbone = "backbone_config" in vision and vision["backbone_config"] is not None
    backbone = _sub_dict(vision, "backbone_config") if has_explicit_backbone else {}
    backbone_type = _get(backbone, "model_type", "timm_wrapper")
    if backbone_type != "timm_wrapper":
        raise NotImplementedError(
            f"edgetam_video supports only timm_wrapper vision backbones, got {backbone_type!r}"
        )
    # Omitted backbone_config defaults to repvit_m1 in EdgeTamVisionConfig; an explicit timm_wrapper
    # dict without architecture defaults to resnet50 in TimmWrapperConfig.
    arch_raw = _get(backbone, "architecture", "resnet50") if has_explicit_backbone else "repvit_m1"
    if not isinstance(arch_raw, str):
        raise ValueError(f"edgetam_video backbone architecture must be a string, got {arch_raw!r}")
    arch_base = arch_raw.split(".", 1)[0]
    if arch_base not in REPVIT_VARIANTS:
        raise NotImplementedError(
            f"edgetam_video unsupported RepViT architecture {arch_raw!r}; supported: {sorted(REPVIT_VARIANTS)}"
        )
    embed_dims, depths, legacy = REPVIT_VARIANTS[arch_base]
    assert len(embed_dims) == 4 and len(depths) == 4

    model_args = (
        _sub_dict(backbone, "model_args")
        if "model_args" in backbone and backbone["model_args"] is not None
        else {}
    )
    if has_explicit_backbone:
        # TimmWrapperConfig defaults features_only=False when model_args omits it.
        feat_only = _bool_field(model_args, "features_only", False)
        if feat_only is not True:
            raise NotImplementedError("edgetam_video requires backbone features_only=True")
    if model_args:
        in_chans = _int_field(model_args, "in_chans", 3, minimum=1, maximum=16)
        if in_chans != 3:
            raise NotImplementedError("edgetam_video requires backbone in_chans=3")
        feat_only = _bool_field(model_args, "features_only", True)
        if feat_only is not True:
            raise NotImplementedError("edgetam_video requires backbone features_only=True")
        out_indices = _get(model_args, "out_indices", [0, 1, 2, 3])
        if (
            not isinstance(out_indices, list)
            or any(not _is_int(idx) for idx in out_indices)
            or out_indices != [0, 1, 2, 3]
        ):
            raise NotImplementedError(
                f"edgetam_video requires backbone out_indices=[0, 1, 2, 3], got {out_indices!r}"
            )

    expected_channels = list(reversed(embed_dims))
    channel_list_raw = _get(vision, "backbone_channel_list", [384, 192, 96, 48])
    if (
        not isinstance(channel_list_raw, list)
        or len(channel_list_raw) != 4
        or any(not _is_int(c) for c in channel_list_raw)
        or list(channel_list_raw) != expected_channels
    ):
        raise ValueError(
            f"edgetam_video backbone_channel_list must equal {expected_channels}, got {channel_list_raw!r}"
        )

    expected_feat_sizes = [
        [image_size // 4, image_size // 4],
        [image_size // 8, image_size // 8],
        [image_size // 16, image_size // 16],
    ]
    feat_sizes_raw = _get(vision, "backbone_feature_sizes", [[256, 256], [128, 128], [64, 64]])
    if not isinstance(feat_sizes_raw, list) or len(feat_sizes_raw) != 3:
        raise ValueError("edgetam_video backbone_feature_sizes must have 3 [H, W] pairs")
    feat_sizes = tuple(
        _int_pair(pair, f"backbone_feature_sizes[{idx}]") for idx, pair in enumerate(feat_sizes_raw)
    )
    if [list(p) for p in feat_sizes] != expected_feat_sizes:
        raise ValueError(
            f"edgetam_video backbone_feature_sizes must equal {expected_feat_sizes}, got {feat_sizes_raw!r}"
        )

    fpn_hidden_size = _int_field(vision, "fpn_hidden_size", 256, minimum=32, maximum=2048)
    if fpn_hidden_size % 8 != 0:
        raise ValueError(f"edgetam_video fpn_hidden_size={fpn_hidden_size} must be divisible by 8")
    fpn_kernel_size = _int_field(vision, "fpn_kernel_size", 1, minimum=1, maximum=7)
    fpn_stride = _int_field(vision, "fpn_stride", 1, minimum=1, maximum=1)
    fpn_padding = _int_field(vision, "fpn_padding", 0, minimum=0, maximum=3)
    if fpn_kernel_size != 1 or fpn_padding != 0:
        raise NotImplementedError("edgetam_video supports 1x1 FPN lateral convolutions only")

    top_down_raw = _get(vision, "fpn_top_down_levels", [2, 3])
    if not isinstance(top_down_raw, list) or any(
        not _is_int(x) or x < 0 or x > 3 for x in top_down_raw
    ):
        raise ValueError(
            f"edgetam_video fpn_top_down_levels must list indices in 0..3, got {top_down_raw!r}"
        )
    fpn_top_down_levels = tuple(int(x) for x in top_down_raw)
    num_feature_levels = _int_field(vision, "num_feature_levels", 3, minimum=3, maximum=3)

    prompt = _sub_dict(root, "prompt_encoder_config")
    prompt_hidden_size = _int_field(prompt, "hidden_size", 256, minimum=32, maximum=2048)
    prompt_image_size = _int_field(prompt, "image_size", 1024, minimum=64, maximum=4096)
    prompt_patch_size = _int_field(prompt, "patch_size", 16, minimum=16, maximum=16)
    prompt_mask_input_channels = _int_field(
        prompt, "mask_input_channels", 16, minimum=4, maximum=256
    )
    if prompt_mask_input_channels % 4 != 0:
        raise ValueError("edgetam_video prompt_encoder mask_input_channels must be divisible by 4")
    prompt_num_point_embeddings = _int_field(
        prompt, "num_point_embeddings", 4, minimum=4, maximum=4
    )
    prompt_hidden_act = _str_field(prompt, "hidden_act", "gelu", allowed={"gelu", "relu"})
    prompt_layer_norm_eps = _float32_field(prompt, "layer_norm_eps", 1e-6, positive=True)
    _float32_field(prompt, "scale", 1.0, positive=True)
    if prompt_image_size != image_size or prompt_hidden_size != fpn_hidden_size:
        raise ValueError("edgetam_video prompt_encoder dimensions must match vision_config")

    decoder = _sub_dict(root, "mask_decoder_config")
    decoder_hidden_size = _int_field(decoder, "hidden_size", 256, minimum=32, maximum=2048)
    decoder_hidden_act = _str_field(decoder, "hidden_act", "gelu", allowed={"gelu", "relu"})
    if decoder_hidden_act != "gelu":
        raise NotImplementedError("edgetam_video mask_decoder supports hidden_act='gelu' only")
    decoder_mlp_dim = _int_field(decoder, "mlp_dim", 2048, minimum=32, maximum=8192)
    decoder_num_hidden_layers = _int_field(decoder, "num_hidden_layers", 2, minimum=2, maximum=8)
    decoder_num_attention_heads = _int_field(
        decoder, "num_attention_heads", 8, minimum=1, maximum=64
    )
    decoder_downsample_rate = _int_field(
        decoder, "attention_downsample_rate", 2, minimum=1, maximum=8
    )
    if decoder_hidden_size != fpn_hidden_size:
        raise ValueError("edgetam_video mask_decoder hidden_size must equal fpn_hidden_size")
    if decoder_hidden_size % decoder_downsample_rate != 0:
        raise ValueError(
            "edgetam_video mask_decoder hidden_size must be divisible by attention_downsample_rate"
        )
    dec_internal = decoder_hidden_size // decoder_downsample_rate
    if (
        dec_internal % decoder_num_attention_heads != 0
        or decoder_hidden_size % decoder_num_attention_heads != 0
    ):
        raise ValueError(
            "edgetam_video mask_decoder attention dimensions must divide evenly by num_attention_heads"
        )
    decoder_num_multimask_outputs = _int_field(
        decoder, "num_multimask_outputs", 3, minimum=1, maximum=16
    )
    decoder_iou_head_depth = _int_field(decoder, "iou_head_depth", 3, minimum=2, maximum=8)
    decoder_iou_head_hidden_dim = _int_field(
        decoder, "iou_head_hidden_dim", 256, minimum=32, maximum=4096
    )
    decoder_dyn_stability = _bool_field(decoder, "dynamic_multimask_via_stability", True)
    decoder_stab_delta = _float32_field(
        decoder, "dynamic_multimask_stability_delta", 0.05, positive=True
    )
    decoder_stab_thresh = _float32_field(
        decoder, "dynamic_multimask_stability_thresh", 0.98, positive=True
    )

    num_maskmem = _int_field(
        root, "num_maskmem", 7, minimum=1, maximum=MAX_SPATIAL_MEMORY_FRAMES - 1
    )
    sigmoid_scale = _float32_field(root, "sigmoid_scale_for_mem_enc", 20.0, positive=True)
    sigmoid_bias = _float32_field(root, "sigmoid_bias_for_mem_enc", -10.0, positive=False)
    with np.errstate(all="ignore"):
        sig_lo = np.float32(0.0) * np.float32(sigmoid_scale) + np.float32(sigmoid_bias)
        sig_hi = np.float32(1.0) * np.float32(sigmoid_scale) + np.float32(sigmoid_bias)
        if not (np.isfinite(sig_lo) and np.isfinite(sig_hi)):
            raise ValueError(
                "edgetam_video sigmoid_scale_for_mem_enc and sigmoid_bias_for_mem_enc overflow float32 on [0, 1]"
            )
    enable_occ = _bool_field(root, "enable_occlusion_spatial_embedding", True)
    multimask_in_sam = _bool_field(root, "multimask_output_in_sam", True)
    multimask_min_pt = _int_field(
        root, "multimask_min_pt_num", 0, minimum=0, maximum=MAX_POINTS_PER_PROMPT
    )
    multimask_max_pt = _int_field(
        root, "multimask_max_pt_num", 1, minimum=0, maximum=MAX_POINTS_PER_PROMPT
    )
    if multimask_min_pt > multimask_max_pt:
        raise ValueError("edgetam_video multimask_min_pt_num must not exceed multimask_max_pt_num")
    multimask_tracking = _bool_field(root, "multimask_output_for_tracking", True)
    max_obj_ptrs = _int_field(root, "max_object_pointers_in_encoder", 16, minimum=1, maximum=16)
    max_cond_cap = MAX_SPATIAL_MEMORY_FRAMES - (num_maskmem - 1)
    max_cond_frames = _int_field(root, "max_cond_frame_num", -1, minimum=-1, maximum=max_cond_cap)
    if max_cond_frames in (0, 1):
        raise ValueError(
            f"edgetam_video max_cond_frame_num must be -1 or >= 2, got {max_cond_frames}"
        )
    enable_ptr_tpos = _bool_field(root, "enable_temporal_pos_encoding_for_object_pointers", True)
    if enable_ptr_tpos and max_obj_ptrs < 2:
        raise ValueError(
            "edgetam_video max_object_pointers_in_encoder must be >= 2 when temporal pointer encoding is enabled"
        )

    mem_attn_hidden = _int_field(
        root, "memory_attention_hidden_size", 256, minimum=32, maximum=2048
    )
    mem_attn_layers = _int_field(root, "memory_attention_num_layers", 2, minimum=1, maximum=16)
    mem_attn_heads = _int_field(
        root, "memory_attention_num_attention_heads", 1, minimum=1, maximum=32
    )
    mem_attn_ds = _int_field(root, "memory_attention_downsample_rate", 1, minimum=1, maximum=8)
    mem_attn_mlp = _int_field(
        root, "memory_attention_mlp_hidden_size", 2048, minimum=32, maximum=8192
    )
    mem_attn_act = _str_field(
        root, "memory_attention_mlp_hidden_act", "relu", allowed={"relu", "gelu"}
    )
    mem_attn_theta = _float32_field(root, "memory_attention_rope_theta", 10000.0, positive=True)
    feat_grid = image_size // 16
    rope_feat_sizes = _int_pair(
        _get(root, "memory_attention_rope_feat_sizes", [64, 64]),
        "memory_attention_rope_feat_sizes",
    )
    if rope_feat_sizes != (feat_grid, feat_grid):
        raise ValueError(
            f"edgetam_video memory_attention_rope_feat_sizes={rope_feat_sizes} must match {(feat_grid, feat_grid)}"
        )
    if mem_attn_hidden != fpn_hidden_size:
        raise ValueError("edgetam_video memory_attention_hidden_size must equal fpn_hidden_size")
    if mem_attn_hidden % (mem_attn_ds * mem_attn_heads) != 0:
        raise ValueError(
            "edgetam_video memory_attention_hidden_size is not divisible by downsample_rate * heads"
        )
    rope_dim = mem_attn_hidden // (mem_attn_ds * mem_attn_heads)
    if rope_dim % 4 != 0:
        raise ValueError(
            "edgetam_video memory_attention RoPE head dimension must be divisible by 4"
        )

    perc_latents_1d = _int_field(
        root, "perceiver_resampler_num_latents", 256, minimum=0, maximum=1024
    )
    perc_latents_2d = _int_field(
        root, "perceiver_resampler_num_latents_2d", 256, minimum=0, maximum=1024
    )
    if perc_latents_1d + perc_latents_2d <= 0:
        raise ValueError("edgetam_video perceiver resampler requires at least one latent token")
    perc_hidden = _int_field(root, "perceiver_resampler_hidden_size", 64, minimum=16, maximum=1024)
    perc_mlp = _int_field(
        root, "perceiver_resampler_mlp_intermediate_size", 256, minimum=16, maximum=4096
    )
    perc_heads = _int_field(
        root, "perceiver_resampler_num_attention_heads", 1, minimum=1, maximum=32
    )
    perc_head_dim = _int_field(
        root, "perceiver_resampler_attention_head_dim", 64, minimum=8, maximum=512
    )
    perc_layers = _int_field(root, "perceiver_resampler_num_layers", 2, minimum=1, maximum=12)
    if perc_hidden % 4 != 0:
        raise ValueError(
            "edgetam_video perceiver_resampler_hidden_size must be divisible by 4 for 2D sine/cos embeddings"
        )
    if perc_latents_1d > 0 and perc_heads * perc_head_dim != perc_hidden:
        raise ValueError(
            "edgetam_video perceiver 1D positional encoding requires num_attention_heads * attention_head_dim == hidden_size"
        )

    rope_k_sizes = _int_pair(
        _get(root, "memory_attention_rope_k_sizes", [16, 16]), "memory_attention_rope_k_sizes"
    )
    if perc_latents_2d > 0:
        win_dim = math.isqrt(perc_latents_2d)
        if win_dim * win_dim != perc_latents_2d or feat_grid % win_dim != 0:
            raise ValueError(
                "edgetam_video perceiver_resampler_num_latents_2d must be a square dividing feature grid"
            )
        if rope_k_sizes != (win_dim, win_dim):
            raise ValueError(
                f"edgetam_video memory_attention_rope_k_sizes={rope_k_sizes} must match {(win_dim, win_dim)}"
            )
    elif rope_k_sizes[0] * rope_k_sizes[1] != 0:
        raise NotImplementedError("edgetam_video requires perceiver_resampler_num_latents_2d > 0")

    with np.errstate(all="ignore"):
        rope_exps = np.arange(0, rope_dim, 4, dtype=np.float32)[: rope_dim // 4] / np.float32(
            rope_dim
        )
        rope_denom = np.float32(mem_attn_theta) ** rope_exps
        rope_freqs = np.float32(1.0) / rope_denom
        max_coord = np.float32(
            max(rope_feat_sizes[0], rope_feat_sizes[1], rope_k_sizes[0], rope_k_sizes[1])
        )
        max_angles = max_coord * rope_freqs
        if (
            not np.all(np.isfinite(rope_denom))
            or np.any(rope_denom <= 0)
            or not np.all(np.isfinite(rope_freqs))
            or not np.all(np.isfinite(max_angles))
            or not np.all(np.isfinite(np.cos(max_angles)))
            or not np.all(np.isfinite(np.sin(max_angles)))
        ):
            raise ValueError(
                f"edgetam_video memory_attention_rope_theta={mem_attn_theta!r} produces non-finite float32 RoPE frequencies"
            )

    mem_enc_hidden = _int_field(root, "memory_encoder_hidden_size", 256, minimum=32, maximum=2048)
    mem_enc_out_ch = _int_field(
        root, "memory_encoder_output_channels", 64, minimum=16, maximum=1024
    )
    if mem_enc_hidden != fpn_hidden_size or mem_enc_out_ch != perc_hidden:
        raise ValueError(
            "edgetam_video memory_encoder channels must match FPN and perceiver hidden sizes"
        )
    if fpn_hidden_size % mem_enc_out_ch != 0 or mem_enc_out_ch % 2 != 0:
        raise ValueError(
            "edgetam_video fpn_hidden_size must be an even multiple of memory_encoder_output_channels"
        )
    splits = fpn_hidden_size // mem_enc_out_ch
    max_possible_ptrs = max_cond_cap + (max_obj_ptrs - 1)
    if max_possible_ptrs * splits > MAX_OBJECT_POINTER_TOKENS:
        raise ValueError(
            "edgetam_video conditioning + recent pointer tokens exceed runtime pointer token limit"
        )

    md_embed = _int_field(root, "mask_downsampler_embed_dim", 256, minimum=32, maximum=2048)
    md_ks = _int_field(root, "mask_downsampler_kernel_size", 3, minimum=1, maximum=7)
    md_stride = _int_field(root, "mask_downsampler_stride", 2, minimum=2, maximum=2)
    md_pad = _int_field(root, "mask_downsampler_padding", 1, minimum=0, maximum=3)
    md_total_stride = _int_field(root, "mask_downsampler_total_stride", 16, minimum=16, maximum=16)
    md_act = _str_field(root, "mask_downsampler_hidden_act", "gelu", allowed={"gelu", "relu"})
    if md_embed != mem_enc_hidden:
        raise ValueError(
            "edgetam_video mask_downsampler_embed_dim must equal memory_encoder_hidden_size"
        )
    num_md_layers = int(math.log2(md_total_stride) // math.log2(md_stride))
    cur_md_sz = image_size
    for _ in range(num_md_layers):
        if cur_md_sz + 2 * md_pad < md_ks:
            raise ValueError("edgetam_video mask_downsampler kernel exceeds padded spatial size")
        cur_md_sz = (cur_md_sz + 2 * md_pad - md_ks) // md_stride + 1
    if cur_md_sz != feat_grid:
        raise ValueError(
            f"edgetam_video mask_downsampler output size {cur_md_sz}x{cur_md_sz} must match feature grid {feat_grid}x{feat_grid}"
        )

    mf_layers = _int_field(root, "memory_fuser_num_layers", 2, minimum=1, maximum=12)
    mf_embed = _int_field(root, "memory_fuser_embed_dim", 256, minimum=32, maximum=2048)
    mf_inter = _int_field(root, "memory_fuser_intermediate_dim", 1024, minimum=32, maximum=8192)
    mf_ks = _int_field(root, "memory_fuser_kernel_size", 7, minimum=1, maximum=15)
    mf_pad = _int_field(root, "memory_fuser_padding", 3, minimum=0, maximum=7)
    mf_act = _str_field(root, "memory_fuser_hidden_act", "gelu", allowed={"gelu", "relu"})
    _float32_field(root, "memory_fuser_layer_scale_init_value", 1e-6, positive=True)
    if mf_embed != mem_enc_hidden or mf_ks != 2 * mf_pad + 1:
        raise ValueError(
            "edgetam_video memory_fuser dimensions must preserve spatial size and hidden width"
        )

    low_res_size = 4 * image_size // prompt_patch_size
    spatial_mem_tokens = perc_latents_1d + perc_latents_2d
    vision_feat_bytes = (
        low_res_size * low_res_size * (fpn_hidden_size // 8)
        + (feat_grid * 2) * (feat_grid * 2) * (fpn_hidden_size // 4)
        + feat_grid * feat_grid * fpn_hidden_size
    ) * 4
    frame_out_bytes = (
        low_res_size * low_res_size + fpn_hidden_size + spatial_mem_tokens * mem_enc_out_ch
    ) * 4
    min_session_footprint = (
        image_size * image_size * 3
        + vision_feat_bytes
        + image_size * image_size * 4
        + 2 * frame_out_bytes
    )
    if min_session_footprint > DEFAULT_SESSION_BUDGET_BYTES:
        raise ValueError(
            f"edgetam_video minimum session footprint ({min_session_footprint} B) exceeds runtime 512 MiB cap"
        )
    seq_q = feat_grid * feat_grid
    max_mem_seq = MAX_SPATIAL_MEMORY_FRAMES * spatial_mem_tokens + MAX_OBJECT_POINTER_TOKENS
    self_attn_score_bytes = mem_attn_heads * seq_q * seq_q * 4
    cross_attn_score_bytes = mem_attn_heads * seq_q * max_mem_seq * 4
    perc_attn_score_bytes = perc_heads * spatial_mem_tokens * (seq_q + spatial_mem_tokens) * 4
    if (
        max(self_attn_score_bytes, cross_attn_score_bytes, perc_attn_score_bytes)
        > MAX_ATTENTION_SCORE_BYTES
    ):
        raise ValueError(
            "edgetam_video attention score tensor exceeds 1 GiB logical workspace bound"
        )
    mean, std, rescale, point_pad = _load_processor_settings(
        Path(model_dir), image_size, low_res_size
    )

    return EdgeTamVideoFamilyConfig(
        image_size=image_size,
        image_mean=mean,
        image_std=std,
        rescale_factor=rescale,
        point_pad_value=point_pad,
        backbone_architecture=arch_base,
        backbone_embed_dims=(embed_dims[0], embed_dims[1], embed_dims[2], embed_dims[3]),
        backbone_depths=(depths[0], depths[1], depths[2], depths[3]),
        backbone_legacy=legacy,
        backbone_channel_list=(
            expected_channels[0],
            expected_channels[1],
            expected_channels[2],
            expected_channels[3],
        ),
        backbone_feature_sizes=(feat_sizes[0], feat_sizes[1], feat_sizes[2]),
        fpn_hidden_size=fpn_hidden_size,
        fpn_kernel_size=fpn_kernel_size,
        fpn_stride=fpn_stride,
        fpn_padding=fpn_padding,
        fpn_top_down_levels=fpn_top_down_levels,
        num_feature_levels=num_feature_levels,
        prompt_hidden_size=prompt_hidden_size,
        prompt_image_size=prompt_image_size,
        prompt_patch_size=prompt_patch_size,
        prompt_mask_input_channels=prompt_mask_input_channels,
        prompt_num_point_embeddings=prompt_num_point_embeddings,
        prompt_hidden_act=prompt_hidden_act,
        prompt_layer_norm_eps=prompt_layer_norm_eps,
        decoder_hidden_size=decoder_hidden_size,
        decoder_hidden_act=decoder_hidden_act,
        decoder_mlp_dim=decoder_mlp_dim,
        decoder_num_hidden_layers=decoder_num_hidden_layers,
        decoder_num_attention_heads=decoder_num_attention_heads,
        decoder_attention_downsample_rate=decoder_downsample_rate,
        decoder_num_multimask_outputs=decoder_num_multimask_outputs,
        decoder_iou_head_depth=decoder_iou_head_depth,
        decoder_iou_head_hidden_dim=decoder_iou_head_hidden_dim,
        decoder_dynamic_multimask_via_stability=decoder_dyn_stability,
        decoder_dynamic_multimask_stability_delta=decoder_stab_delta,
        decoder_dynamic_multimask_stability_thresh=decoder_stab_thresh,
        num_maskmem=num_maskmem,
        sigmoid_scale_for_mem_enc=sigmoid_scale,
        sigmoid_bias_for_mem_enc=sigmoid_bias,
        enable_occlusion_spatial_embedding=enable_occ,
        multimask_output_in_sam=multimask_in_sam,
        multimask_min_pt_num=multimask_min_pt,
        multimask_max_pt_num=multimask_max_pt,
        multimask_output_for_tracking=multimask_tracking,
        max_object_pointers_in_encoder=max_obj_ptrs,
        max_cond_frame_num=max_cond_frames,
        enable_temporal_pos_encoding_for_object_pointers=enable_ptr_tpos,
        memory_attention_hidden_size=mem_attn_hidden,
        memory_attention_num_layers=mem_attn_layers,
        memory_attention_num_attention_heads=mem_attn_heads,
        memory_attention_downsample_rate=mem_attn_ds,
        memory_attention_mlp_hidden_size=mem_attn_mlp,
        memory_attention_mlp_hidden_act=mem_attn_act,
        memory_attention_rope_theta=mem_attn_theta,
        memory_attention_rope_feat_sizes=rope_feat_sizes,
        memory_attention_rope_k_sizes=rope_k_sizes,
        perceiver_num_latents=perc_latents_1d,
        perceiver_num_latents_2d=perc_latents_2d,
        perceiver_hidden_size=perc_hidden,
        perceiver_mlp_intermediate_size=perc_mlp,
        perceiver_num_attention_heads=perc_heads,
        perceiver_attention_head_dim=perc_head_dim,
        perceiver_num_layers=perc_layers,
        memory_encoder_hidden_size=mem_enc_hidden,
        memory_encoder_output_channels=mem_enc_out_ch,
        mask_downsampler_embed_dim=md_embed,
        mask_downsampler_kernel_size=md_ks,
        mask_downsampler_stride=md_stride,
        mask_downsampler_padding=md_pad,
        mask_downsampler_total_stride=md_total_stride,
        mask_downsampler_hidden_act=md_act,
        memory_fuser_num_layers=mf_layers,
        memory_fuser_embed_dim=mf_embed,
        memory_fuser_intermediate_dim=mf_inter,
        memory_fuser_kernel_size=mf_ks,
        memory_fuser_padding=mf_pad,
        memory_fuser_hidden_act=mf_act,
    )
