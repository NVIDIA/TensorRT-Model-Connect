# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DiT configuration, PyTorch checkpoint headers, and build options."""

from __future__ import annotations

import io
import json
import pickletools
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from families.dit.checkpoint import (
    DIT_NUM_CLASSES,
    expected_transformer_shapes,
    expected_vae_decoder_shapes,
    load_transformer_weights,
    load_vae_decoder_weights,
    validate_snapshot,
)
from families.dit.model import build
from tensorrt_model_connect import BuildRequest


def _make_id2label() -> dict[str, str]:
    labels = {str(i): f"class_{i}" for i in range(DIT_NUM_CLASSES)}
    labels["0"] = "tench, Tinca tinca"
    labels["1"] = "goldfish, panda"
    labels["2"] = "giant panda, panda"
    return labels


def _write_tiny_snapshot(
    root: Path,
    *,
    legacy_vae_attn: bool = True,
    omit_defaults: bool = False,
    single_vae_block: bool = False,
) -> None:
    (root / "transformer").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    (root / "scheduler").mkdir(parents=True)

    model_index = {
        "_class_name": "DiTPipeline",
        "scheduler": ["diffusers", "DDIMScheduler"],
        "transformer": [
            "diffusers",
            "DiTTransformer2DModel" if omit_defaults else "Transformer2DModel",
        ],
        "vae": ["diffusers", "AutoencoderKL"],
        "id2label": _make_id2label(),
    }
    (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")

    t_cfg: dict = {
        "num_attention_heads": 2,
        "attention_head_dim": 4,
        "in_channels": 4,
        "out_channels": 8,
        "num_layers": 1,
        "sample_size": 8,
        "patch_size": 2,
    }
    if omit_defaults:
        t_cfg["_class_name"] = "DiTTransformer2DModel"
    else:
        t_cfg.update(
            {
                "_class_name": "Transformer2DModel",
                "num_embeds_ada_norm": DIT_NUM_CLASSES,
                "activation_fn": "gelu-approximate",
                "attention_bias": True,
                "norm_type": "ada_norm_zero",
                "norm_elementwise_affine": False,
                "norm_eps": 1e-5,
            }
        )
    (root / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")

    if single_vae_block:
        v_cfg: dict = {
            "latent_channels": 4,
            "norm_num_groups": 32,
        }
    else:
        v_cfg = {
            "block_out_channels": [32, 64],
            "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
            "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
            "latent_channels": 4,
            "norm_num_groups": 32,
        }
    if not omit_defaults:
        v_cfg.update(
            {
                "_class_name": "AutoencoderKL",
                "act_fn": "silu",
                "in_channels": 3,
                "out_channels": 3,
                "layers_per_block": 1,
                "sample_size": 16,
                "scaling_factor": 0.18215,
            }
        )
    (root / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")

    s_cfg: dict = {"num_train_timesteps": 10}
    if not omit_defaults:
        s_cfg.update(
            {
                "_class_name": "DDIMScheduler",
                "beta_start": 0.0001,
                "beta_end": 0.02,
                "beta_schedule": "linear",
                "clip_sample": False,
                "set_alpha_to_one": True,
                "steps_offset": 0,
                "prediction_type": "epsilon",
                "timestep_spacing": "leading",
            }
        )
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps(s_cfg), encoding="utf-8")

    (root / "transformer" / "diffusion_pytorch_model.bin").write_bytes(b"placeholder")
    (root / "vae" / "diffusion_pytorch_model.bin").write_bytes(b"placeholder")
    meta = validate_snapshot(root)

    t_state = {
        name: torch.full(shape, 0.01, dtype=torch.float32)
        for name, shape in expected_transformer_shapes(meta.transformer).items()
    }
    torch.save(t_state, root / "transformer" / "diffusion_pytorch_model.bin")

    v_state = {
        name: torch.full(shape, 0.01, dtype=torch.float32)
        for name, shape in expected_vae_decoder_shapes(
            meta.vae, legacy_mid_attention=legacy_vae_attn
        ).items()
    }
    v_state["encoder.conv_in.weight"] = torch.zeros((32, 3, 3, 3), dtype=torch.float32)
    v_state["quant_conv.weight"] = torch.zeros((8, 8, 1, 1), dtype=torch.float32)
    torch.save(v_state, root / "vae" / "diffusion_pytorch_model.bin")


def test_validate_snapshot_and_omitted_defaults_and_label_collision_order(tmp_path: Path) -> None:
    # Single-block omitted VAE defaults match AutoencoderKL ([64], ["UpDecoderBlock2D"]).
    _write_tiny_snapshot(tmp_path, legacy_vae_attn=True, omit_defaults=True, single_vae_block=True)
    meta = validate_snapshot(tmp_path)
    assert meta.image_size == 8
    assert meta.transformer.out_channels == 8
    assert meta.transformer.num_embeds_ada_norm == DIT_NUM_CLASSES
    assert meta.vae.block_out_channels == (64,)
    assert meta.vae.scaling_factor == pytest.approx(0.18215)
    assert meta.label_to_id["tench"] == 0
    assert meta.label_to_id["Tinca tinca"] == 0
    assert meta.label_to_id["goldfish"] == 1
    assert meta.label_to_id["panda"] == 2

    t_weights = load_transformer_weights(tmp_path, meta.transformer)
    assert "pos_embed.proj.weight" in t_weights
    v_weights = load_vae_decoder_weights(tmp_path, meta.vae)
    assert "decoder.mid_block.attentions.0.to_q.weight" in v_weights
    assert "decoder.mid_block.attentions.0.to_out.0.bias" in v_weights
    assert "encoder.conv_in.weight" not in v_weights


def test_modern_vae_attention_keys_load_cleanly(tmp_path: Path) -> None:
    _write_tiny_snapshot(tmp_path, legacy_vae_attn=False, omit_defaults=False)
    meta = validate_snapshot(tmp_path)
    assert meta.image_size == 16
    v_weights = load_vae_decoder_weights(tmp_path, meta.vae)
    assert "decoder.mid_block.attentions.0.to_k.weight" in v_weights


def test_strict_json_and_config_rejections(tmp_path: Path) -> None:
    _write_tiny_snapshot(tmp_path)
    t_path = tmp_path / "transformer" / "config.json"
    v_path = tmp_path / "vae" / "config.json"
    s_path = tmp_path / "scheduler" / "scheduler_config.json"
    mi_path = tmp_path / "model_index.json"

    orig_t = t_path.read_text(encoding="utf-8")
    orig_v = v_path.read_text(encoding="utf-8")
    orig_s = s_path.read_text(encoding="utf-8")
    orig_mi = mi_path.read_text(encoding="utf-8")

    # Duplicate key rejection.
    t_path.write_text('{"in_channels": 4, "in_channels": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON"):
        validate_snapshot(tmp_path)

    # Raw NUL and non-finite JSON literal (in an unconsumed extra field) rejection.
    t_path.write_text(orig_t + "\x00", encoding="utf-8")
    with pytest.raises(ValueError, match="NUL"):
        validate_snapshot(tmp_path)

    t_path.write_text(orig_t[:-1] + ', "unused_extra_field": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON literal"):
        validate_snapshot(tmp_path)

    t_path.write_text(orig_t[:-1] + ', "unused_extra_field": 1e400}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON float literal"):
        validate_snapshot(tmp_path)

    # Omitted out_channels vs explicit null out_channels rejected separately.
    bad = json.loads(orig_t)
    del bad["out_channels"]
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required integer field 'out_channels'"):
        validate_snapshot(tmp_path)

    bad = json.loads(orig_t)
    bad["out_channels"] = None
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="out_channels must be an integer"):
        validate_snapshot(tmp_path)

    # Non-1000 and null num_embeds_ada_norm rejected.
    bad = json.loads(orig_t)
    bad["num_embeds_ada_norm"] = 10
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="num_embeds_ada_norm=1000"):
        validate_snapshot(tmp_path)

    bad = json.loads(orig_t)
    bad["num_embeds_ada_norm"] = None
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="num_embeds_ada_norm"):
        validate_snapshot(tmp_path)

    # Float and bool masquerading as integer rejected.
    for bogus in (4.0, True):
        bad = json.loads(orig_t)
        bad["in_channels"] = bogus
        t_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="must be an integer"):
            validate_snapshot(tmp_path)

    # Subnormal/zero FP32 norm_eps (1e-50) rejected.
    bad = json.loads(orig_t)
    bad["norm_eps"] = 1e-50
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="norm_eps"):
        validate_snapshot(tmp_path)

    # Oversized patch_size^2 * out_channels (> 65,536) rejected during config validation.
    bad = json.loads(orig_t)
    bad["in_channels"] = 64
    bad["out_channels"] = 128
    bad["sample_size"] = 32
    bad["patch_size"] = 32
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="patch projection rows"):
        validate_snapshot(tmp_path)

    # Oversized latent sample_size rejected before allocation.
    bad = json.loads(orig_t)
    bad["sample_size"] = 1024
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="sample_size"):
        validate_snapshot(tmp_path)
    t_path.write_text(orig_t, encoding="utf-8")

    # Legacy Transformer2DModel in model_index.json with omitted norm_type fails, whereas
    # DiTTransformer2DModel in model_index.json succeeds even if component _class_name is legacy.
    bad = json.loads(orig_t)
    del bad["norm_type"]
    bad["_class_name"] = "DiTTransformer2DModel"
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit norm_type='ada_norm_zero'"):
        validate_snapshot(tmp_path)

    mi_modern = json.loads(orig_mi)
    mi_modern["transformer"] = ["diffusers", "DiTTransformer2DModel"]
    mi_path.write_text(json.dumps(mi_modern), encoding="utf-8")
    assert validate_snapshot(tmp_path).transformer.inner_dim == 8
    bad["_class_name"] = "Transformer2DModel"
    t_path.write_text(json.dumps(bad), encoding="utf-8")
    assert validate_snapshot(tmp_path).transformer.inner_dim == 8
    mi_path.write_text(orig_mi, encoding="utf-8")
    t_path.write_text(orig_t, encoding="utf-8")

    # Omitting up_block_types or down_block_types when block_out_channels has 2 entries must fail.
    for block_key in ("up_block_types", "down_block_types"):
        bad_v = json.loads(orig_v)
        del bad_v[block_key]
        v_path.write_text(json.dumps(bad_v), encoding="utf-8")
        with pytest.raises(ValueError, match=block_key):
            validate_snapshot(tmp_path)

    # Tiny vae scaling_factor overflowing FP32 reciprocal or huge int overflowing float() rejected.
    bad_v = json.loads(orig_v)
    bad_v["scaling_factor"] = 1e-45
    v_path.write_text(json.dumps(bad_v), encoding="utf-8")
    with pytest.raises(ValueError, match="scaling_factor"):
        validate_snapshot(tmp_path)
    bad_v["scaling_factor"] = 10**400
    v_path.write_text(json.dumps(bad_v), encoding="utf-8")
    with pytest.raises(ValueError, match="scaling_factor"):
        validate_snapshot(tmp_path)
    v_path.write_text(orig_v, encoding="utf-8")

    # Oversized num_train_timesteps and unsupported timestep_spacing rejected.
    bad_s = json.loads(orig_s)
    bad_s["num_train_timesteps"] = 200_000
    s_path.write_text(json.dumps(bad_s), encoding="utf-8")
    with pytest.raises(ValueError, match="num_train_timesteps"):
        validate_snapshot(tmp_path)

    bad_s = json.loads(orig_s)
    bad_s["timestep_spacing"] = "trailing"
    s_path.write_text(json.dumps(bad_s), encoding="utf-8")
    with pytest.raises(ValueError, match="leading"):
        validate_snapshot(tmp_path)

    bad_s = json.loads(orig_s)
    bad_s["rescale_betas_zero_snr"] = True
    bad_s["prediction_type"] = "v_prediction"
    s_path.write_text(json.dumps(bad_s), encoding="utf-8")
    with pytest.raises(ValueError, match="rescale_betas_zero_snr"):
        validate_snapshot(tmp_path)

    for bad_clip_range in (1e100, 1e-50):
        bad_s = json.loads(orig_s)
        bad_s["clip_sample"] = True
        bad_s["clip_sample_range"] = bad_clip_range
        s_path.write_text(json.dumps(bad_s), encoding="utf-8")
        with pytest.raises(ValueError, match="clip_sample_range"):
            validate_snapshot(tmp_path)

    # Long high-beta schedule whose float64 cumulative product underflows normal float32 is rejected.
    bad_s = json.loads(orig_s)
    bad_s["num_train_timesteps"] = 100_000
    bad_s["beta_start"] = 0.01
    bad_s["beta_end"] = 0.02
    s_path.write_text(json.dumps(bad_s), encoding="utf-8")
    with pytest.raises(ValueError, match="alphas_cumprod"):
        validate_snapshot(tmp_path)
    s_path.write_text(orig_s, encoding="utf-8")

    # Non-canonical id2label key ("00") and conflicting numeric alias ("5" under key "1") rejected.
    mi = json.loads(orig_mi)
    del mi["id2label"]["0"]
    mi["id2label"]["00"] = "tench"
    mi_path.write_text(json.dumps(mi), encoding="utf-8")
    with pytest.raises(ValueError, match="leading zeros"):
        validate_snapshot(tmp_path)

    mi = json.loads(orig_mi)
    mi["id2label"]["1"] = "goldfish, 5"
    mi_path.write_text(json.dumps(mi), encoding="utf-8")
    with pytest.raises(ValueError, match="numeric alias"):
        validate_snapshot(tmp_path)

    mi_path.write_text(
        orig_mi.replace('"tench, Tinca tinca"', '"tench\\u0000bad, Tinca tinca"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NUL"):
        validate_snapshot(tmp_path)
    mi_path.write_text(orig_mi, encoding="utf-8")

    # Derived image_size (> 1024x1024) rejected specifically on image_size when attention and
    # feature-map activations remain within budget (16 channels x 7 blocks -> scale 64 * 32 = 2048).
    bad_v = json.loads(orig_v)
    bad_v["block_out_channels"] = [16] * 7
    bad_v["norm_num_groups"] = 16
    bad_v["down_block_types"] = ["DownEncoderBlock2D"] * 7
    bad_v["up_block_types"] = ["UpDecoderBlock2D"] * 7
    v_path.write_text(json.dumps(bad_v), encoding="utf-8")
    bad_t = json.loads(orig_t)
    bad_t["sample_size"] = 32
    t_path.write_text(json.dumps(bad_t), encoding="utf-8")
    with pytest.raises(ValueError, match="derived image_size=2048"):
        validate_snapshot(tmp_path)
    t_path.write_text(orig_t, encoding="utf-8")
    v_path.write_text(orig_v, encoding="utf-8")

    # Oversized JSON configuration (> 4 MiB) rejected before parsing.
    mi_path.write_bytes(b'{"a":"' + (b"x" * (4 * 1024 * 1024 + 16)) + b'"}')
    with pytest.raises(ValueError, match="JSON file size"):
        validate_snapshot(tmp_path)
    mi_path.write_text(orig_mi, encoding="utf-8")


def test_checkpoint_weight_shape_dtype_and_nan_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tiny_snapshot(tmp_path)
    meta = validate_snapshot(tmp_path)
    bin_path = tmp_path / "transformer" / "diffusion_pytorch_model.bin"
    good_state = torch.load(bin_path, map_location="cpu", weights_only=True)

    # FP32 / FP16 / BF16 signed values match independent torch.load, and missing torch raises clearly.
    mixed_state = {}
    for idx, (k, v) in enumerate(good_state.items()):
        vals = torch.linspace(-1.75, 1.25, steps=v.numel(), dtype=torch.float32).reshape(v.shape)
        if idx % 3 == 1:
            mixed_state[k] = vals.to(torch.float16)
        elif idx % 3 == 2:
            mixed_state[k] = vals.to(torch.bfloat16)
        else:
            mixed_state[k] = vals
    torch.save(mixed_state, bin_path)
    independent = {
        k: t.to(torch.float32).numpy()
        for k, t in torch.load(bin_path, map_location="cpu", weights_only=True).items()
    }
    loaded_mixed = load_transformer_weights(tmp_path, meta.transformer)
    for k, expected_arr in independent.items():
        np.testing.assert_array_equal(loaded_mixed[k], expected_arr)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", None)
        with pytest.raises(RuntimeError, match="requires torch"):
            load_transformer_weights(tmp_path, meta.transformer)

    # 7-argument _rebuild_tensor_v2 negative-view metadata is rejected instead of dropping sign flag.
    neg_view_state = dict(good_state)
    neg_view_state["pos_embed.proj.bias"] = torch._neg_view(
        torch.ones_like(good_state["pos_embed.proj.bias"])
    )
    torch.save(neg_view_state, bin_path)
    with pytest.raises(ValueError, match="unsupported header constructor call or tensor metadata"):
        load_transformer_weights(tmp_path, meta.transformer)

    # Compressed ZIP member (DEFLATED / LZMA) rejected before decompression.
    torch.save(good_state, bin_path)
    raw_entries: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(bin_path, mode="r") as src_zf:
        for zi in src_zf.infolist():
            raw_entries.append((zi.filename, src_zf.read(zi)))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as dst_zf:
        for fname, payload in raw_entries:
            dst_zf.writestr(fname, payload)
    bin_path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError, match="unsupported compressed ZIP member"):
        load_transformer_weights(tmp_path, meta.transformer)

    # Duplicate tensor key inside a valid loadable data.pkl header is rejected, while the
    # unmodified stored entries load cleanly.
    clean_buf = io.BytesIO()
    with zipfile.ZipFile(clean_buf, mode="w", compression=zipfile.ZIP_STORED) as dst_zf:
        for fname, payload in raw_entries:
            dst_zf.writestr(fname, payload)
    bin_path.write_bytes(clean_buf.getvalue())
    assert "pos_embed.proj.bias" in load_transformer_weights(tmp_path, meta.transformer)

    # Find memo ID of the reconstructed pos_embed.proj.bias tensor (second REDUCE after its key,
    # since the first REDUCE builds the empty backward-hooks OrderedDict); confirm injecting that
    # memo under a fresh key produces a valid tensor ('weight mismatch'), while injecting it under
    # pos_embed.proj.bias triggers 'duplicate tensor key'.
    orig_pkl = next(p for fn, p in raw_entries if fn.endswith("/data.pkl") or fn == "data.pkl")
    ops = list(pickletools.genops(io.BytesIO(orig_pkl)))
    tensor_memo_id = None
    after_bias_key = False
    reduces_after_key = 0
    for idx_op, (op, arg, _pos) in enumerate(ops):
        if arg == "pos_embed.proj.bias":
            after_bias_key = True
        elif after_bias_key and op.name == "REDUCE":
            reduces_after_key += 1
            if (
                reduces_after_key == 2
                and idx_op + 1 < len(ops)
                and ops[idx_op + 1][0].name in ("BINPUT", "LONG_BINPUT")
            ):
                tensor_memo_id = int(ops[idx_op + 1][1])
                break
    assert tensor_memo_id is not None and orig_pkl.endswith(b".")
    get_op = (
        bytes([ord("h"), tensor_memo_id])
        if tensor_memo_id < 256
        else b"j" + tensor_memo_id.to_bytes(4, "little")
    )
    suffix = b"b." if orig_pkl.endswith(b"}b.") else b"."
    for injected_key, expected_err in (
        (b"extra_valid_tensor", "weight mismatch"),
        (b"pos_embed.proj.bias", "duplicate tensor key"),
    ):
        injected_pkl = (
            orig_pkl[: -len(suffix)]
            + b"X"
            + len(injected_key).to_bytes(4, "little")
            + injected_key
            + get_op
            + b"s"
            + suffix
        )
        dup_buf = io.BytesIO()
        with zipfile.ZipFile(dup_buf, mode="w", compression=zipfile.ZIP_STORED) as dst_zf:
            for fname, payload in raw_entries:
                dst_zf.writestr(
                    fname,
                    injected_pkl
                    if (fname.endswith("/data.pkl") or fname == "data.pkl")
                    else payload,
                )
        bin_path.write_bytes(dup_buf.getvalue())
        with pytest.raises(ValueError, match=expected_err):
            load_transformer_weights(tmp_path, meta.transformer)

    # Corrupted byte well beyond the final requested slice AND zipfile's 4 KiB read-ahead buffer
    # (via _stream_storage_slices on a 128 KiB stored entry reading only bytes [0..32)) fails CRC-32.
    from families.dit.checkpoint import _stream_storage_slices

    crc_member = io.BytesIO()
    with zipfile.ZipFile(crc_member, mode="w", compression=zipfile.ZIP_STORED) as zf_w:
        zf_w.writestr("archive/data/0", b"\x00" * (128 * 1024))
    corrupted_zip = bytearray(crc_member.getvalue())
    with zipfile.ZipFile(io.BytesIO(corrupted_zip), mode="r") as zf_r:
        zi0 = zf_r.getinfo("archive/data/0")
    nlen = int.from_bytes(corrupted_zip[zi0.header_offset + 26 : zi0.header_offset + 28], "little")
    elen = int.from_bytes(corrupted_zip[zi0.header_offset + 28 : zi0.header_offset + 30], "little")
    corrupted_zip[zi0.header_offset + 30 + nlen + elen + 128 * 1024 - 1] ^= 0xFF
    with zipfile.ZipFile(io.BytesIO(corrupted_zip), mode="r") as zf_bad:
        with pytest.raises(zipfile.BadZipFile):
            _stream_storage_slices(zf_bad, "archive/data/0", [(0, 32, "b", (8,), torch.float32)])

    # Conflicting storage dtypes (HalfStorage vs BFloat16Storage) referencing the same storage key
    # are rejected before reading storage bytes.
    dim = meta.transformer.inner_dim
    fp16_bf16 = dict(good_state)
    buf_f16 = torch.zeros((3 * dim,), dtype=torch.float16)
    buf_bf16 = torch.zeros((3 * dim,), dtype=torch.bfloat16)
    fp16_bf16["pos_embed.proj.bias"] = buf_f16[:dim]
    fp16_bf16["proj_out_1.bias"] = buf_bf16[dim : 3 * dim]
    torch.save(fp16_bf16, bin_path)
    conflict_entries: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(bin_path, mode="r") as zf_c:
        raw_c = [(zi.filename, zf_c.read(zi)) for zi in zf_c.infolist()]
    pkl_c = next(p for fn, p in raw_c if fn.endswith("/data.pkl") or fn == "data.pkl")
    # Locate the unique storage keys of HalfStorage and BFloat16Storage in pkl_c via genops.
    ops_c = list(pickletools.genops(io.BytesIO(pkl_c)))
    f16_key = bf16_key = None
    for idx_c, (op, arg, _pos) in enumerate(ops_c):
        if op.name == "GLOBAL" and arg == "torch HalfStorage":
            f16_key = str(ops_c[idx_c + 2][1])
        elif op.name == "GLOBAL" and arg == "torch BFloat16Storage":
            bf16_key = str(ops_c[idx_c + 2][1])
    assert f16_key is not None and bf16_key is not None and len(f16_key) == len(bf16_key)
    patched_pkl = pkl_c.replace(
        b"\x8c" + bytes([len(bf16_key)]) + bf16_key.encode("ascii"),
        b"\x8c" + bytes([len(f16_key)]) + f16_key.encode("ascii"),
    ).replace(
        b"X" + len(bf16_key).to_bytes(4, "little") + bf16_key.encode("ascii"),
        b"X" + len(f16_key).to_bytes(4, "little") + f16_key.encode("ascii"),
    )
    for fn, payload in raw_c:
        if fn.endswith(f"/data/{bf16_key}"):
            continue
        conflict_entries.append(
            (fn, patched_pkl if (fn.endswith("/data.pkl") or fn == "data.pkl") else payload)
        )
    cbuf = io.BytesIO()
    with zipfile.ZipFile(cbuf, mode="w", compression=zipfile.ZIP_STORED) as dst_zf:
        for fn, payload in conflict_entries:
            dst_zf.writestr(fn, payload)
    bin_path.write_bytes(cbuf.getvalue())
    with pytest.raises(ValueError, match="conflicting storage dtype"):
        load_transformer_weights(tmp_path, meta.transformer)

    # Non-contiguous strided view rejected from ZIP header before loading storage.
    bad_stride = dict(good_state)
    base = torch.zeros(
        (meta.transformer.inner_dim, meta.transformer.inner_dim), dtype=torch.float32
    )
    bad_stride["proj_out_1.weight"] = torch.cat(
        [base, base], dim=1
    ).t()  # shape (2*dim, dim), transposed strides!
    torch.save(bad_stride, bin_path)
    with pytest.raises(ValueError, match="non-contiguous tensor stride"):
        load_transformer_weights(tmp_path, meta.transformer)

    # Shared backing storage across multiple non-overlapping slices is streamed in a single open().
    shared_state = dict(good_state)
    dim = meta.transformer.inner_dim
    packed_biases = torch.arange(4 * dim, dtype=torch.float32) * 0.01
    shared_state["pos_embed.proj.bias"] = packed_biases[:dim]
    shared_state["proj_out_1.bias"] = packed_biases[dim : 3 * dim]
    shared_state["transformer_blocks.0.attn1.to_out.0.bias"] = packed_biases[3 * dim : 4 * dim]
    torch.save(shared_state, bin_path)
    open_counts: dict[str, int] = {}
    orig_zip_open = zipfile.ZipFile.open

    def counting_open(self, name, *args, **kwargs):
        fname = name.filename if hasattr(name, "filename") else str(name)
        open_counts[fname] = open_counts.get(fname, 0) + 1
        return orig_zip_open(self, name, *args, **kwargs)

    monkeypatch_target = zipfile.ZipFile
    monkeypatch_target.open = counting_open  # type: ignore[assignment]
    try:
        loaded_shared = load_transformer_weights(tmp_path, meta.transformer)
    finally:
        monkeypatch_target.open = orig_zip_open  # type: ignore[assignment]
    assert max(open_counts.values()) == 1
    np.testing.assert_allclose(loaded_shared["pos_embed.proj.bias"], packed_biases[:dim].numpy())
    np.testing.assert_allclose(
        loaded_shared["proj_out_1.bias"], packed_biases[dim : 3 * dim].numpy()
    )
    np.testing.assert_allclose(
        loaded_shared["transformer_blocks.0.attn1.to_out.0.bias"],
        packed_biases[3 * dim : 4 * dim].numpy(),
    )

    # Oversized backing storage (8-element slice backed by 100,000-element storage) rejected before read.
    bad_backing = dict(good_state)
    huge_backing = torch.zeros((100_000,), dtype=torch.float32)
    bad_backing["pos_embed.proj.bias"] = huge_backing[: meta.transformer.inner_dim]
    torch.save(bad_backing, bin_path)
    with pytest.raises(ValueError, match="exceeds referenced tensor bytes"):
        load_transformer_weights(tmp_path, meta.transformer)

    bad_shape = dict(good_state)
    bad_shape["pos_embed.proj.bias"] = torch.zeros((99,), dtype=torch.float32)
    torch.save(bad_shape, bin_path)
    with pytest.raises(ValueError, match="expected shape"):
        load_transformer_weights(tmp_path, meta.transformer)

    bad_dtype = dict(good_state)
    bad_dtype["pos_embed.proj.bias"] = torch.zeros(
        good_state["pos_embed.proj.bias"].shape, dtype=torch.int64
    )
    torch.save(bad_dtype, bin_path)
    with pytest.raises(ValueError, match="unsupported header symbol"):
        load_transformer_weights(tmp_path, meta.transformer)

    bad_nan = dict(good_state)
    nan_bias = good_state["pos_embed.proj.bias"].clone()
    nan_bias[0] = float("nan")
    bad_nan["pos_embed.proj.bias"] = nan_bias
    torch.save(bad_nan, bin_path)
    with pytest.raises(ValueError, match="non-finite"):
        load_transformer_weights(tmp_path, meta.transformer)


def test_build_request_rejects_unsupported_options(tmp_path: Path) -> None:
    _write_tiny_snapshot(tmp_path)
    writer = MagicMock()

    with pytest.raises(ValueError, match="task='text_to_image'"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="image_generation",
                precision="fp32",
            ),
            writer,
        )

    with pytest.raises(ValueError, match="precisions"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="text_to_image",
                precision="int8",
            ),
            writer,
        )

    with pytest.raises(ValueError, match="quantization"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="text_to_image",
                precision="fp16",
                quantization="fp8",
            ),
            writer,
        )

    with pytest.raises(NotImplementedError, match="dynamic_kv_cache"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="text_to_image",
                precision="fp32",
                dynamic_kv_cache=True,
            ),
            writer,
        )

    with pytest.raises(ValueError, match="16x16"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="text_to_image",
                precision="fp32",
                image_height=512,
                image_width=512,
            ),
            writer,
        )

    with pytest.raises(ValueError, match="graph_transform"):
        build(
            BuildRequest(
                model_dir=tmp_path,
                output_path=tmp_path / "out.bundle",
                family="dit",
                task="text_to_image",
                precision="fp32",
                graph_transform=lambda _net: None,
            ),
            writer,
        )
