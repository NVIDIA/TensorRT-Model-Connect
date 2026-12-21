# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, safetensors, schedule, and image-metric tests for CogView4."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from families.cogview4.config import (
    SchedulerConfig,
    compute_t2i_schedule,
    load_json_object,
)
from families.cogview4.positions import compute_2d_rope
from families.cogview4.tests.image_checks import (
    layout_correlation,
    png_levels,
    psnr_db,
    spatial_std,
    to_png_bytes,
    windowed_ssim,
)
from families.cogview4.weights import (
    inspect_headers,
    load_safetensors,
    to_bf16_checked,
    validate_expected_tensors,
)


def test_schedule_matches_numpy_linspace_and_diffusers_shift() -> None:
    sched = SchedulerConfig(
        num_train_timesteps=1000,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        base_shift=0.25,
        max_shift=0.75,
        shift=1.0,
        use_dynamic_shifting=True,
        time_shift_type="linear",
    )
    for image_seq_len in (256, 1024, 4096):
        mu = math.sqrt(image_seq_len / 256.0) * 0.75 + 0.25
        for steps in (1, 2, 4, 20, 25, 30, 50, 64, 100, 1000):
            ts, sigmas = compute_t2i_schedule(steps, image_seq_len, sched)
            ref_t = np.linspace(1000.0, 1.0, steps).astype(np.int64).astype(np.float32)
            np.testing.assert_array_equal(np.asarray(ts, dtype=np.float32), ref_t)
            # Match NumPy 2.x / Diffusers 0.42.1 float32 weak-scalar rounding bit-for-bit.
            ref_s = ref_t / 1000
            ref_shifted = np.concatenate(
                [
                    np.asarray(mu / (mu + (1 / ref_s - 1) ** 1.0), dtype=np.float32),
                    np.array([0.0], dtype=np.float32),
                ]
            )
            np.testing.assert_array_equal(np.asarray(sigmas, dtype=np.float32), ref_shifted)

    # Specifically verify timestep 750 on 512x512 (image_seq_len=1024), 25 steps matches Diffusers 0.42.1.
    ts25, sig25 = compute_t2i_schedule(25, 1024, sched)
    assert ts25[6] == 750.0
    assert sig25[6] == float(np.float32(0.8399999141693115))


def test_safetensors_header_byte_span_nan_and_traversal_guards(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    comp = tmp_path / "comp"
    comp.mkdir()
    save_file(
        {"a": np.zeros((4, 8), dtype=np.float32), "b": np.zeros((4,), dtype=np.int32)},
        str(comp / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="unsupported dtype"):
        inspect_headers(comp)

    save_file({"a": np.ones((4, 8), dtype=np.float32)}, str(comp / "model.safetensors"))
    validate_expected_tensors(comp, {"a": (4, 8)})

    # Reject NaN weights when loading.
    nan_arr = np.ones((4, 8), dtype=np.float32)
    nan_arr[1, 2] = np.nan
    save_file({"a": nan_arr}, str(comp / "model.safetensors"))
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_safetensors(comp, expected={"a": (4, 8)})

    # Reject truncated byte span in safetensors header.
    bad_span_dir = tmp_path / "bad_span"
    bad_span_dir.mkdir()
    hdr = json.dumps({"a": {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, 64]}}).encode()
    (bad_span_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 128
    )
    with pytest.raises(ValueError, match="byte span"):
        inspect_headers(bad_span_dir)

    # Reject overlapping tensor spans, interior gaps, and trailing unreferenced bytes; accept adjacent spans.
    ovl_dir = tmp_path / "overlap_span"
    ovl_dir.mkdir()
    ovl_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        }
    ).encode()
    (ovl_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(ovl_hdr)) + ovl_hdr + b"\x00" * 16
    )
    with pytest.raises(ValueError, match="overlaps"):
        inspect_headers(ovl_dir)

    gap_dir = tmp_path / "gap_span"
    gap_dir.mkdir()
    gap_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b": {"dtype": "F32", "shape": [4], "data_offsets": [20, 36]},
        }
    ).encode()
    (gap_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(gap_hdr)) + gap_hdr + b"\x00" * 36
    )
    with pytest.raises(ValueError, match="gap"):
        inspect_headers(gap_dir)

    adj_dir = tmp_path / "adjacent_span"
    adj_dir.mkdir()
    adj_hdr = json.dumps(
        {
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
            "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        }
    ).encode()
    (adj_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(adj_hdr)) + adj_hdr + b"\x00" * 24
    )
    assert inspect_headers(adj_dir) == {"a": ("F32", (4,)), "b": ("F32", (2,))}

    # Reject path traversal in shard index.
    for idx_i, bad_shard in enumerate(("../outside.safetensors", "/etc/passwd")):
        trav_dir = tmp_path / f"trav_{idx_i}"
        trav_dir.mkdir()
        (trav_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": bad_shard}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="escapes"):
            inspect_headers(trav_dir)

    # Relative Path(".") on sharded directory works.
    rel_dir = tmp_path / "rel_sharded"
    rel_dir.mkdir()
    save_file({"w": np.zeros((2, 2), dtype=np.float32)}, str(rel_dir / "part-01.safetensors"))
    (rel_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "part-01.safetensors"}}), encoding="utf-8"
    )
    old_cwd = os.getcwd()
    try:
        os.chdir(rel_dir)
        assert inspect_headers(Path(".")) == {"w": ("F32", (2, 2))}
    finally:
        os.chdir(old_cwd)

    # Reject symlinks escaping outside the checkpoint directory on both single-file and sharded paths,
    # while permitting standard Hugging Face snapshots/<rev>/<component> -> ../../../blobs/<hash> links.
    outside_file = tmp_path / "outside_secret.safetensors"
    save_file({"a": np.zeros((2, 2), dtype=np.float32)}, str(outside_file))

    sym_single = tmp_path / "sym_single"
    sym_single.mkdir()
    (sym_single / "model.safetensors").symlink_to(outside_file)
    with pytest.raises(ValueError, match="resolves outside"):
        inspect_headers(sym_single)

    sym_sharded = tmp_path / "sym_sharded"
    sym_sharded.mkdir()
    (sym_sharded / "part-01.safetensors").symlink_to(outside_file)
    (sym_sharded / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part-01.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="resolves outside"):
        inspect_headers(sym_sharded)

    # Redirected component subdirectory and symlinked JSON sidecar are rejected against checkpoint root.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "config.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    save_file({"a": np.zeros((2, 2), dtype=np.float32)}, str(outside_dir / "model.safetensors"))

    ckpt_root = tmp_path / "ckpt_root"
    ckpt_root.mkdir()
    (ckpt_root / "transformer").symlink_to(outside_dir)
    (ckpt_root / "model_index.json").symlink_to(outside_dir / "config.json")
    with pytest.raises((ValueError, OSError)):
        load_json_object(ckpt_root / "model_index.json", root_dir=ckpt_root)
    with pytest.raises((ValueError, OSError)):
        load_json_object(ckpt_root / "transformer" / "config.json", root_dir=ckpt_root)
    with pytest.raises((ValueError, OSError)):
        inspect_headers(ckpt_root / "transformer", root_dir=ckpt_root)

    # Standard HF snapshots/<rev>/<component> -> ../../../blobs/<hash> is allowed only when blobs is not redirected.
    hf_repo = tmp_path / "models--zai-org--CogView4-6B"
    hf_blobs = hf_repo / "blobs"
    hf_snap = hf_repo / "snapshots" / "63a52b7f"
    hf_comp = hf_snap / "transformer"
    hf_blobs.mkdir(parents=True)
    hf_comp.mkdir(parents=True)
    blob_file = hf_blobs / "deadbeef"
    save_file({"a": np.zeros((2, 2), dtype=np.float32)}, str(blob_file))
    blob_idx = hf_blobs / "idxblob"
    blob_idx.write_text(json.dumps({"_class_name": "CogView4Pipeline"}), encoding="utf-8")
    (hf_snap / "model_index.json").symlink_to(Path("../../blobs/idxblob"))
    (hf_comp / "diffusion_pytorch_model.safetensors").symlink_to(Path("../../../blobs/deadbeef"))
    assert load_json_object(hf_snap / "model_index.json", root_dir=hf_snap) == {
        "_class_name": "CogView4Pipeline"
    }
    assert inspect_headers(hf_comp, root_dir=hf_snap) == {"a": ("F32", (2, 2))}

    # Snapshot reached through a caller-supplied local directory alias is also recognized.
    alias_snap = tmp_path / "cogview4_snapshot_alias"
    alias_snap.symlink_to(hf_snap)
    assert load_json_object(alias_snap / "model_index.json", root_dir=alias_snap) == {
        "_class_name": "CogView4Pipeline"
    }
    assert inspect_headers(alias_snap / "transformer", root_dir=alias_snap) == {
        "a": ("F32", (2, 2))
    }

    hf_bad_repo = tmp_path / "models--evil--RedirectedBlobs"
    hf_bad_snap = hf_bad_repo / "snapshots" / "11111111"
    hf_bad_comp = hf_bad_snap / "transformer"
    hf_bad_comp.mkdir(parents=True)
    (hf_bad_repo / "blobs").symlink_to(outside_dir)
    (hf_bad_comp / "model.safetensors").symlink_to(Path("../../../blobs/model.safetensors"))
    with pytest.raises((ValueError, OSError)):
        inspect_headers(hf_bad_comp, root_dir=hf_bad_snap)

    # Named pipes (FIFOs) at both direct leaves and HF blob targets are rejected immediately without blocking.
    fifo_dir = tmp_path / "fifo_ckpt"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "config.json")
    with pytest.raises(ValueError, match="not a regular file"):
        load_json_object(fifo_dir / "config.json")

    os.mkfifo(hf_blobs / "fifo_blob")
    (hf_comp / "fifo_cfg.json").symlink_to(Path("../../../blobs/fifo_blob"))
    with pytest.raises(ValueError, match="not a regular file"):
        load_json_object(hf_comp / "fifo_cfg.json", root_dir=hf_snap)


def test_image_checks_reject_nan_and_mirrored_layout() -> None:
    # Mirrored left-right image with strong shared color tint must score negative layout_correlation
    # because each channel is centered on its own spatial mean rather than one global RGB mean.
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[:, :32, 0] = 0.95
    img[:, 32:, 0] = 0.75
    img[:, :, 1] = 0.10
    img[:, :, 2] = 0.05
    mirrored = img[:, ::-1, :].copy()
    assert layout_correlation(mirrored, img, block=32) < -0.9
    assert layout_correlation(img, img, block=32) > 0.999

    # Flat non-grey color image has 0 spatial_std (does not count inter-channel spread).
    flat_orange = np.broadcast_to(np.array([0.9, 0.4, 0.1], dtype=np.float32), (32, 32, 3)).copy()
    assert spatial_std(flat_orange) == 0.0

    # NaN / Inf pixels raise immediately instead of silently clipping to 0.
    bad = img.copy()
    bad[0, 0, 0] = np.nan
    for fn in (
        lambda: png_levels(bad),
        lambda: to_png_bytes(bad),
        lambda: psnr_db(bad, img),
        lambda: windowed_ssim(bad, img),
    ):
        with pytest.raises(ValueError, match="NaN or Inf"):
            fn()

    # Half-way tie 0.5 / 255.0 rounds half-up to 1 (matching apps/cli/io.cpp save_png), not 0 (ties-to-even).
    tie_img = np.full((8, 8, 3), 0.5 / 255.0, dtype=np.float32)
    assert np.allclose(png_levels(tie_img), 1.0 / 255.0, atol=0.0, rtol=0.0)

    # Verify windowed_ssim matches an explicit per-channel spatial-window loop oracle.
    rng = np.random.default_rng(123)
    a_im = rng.uniform(0.0, 1.0, (16, 16, 3)).astype(np.float32)
    r_im = rng.uniform(0.0, 1.0, (16, 16, 3)).astype(np.float32)
    c1, c2 = 0.01**2, 0.03**2
    terms = []
    for ch in range(3):
        for by in range(2):
            for bx in range(2):
                pa = a_im[by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8, ch].astype(np.float64)
                pr = r_im[by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8, ch].astype(np.float64)
                ma, mr = pa.mean(), pr.mean()
                va, vr = pa.var(), pr.var()
                cov = ((pa - ma) * (pr - mr)).mean()
                terms.append(
                    ((2 * ma * mr + c1) * (2 * cov + c2)) / ((ma**2 + mr**2 + c1) * (va + vr + c2))
                )
    assert abs(windowed_ssim(a_im, r_im, window=8) - float(np.mean(terms))) < 1e-14


def test_compute_2d_rope_handles_int32_max_axes_without_full_table_allocation() -> None:
    cos, sin = compute_2d_rope(4, 4, 16, ((1 << 31) - 1, (1 << 31) - 1))
    assert cos.shape == (1, 16, 1, 16) and sin.shape == (1, 16, 1, 16)
    assert np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))


def test_bf16_conversion_rejects_finite_fp32_above_bf16_max() -> None:
    """3.4028e38 is finite in FP32 (<= 3.4028235e38) but overflows BF16 (> 3.3895314e38) to +inf."""
    val = np.array([3.4028e38], dtype=np.float32)
    assert np.all(np.isfinite(val))
    with pytest.raises(ValueError, match="overflowed BF16"):
        to_bf16_checked(val)
