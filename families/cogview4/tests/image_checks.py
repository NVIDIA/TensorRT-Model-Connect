# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image comparison metrics and PNG encoding helpers for CogView4 tests."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def _validate_hwc_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"expected non-empty HWC RGB image, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains NaN or Inf pixels")
    return arr


def _quantize_cli_u8(image: np.ndarray) -> np.ndarray:
    """Match ``apps/cli/io.cpp`` ``save_png`` quantization: ``uint8(clamp(x, 0, 1) * 255 + 0.5)``."""
    arr = _validate_hwc_rgb(image)
    clipped = np.clip(arr, np.float32(0.0), np.float32(1.0))
    return (clipped * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def png_levels(image: np.ndarray) -> np.ndarray:
    """Quantize float32 [0, 1] RGB HWC image to uint8 [0, 255] CLI PNG levels and back to float32 [0, 1]."""
    return _quantize_cli_u8(image).astype(np.float32) / np.float32(255.0)


def to_png_bytes(image: np.ndarray) -> bytes:
    quantized = _quantize_cli_u8(image)
    buf = io.BytesIO()
    Image.fromarray(quantized, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def load_png_float(path) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / np.float32(255.0)


def psnr_db(actual: np.ndarray, reference: np.ndarray) -> float:
    a = _validate_hwc_rgb(actual).astype(np.float64)
    r = _validate_hwc_rgb(reference).astype(np.float64)
    if a.shape != r.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {r.shape}")
    mse = float(np.mean((a - r) ** 2))
    if mse == 0.0:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def windowed_ssim(actual: np.ndarray, reference: np.ndarray, window: int = 8) -> float:
    """Non-overlapping block-windowed SSIM averaged over channels and blocks."""
    a = _validate_hwc_rgb(actual).astype(np.float64)
    r = _validate_hwc_rgb(reference).astype(np.float64)
    if a.shape != r.shape:
        raise ValueError(f"expected matching HWC images, got {a.shape} vs {r.shape}")
    h, w, c = a.shape
    bh = h // window
    bw = w // window
    if bh == 0 or bw == 0:
        raise ValueError(f"image {h}x{w} is smaller than SSIM window {window}")
    a_blk = (
        a[: bh * window, : bw * window].reshape(bh, window, bw, window, c).transpose(0, 2, 4, 1, 3)
    )
    r_blk = (
        r[: bh * window, : bw * window].reshape(bh, window, bw, window, c).transpose(0, 2, 4, 1, 3)
    )
    a_flat = a_blk.reshape(-1, window * window)
    r_flat = r_blk.reshape(-1, window * window)

    mu_a = a_flat.mean(axis=1)
    mu_r = r_flat.mean(axis=1)
    var_a = np.var(a_flat, axis=1)
    var_r = np.var(r_flat, axis=1)
    cov = np.mean((a_flat - mu_a[:, None]) * (r_flat - mu_r[:, None]), axis=1)

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_a * mu_r + c1) * (2.0 * cov + c2)
    den = (mu_a**2 + mu_r**2 + c1) * (var_a + var_r + c2)
    return float(np.mean(num / den))


def layout_correlation(actual: np.ndarray, reference: np.ndarray, block: int = 32) -> float:
    """Per-channel-centered Pearson correlation of coarse block means."""
    a = _validate_hwc_rgb(actual).astype(np.float64)
    r = _validate_hwc_rgb(reference).astype(np.float64)
    if a.shape != r.shape:
        raise ValueError(f"expected matching HWC images, got {a.shape} vs {r.shape}")
    h, w, c = a.shape
    bh = h // block
    bw = w // block
    if bh == 0 or bw == 0:
        raise ValueError(f"image {h}x{w} is smaller than layout block {block}")

    def _centered(img: np.ndarray) -> np.ndarray:
        tiles = img[: bh * block, : bw * block].reshape(bh, block, bw, block, c).mean(axis=(1, 3))
        return (tiles - tiles.mean(axis=(0, 1), keepdims=True)).reshape(-1)

    a_c = _centered(a)
    r_c = _centered(r)
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(r_c))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_c, r_c) / denom)


def spatial_std(image: np.ndarray) -> float:
    """Maximum per-channel spatial standard deviation (0.0 on any flat solid color)."""
    arr = _validate_hwc_rgb(image).astype(np.float64)
    return float(arr.std(axis=(0, 1)).max())
