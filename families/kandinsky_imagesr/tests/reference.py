# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated upstream KandinskyImageSRPipeline reference runner for E2E parity."""

from __future__ import annotations

import _blake2
import argparse
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

_PINNED_REPOSITORY = "kandinskylab/kandinsky-image-sr"
_PINNED_REVISION = "908daa1a26cf942b1ecb06a0b02cab5776e39bb6"
_MAX_SOURCE_FILE_BYTES = 1_048_576

# BLAKE2b-512 verification table for `src/kandinsky_image_sr/*.py` at `_PINNED_REVISION`.
_PINNED_SOURCE_BLAKE2B: dict[str, str] = {
    "__init__.py": (
        "0f1f5f62139ca5acb72338129deba7595ff9a09f14afbd61534a36b7a84daf2d"
        "6e9979b871188555d96f938cf7e7f569c14c53074eb26291a979a2b8d07ee5db"
    ),
    "attention.py": (
        "6178ec0c9cbb06ab75fe917b85a56dfc662d56052de26600fcfe90df59b807e1"
        "8c4a0be65e5408f4f1ac6328b080a9e23a7c85ee7738acf18e071e7ff1247ea1"
    ),
    "baked_transformer.py": (
        "098411cb7ee5078d9c151047c93c330b46629ba6a9bdf0a6e67ea49a80369a1e"
        "68fecc1b913353e842ca0e543cbf6fc73f1b1e3a71a446a59bcd97565801b078"
    ),
    "image_processor.py": (
        "59224874593e202335af2ce90de7f7f312b6fa7ba215430bd60ce1ad6812e938"
        "3a9933d438edf7faeccf24220aedd56aadc3ebf96fea3737ebfa33c32a086f66"
    ),
    "pipeline.py": (
        "7c46fe9effaa3de661218a6449cabfb052c2cb0b648e1dffb3ce693c92e6b02a"
        "3ca2f9bc55ac6c04ba57d64057a79b6e3585148a5c944215db539aa5dac991b3"
    ),
    "png.py": (
        "160be53164464477dc63be59086034b3827c70c144339a49d5506d4ee06c7e9b"
        "70be6813bcb0c600997bf669c88932f9d2d72c47f70f54897427c117bc4be62c"
    ),
    "quantization.py": (
        "914e92a125fe358528254c01ae6c763fc3522abf45512735a19b2361f4604efb"
        "9ce28d6f6e715e8ddf21a2318ec4efb3826bf6362981ed48633d2d3d7263e2b0"
    ),
    "tiling.py": (
        "c8753f60269f71114b0ee049d60d79c741a946d2ab4e0ebbcf637a84a5bd1f93"
        "f963a63879a940721d2952089a41d01d4cef652cdd414df71162f6d43507f640"
    ),
}


def _read_regular_file_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Reference source entry is not a regular file: {path}")
        if st.st_size > _MAX_SOURCE_FILE_BYTES:
            raise RuntimeError(
                f"Reference source file exceeds {_MAX_SOURCE_FILE_BYTES} bytes: {path}"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read(_MAX_SOURCE_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)


def _stage_verified_reference_source(reference_source: Path, stage_dir: Path) -> Path:
    ref_meta = json.loads(
        (Path(__file__).resolve().parent / "reference-source.json").read_text(encoding="utf-8")
    )
    if (
        ref_meta.get("repository") != _PINNED_REPOSITORY
        or ref_meta.get("revision") != _PINNED_REVISION
    ):
        raise RuntimeError(f"reference-source.json does not match pinned revision: {ref_meta}")

    source = reference_source.resolve()
    src_root = source / "src"
    pkg_dir = src_root / "kandinsky_image_sr"
    if not src_root.is_dir() or src_root.is_symlink():
        raise RuntimeError(f"Invalid reference source directory: {src_root}")
    if not pkg_dir.is_dir() or pkg_dir.is_symlink():
        raise RuntimeError(f"Invalid reference package directory: {pkg_dir}")

    staged_pkg = stage_dir / "kandinsky_image_sr"
    staged_pkg.mkdir(mode=0o700, exist_ok=False)

    for filename, expected_hash in sorted(_PINNED_SOURCE_BLAKE2B.items()):
        raw = _read_regular_file_nofollow(pkg_dir / filename)
        actual_hash = _blake2.blake2b(raw).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Reference source file {filename!r} failed pinned BLAKE2b verification"
            )
        (staged_pkg / filename).write_bytes(raw)

    return stage_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run upstream KandinskyImageSRPipeline reference")
    parser.add_argument("--reference-source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-fd", type=int, required=True)
    parser.add_argument("--upscale-factor", type=int, required=True)
    parser.add_argument("--creativity", type=int, required=True)
    parser.add_argument("--overlap", type=float, required=True)
    args = parser.parse_args()
    if args.output_fd < 3:
        raise RuntimeError(
            f"--output-fd must be an inherited file descriptor >= 3, got {args.output_fd}"
        )

    with tempfile.TemporaryDirectory(prefix="kandinsky_imagesr_ref_") as tmp_dir:
        staged_root = _stage_verified_reference_source(args.reference_source, Path(tmp_dir))
        sys.path.insert(0, str(staged_root))
        from kandinsky_image_sr.pipeline import KandinskyImageSRPipeline

        pipe = KandinskyImageSRPipeline.from_pretrained(
            str(args.checkpoint),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe.to(device)
        try:
            with torch.inference_mode():
                result = pipe(
                    str(args.input),
                    upscale_factor=args.upscale_factor,
                    creativity=args.creativity,
                    overlap=args.overlap,
                    output_type="np",
                ).images
        finally:
            del pipe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    with Image.open(args.input) as src_img:
        in_w, in_h = src_img.size
    expected_shape = (in_h * args.upscale_factor, in_w * args.upscale_factor, 3)

    arr = np.asarray(result, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise RuntimeError(f"Expected 1 reference output image, got batch shape {arr.shape}")
        arr = arr[0]
    if arr.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected upstream reference output shape {arr.shape}, expected {expected_shape}"
        )
    if not np.isfinite(arr).all() or float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
        raise RuntimeError(
            f"Upstream reference output out of finite [0, 1] contract: "
            f"min={float(arr.min())}, max={float(arr.max())}"
        )
    u8 = np.rint(arr * 255.0).astype(np.uint8)
    with os.fdopen(args.output_fd, "wb") as out_fh:
        Image.fromarray(u8, mode="RGB").save(out_fh, format="PNG")


if __name__ == "__main__":
    main()
