# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the tiny CPU engine fixture used by both public SDK clients."""

from pathlib import Path
import sys

from tensorrt_model_connect.bundle_writer import BundleWriter


def main() -> None:
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    bundle = root / "depth.bundle"
    writer = BundleWriter(bundle)
    writer.set_header(family="depth_anything", task="image_to_relative_depth", backend="depth_fixture")
    writer.add_json("runtime.json", {
        "input_image_h": 2, "input_image_w": 2,
        "image_mean": [0.5, 0, 0], "image_std": [0.5, 1, 1],
    })
    writer.add_bytes("engine.plan", b"D")
    writer.finish()
    rgb = root / "pixels.u8"
    rgb.write_bytes(bytes([0, 234, 64, 255, 48, 192]) * 3)


if __name__ == "__main__":
    main()
