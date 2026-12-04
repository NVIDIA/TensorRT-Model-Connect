# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the Uni3D-B model directory under ``<environment>/trtmc-reference/uni3d-b``:
the pinned upstream ``model.pt`` plus its ONNX export and ``config.json``."""

from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

FAMILY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FAMILY.parents[1]))

CHECKPOINT = (
    "https://huggingface.co/BAAI/Uni3D/resolve/"
    "3d8233b76aa350d72f6213ecd2123c2026b42355/modelzoo/uni3d-b/model.pt"
)


def main() -> None:
    from families.uni3d.tests.official_reference import export_onnx

    destination = Path(sys.prefix) / "trtmc-reference" / "uni3d-b"
    if (destination / "uni3d.onnx").is_file() and (destination / "model.pt").is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="uni3d.", dir=destination.parent))
    try:
        weights = temporary / "model.pt"
        with urllib.request.urlopen(CHECKPOINT, timeout=600) as response, open(weights, "wb") as handle:
            shutil.copyfileobj(response, handle)
        export_onnx(temporary, temporary, "fp16")
        if destination.exists():
            shutil.rmtree(destination)
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
