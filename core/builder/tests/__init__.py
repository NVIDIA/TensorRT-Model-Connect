# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project test package.

This file ensures local `tests` imports resolve to this repository rather than
third-party packages that also ship a top-level `tests` module.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Iterator

_DEFAULT_EXTERNAL_SUPPORT = (
    "from tensorrt_model_connect import FamilySupport\n"
    "def describe(metadata):\n"
    "    if metadata.model_type == 'my_private':\n"
    "        return FamilySupport(('series_to_point_forecast',), 'series_to_point_forecast', 'fp32')\n"
    "    return None\n"
)

_DEFAULT_EXTERNAL_MODEL = (
    "def build(request, writer):\n"
    "    writer.set_header(family=request.family, task=request.task, backend=request.backend)\n"
    "    writer.add_bytes('engine.plan', b'external-plan')\n"
)


def make_external_model(
    tmp_path: Path, name: str = "checkpoint", model_type: str = "my_private"
) -> Path:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(f'{{"model_type":"{model_type}"}}', encoding="utf-8")
    return model_dir


def make_external_family(
    root: Path,
    *,
    family_name: str = "private_forecast",
    support_code: str | None = None,
    model_code: str = _DEFAULT_EXTERNAL_MODEL,
    extra_files: dict[str, str] | None = None,
) -> Path:
    family_dir = root / family_name
    family_dir.mkdir(parents=True, exist_ok=True)
    (family_dir / "support.py").write_text(
        _DEFAULT_EXTERNAL_SUPPORT if support_code is None else support_code, encoding="utf-8"
    )
    (family_dir / "model.py").write_text(model_code, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        target = family_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return family_dir


@contextmanager
def block_huggingface_hub() -> Iterator[None]:
    class _Blocker:
        def find_spec(self, fullname: str, _path=None, _target=None):
            if fullname == "huggingface_hub" or fullname.startswith("huggingface_hub."):
                raise AssertionError("huggingface_hub must never be imported for external families")
            return None

    saved = {
        key: sys.modules.pop(key)
        for key in list(sys.modules)
        if key == "huggingface_hub" or key.startswith("huggingface_hub.")
    }
    blocker = _Blocker()
    sys.meta_path.insert(0, blocker)
    try:
        yield
        assert "huggingface_hub" not in sys.modules
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)
