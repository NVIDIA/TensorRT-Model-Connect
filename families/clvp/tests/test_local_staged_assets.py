# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from families.clvp.assets import checkpoint_path


def test_clvp_checkpoint_path_prefers_local_staged_external_file(tmp_path):
    staged = tmp_path / "diffusion_decoder.pth"
    staged.write_bytes(b"local-staged")
    assert checkpoint_path("diffusion_decoder.pth", tmp_path) == staged
