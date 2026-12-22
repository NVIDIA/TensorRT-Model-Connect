# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import families.pika_h3_flex.native_math as target


def test_pika_h3_flex_locates_model_and_byok_libraries_via_cmake_prefixes(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    lib = tmp_path / "models" / "libtrtmc_model_pika_h3_flex.so"
    byok = tmp_path / "libtrtmc_byok_tvm_ffi.so"
    lib.write_bytes(b"")
    byok.write_bytes(b"")
    monkeypatch.setattr(target, "cmake_prefixes", lambda: [tmp_path])
    found_lib, found_byok = target._locate_libraries()
    assert found_lib == lib.resolve()
    assert found_byok == byok.resolve()
