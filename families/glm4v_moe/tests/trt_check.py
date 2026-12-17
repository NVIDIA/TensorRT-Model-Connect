# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the family vision plan for direct raw-output comparisons."""


def bundle_plan(path):
    import json
    import struct

    with path.open("rb") as file:
        assert file.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", file.read(8))[0]
        assert 0 < size <= 100 * 1024 * 1024
        header = json.loads(file.read(size))
        section = header["sections"]["vision.plan"]
        file.seek(16 + size + section["offset"])
        plan = file.read(section["length"])
        assert len(plan) == section["length"]
        return plan
