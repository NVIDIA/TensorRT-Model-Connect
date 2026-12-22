# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import numpy as np

from families.xcodec2.reference.inputs import CODEBOOK_SIZE, FRAMES, records


def test_xcodec2_code_inputs_generate_valid_int32_codebooks():
    recs = records(6)
    assert len(recs) == 6
    raw = base64.b64decode(recs[0]["request"]["codes_path"]["$file"]["b64"])
    arr = np.frombuffer(raw, dtype="<i4")
    assert arr.shape == (FRAMES,)
    assert int(arr.min()) >= 0 and int(arr.max()) < CODEBOOK_SIZE
