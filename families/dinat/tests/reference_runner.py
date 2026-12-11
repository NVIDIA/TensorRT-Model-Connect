# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

from tools.ci.environment import prepared_python


def reference_interpreter():
    environment = dict(os.environ)
    override = environment.get("TRTMC_DINAT_REFERENCE_PYTHON")
    if override:
        return override, environment
    interpreter = prepared_python(Path(__file__).resolve().parents[3], "dinat", environment)
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    return interpreter, environment
