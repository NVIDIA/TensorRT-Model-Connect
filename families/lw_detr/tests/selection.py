# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path


def _values(options):
    return {value.strip() for item in options or [] for value in item.split(",") if value.strip()}


def selection(config):
    models = _values(config.getoption("--e2e-model", default=[]))
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (name := line.strip()) and not name.startswith("#")
        )
    cases = _values(config.getoption("--e2e-testcase", default=[]))
    return models, cases
